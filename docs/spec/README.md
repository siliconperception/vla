# VLA functional specification (model)

This is what the model computes, tick by tick, for the published configuration (`siliconperception/vla`,
run v803, a byte-level ConvDelta model). It specifies the function, not an implementation. `vla.py` is the
reference: where this text and the code disagree, the code is right and this text is a bug.

![One clock tick of the model](../figures/vla_v803.svg)

## Dimensions

| Symbol | Value | Meaning |
|---|---|---|
| S | 9 | grid side (positions P = S × S = 81) |
| C | 256 | channels of the working grid x, through every block |
| B | 4 | ConvDelta blocks, in series |
| H | 21 | memory heads per block at each grid position |
| d | 24 | key, query and value width of a head (each memory is d × d) |
| n | 9 | 3×3 convs per block |
| T_q | 4 | ticks spanned by the causal conv on q, k, v (this tick and the 3 before it) |
| V | 256 | vocabulary: the UTF-8 bytes, plus `<NUL>` as an input |
| f | 25 Hz | tick rate in training; one byte per tick |

## State

Everything carried from one tick to the next, 5,388,768 values in all, fixed in size:

| Part | Shape | Values |
|---|---|---|
| Per block b = 1 … 4: memories M_b | 81 positions × 21 heads × 24 × 24 | 979,776 |
| Per block b = 1 … 4: q, k, v FIFO F_b | the last 3 ticks × 1,512 channels × 81 positions | 367,416 |
| **Total** | 4 × 1,347,192 | **5,388,768** |

There is no byte history and no other register. The state never grows. It is set to zero at the start of every
example (a document, opened by `<NUL>`), in training and in evaluation: the memories M and the FIFOs F are zeroed
together. The model has no normalization statistics: there is no BatchNorm anywhere.

## Notation

- σ: the logistic sigmoid. ⊙: elementwise product. Conv k×k: zero padding unless "unpadded" is stated.
- Every 1×1 conv acts at each grid position separately; only the k×k convs (k ≥ 3) mix neighbouring positions.

## One tick

Input: the current byte w_t (0 … 255), or `<NUL>`, "nothing this tick". Output: the next byte's distribution and
the sampled byte.

### 1. Input grid

1. **One-hot.** e = 16 · onehot(w_t), 256 channels; e = 0 for `<NUL>`. (The code RMS-normalizes a fixed identity
   embedding, which gives exactly this: a one-hot vector has RMS 1/16. There are no weights here.)
2. **Replicate.** The same vector e at all 81 grid positions.
3. **Mix channels.** x = Conv1×1_in(e), 256 → 256, at each position: column w_t of its weight matrix (× 16) plus
   its bias, so this layer is in effect a trained 256-wide byte embedding. Every position starts out equal; the
   3×3 convs' zero padding is what first tells the positions apart.

Only the current byte enters. Everything the model knows about earlier bytes is in its state.

### 2. Four ConvDelta blocks

Each block b = 1 … 4 maps x (256 × 9 × 9) to x′ of the same shape, using and updating its memories M_b and its
FIFO F_b. All four have this structure, each with its own weights:

1. **Spatial mixing.** u = x + Conv1×1_mix(Z(x)), where Z is 9 × [Conv3×3 (256 → 256) → ReLU] and
   Conv1×1_mix (256 → 256) is linear, initialized to the identity. The 3×3 convs are He-initialized (normal, std
   √(2 / (9 · 256)), bias 0), so the signal keeps its size through the nine ReLU layers. Nine 3×3 layers reach 8
   positions in every direction, so every output of Z depends on every input position of the 9 × 9 grid. The
   residual goes around all nine convs and the 1×1, so u can carry signed values.
2. **Projections**, at each position p, from u:
   - z_t = Conv1×1_qkv(u), 256 → 1,512 = 3 × 21 × 24.
   - A causal depthwise conv over this tick and the last three: [q, k, v] = z_t + c + Σ_{j=0…3} K_j ∗ z_{t−j},
     where each of the 1,512 channels has its own 3×3 kernel K_j per lag j (zero padded on the grid) and its own
     bias c, all initialized to 0. z_{t−1}, z_{t−2}, z_{t−3} come from the FIFO F_b, which then shifts in z_t.
     A lag never reaches back past the document start (the FIFO is zero there).
   - The 1,512 channels split into one query, key and value of width 24 per head; q and k are scaled to unit
     length per head (L2).
   - β = σ(g_β) and α = exp(−2σ(g_α) / w_{b,h}), with (g_β, g_α) = Conv1×1(u), 256 → 2 × 21 (weights and
     bias initialized to 0). β ∈ (0, 1) is the write strength. α ∈ (0, 1) is the decay: the head forgets over a
     window of τ = −1/log α = w_{b,h} / (2σ(g_α)) ticks, at least w/2 and with no upper bound (σ(g_α) → 0 keeps
     the memory almost unchanged). At g_α = 0, τ = w. The base
     window w_{b,h} = exp(−λ_{b,h}) is a trained parameter per block and head, all started at 1 tick. The values the
     published weights have learned, and the mean per-byte window the gate opens in training (much longer than
     these bases), are listed on the [model card](https://huggingface.co/siliconperception/vla), since they change with
     every weights release.
3. **Gated delta rule**, for each position p and head h, on that position's memory M (24 × 24):

   M ← α · M · (I − β k kᵀ) + β v kᵀ

   That is: decay the whole memory by α, erase what it held at key k (in proportion β), and write v there.
   With unit k and β < 1 the erase step cannot grow M, so the memory stays bounded.
4. **Read.** o_h = M q, with the memory just written: 21 heads × 24 = 504 values per position.
5. **Output.** y = Conv1×1_out(o), 504 → 256 (weights initialized to 0.1 × PyTorch's default, bias to 0), and
   x′ = u + y.

The memories have no weights of their own: M is state, a fast weight written every tick. It is shaped only by
the projections feeding it.

### 3. Output and decoding

1. **Decode** the last block's x′ with no weights at all: its mean over the 81 grid positions is a vector of 256,
   and those are the next byte's logits (the code's output layer is a fixed identity). The model never outputs
   `<NUL>`; it is only an input, at a document start.
2. **Emit.** Softmax, then min-p sampling: only bytes with at least p_min = 0.05 times the top byte's probability
   are kept. p_min is stored with the weights.
3. The sampled byte is the next tick's input (in training, the dataset's next byte is). A character outside
   ASCII takes two to four ticks, one per UTF-8 byte.

### Cost per tick

About 1.95 G multiply-accumulates per tick, 88 % of them in the 36 3×3 convs of the blocks (47.8 M each). Per
block, the 1×1 convs take about 48.0 M, the causal conv on q, k, v 4.4 M, and the 81 × 21 memory updates and reads
about 2.9 M. The input mix takes 5.3 M; the decoder is one average (about 21 K additions) and there is no output
layer. At 500 Hz that is 0.97 T multiply-accumulates per second, and every tick does exactly the same work.

### Streaming on a chip

Every 3×3 conv can be computed row by row from a line buffer of a few rows of its input. The skips are cheap:
the one around a block's convs spans a single block, and the one around the memory read is per position. No
full copy of an activation grid has to be held from one layer to a later one, except the q, k, v FIFO, which is
part of the state. There is no normalization to fold: every conv is followed only by a ReLU or nothing.

## Parameters

| Part | Parameters | Trained |
|---|---|---|
| Input: one-hot (256 × 256 identity) | 0 | fixed |
| Input: Conv1×1_in (256 → 256) | 65,792 | yes |
| Per block: 9 × Conv3×3 (256 → 256) | 5,310,720 | yes |
| Per block: Conv1×1_mix (256 → 256) | 65,792 | yes |
| Per block: q, k, v (1×1, 256 → 1,512) | 388,584 | yes |
| Per block: q, k, v causal conv (depthwise 3×3 × 4 ticks, 1,512 channels) | 55,944 | yes |
| Per block: β, α gates (1×1, 256 → 42) | 10,794 | yes |
| Per block: base windows λ (one per head) | 21 | yes |
| Per block: Conv1×1_out (504 → 256) | 129,280 | yes |
| 4 blocks | 23,844,540 | yes |
| Decoder (the mean over the grid) | 0 | |
| Output: the logits are the decoder's 256 values (identity) | 0 | fixed |
| **Total** | **23,910,332**, all trained | |

## The figure

[`docs/figures/vla_v803.svg`](../figures/vla_v803.svg) draws one clock tick (40 ms at 25 Hz) in two
panes, 1920 × 2160. Colours encode the kind of operation, the same in both panes: grey hatched = fixed, no
weights (the one-hot input, the identity output); violet = the input normalization and replication; blue = linear
1×1 convs; green = conv 3×3 + ReLU; purple = the causal depthwise conv on q, k, v; yellow = the delta-rule memory
(Δ) and its read; orange = the β, α gates; brown = L2 normalization; cyan = the decoder (one average); pink =
softmax and sampling. A box drawn like a D flip-flop (Q, D and a clock notch) is state: a register written once
per tick. Solid arrows are data and state paths; dashed arrows carry the old state into an update.

### Pane A (top): the whole model

The subtitle line gives the configuration: `--lm` (text only), C 256, the 9×9 grid, 4 blocks, H 21 heads × d 24
per position, 25 Hz, 23.91 M trainable parameters, a fixed state of 5,388,768 values, the input as this byte,
one-hot, copied to every grid position, training on 256-tick windows with every document reset, and SGD with the
learning rate ramped from 0 to 1.0 over 1 M steps, then held.

Left to right:

1. **text** enters at the left through an input mux.
2. **tok_embed: one-hot (fixed)**, hatched grey: "bytes 256×256 = I".
3. **RMS · replicate 1×1 → 9×9**, violet: the one-hot scaled to unit RMS (× 16) and copied to every position
   (labelled **256×9×9**).
4. **ctx_cat 1×1 256 → 256**, blue: the channel mix (input step 3).
5. **block 1 … block 4**, four rounded light-blue boxes in series. Inside each, left to right: nine green bars
   (the nine conv 3×3 + ReLU) and a blue bar (the 1×1), a skip line from the block's input over them to a
   **(+)**, then a yellow circle **Δ** (the delta-rule memory) whose read is added in. Below each Δ is a
   flip-flop **S**, its memory state: a solid arrow from Δ down into S (the write) and a dashed arrow from S back
   up into Δ (the old state it updates). Under the bars, **9 × (conv 3×3 + ReLU), then 1 × conv 1×1** names the
   mixing, and **81×21×24×24** is the size of the block's memory. The caption reads "each block: u = x +
   1×1(9 × (conv 3×3 + ReLU)), then x′ = u + (delta-rule memory Δ read)".
6. A dashed orange frame around block 2, "one block, zoomed in: pane B ▼", points to pane B.
7. The last block's output, the dot labelled **o**, goes straight to the decoder.
8. **text_dec**: one cyan box, **mean over 9×9 → 256**, "no weights".
9. **lmhead 256 → 256 = I (fixed)**, hatched grey: the identity, so the mean is the logits.
10. **softmax + sample**, pink. A line from it runs along the top back to the input mux, labelled
    "the sampled byte → the next tick's input (training: the dataset's)".

Below the diagram, the **Legend** lists these colours, the (+) residual add, the flip-flop symbol ("D flip-flop
register, clocked every tick (S and the FIFO: reset at each document start)") and the two arrow styles.

### Pane B (bottom): one block

Its title says all 4 blocks have this structure, each with its own weights and memory; the subtitle gives x as
256×9×9 per tick, H = 21 heads of d = 24 at each of the 81 positions, that every operation is per position except
the 3×3 convs, and the base windows exp(−λ), learned, all starting at 1 tick; from step 31.55M pulled toward a
ladder 1 … 8,192 ticks.

Left to right along the main line:

1. **x from below** (the previous block's output, or the input grid for block 1) splits: one branch goes
   through nine green bars, **conv 3×3 · ReLU**, and a blue **1×1 conv (linear)**, in series; the other
   runs underneath as the skip, labelled "spatial mixing, per tick". They meet at a **(+)**. The sum is **u**.
2. From u, the main line runs straight right to a final **(+)** and on as **x′ to the next block**.
3. Below, u fans out into five 1×1 convs ("per position: 21 heads × 24"): **1×1 conv → q** (query), **1×1 conv →
   k** (key) and **1×1 conv → v** (value) in blue, which all pass through one purple box, **dw conv 3×3 × 4
   ticks (causal) + residual**; q and k then each pass a brown **L2** box. **1×1 conv → β** ("write strength
   σ(·)") and **1×1 conv → α** ("decay exp(−2 exp(λ) σ(·))") are orange. A dashed box under α, **document start:
   S and the FIFO zeroed**, marks the reset.
4. k, v, β and α enter the large yellow **gated delta rule** box: "S ← α · S (I − β k kᵀ) + β v kᵀ", "erase what
   k pointed at, write v there, decay the rest by α", "per position, per head: d×d = 24×24, about 3d² MACs each
   per tick", and in bold "no weights of its own: S is state (fast weights), learned only through the 1×1 convs
   feeding it".
5. Under it, the flip-flop **S**, "81 × 21 × 24×24 = 979,776", with a solid arrow in from the update and a dashed
   arrow, labelled **S (t−1)**, back into it.
6. The updated memory, **S (t)**, goes up to **read S q** (yellow), which also takes q from the L2 box along the
   top. The read goes to **1×1 out** (blue), then up, labelled **y**, into the final (+).
7. The panel **training vs inference**, at the right: in training, everything before Δ runs on all 256 ticks of
   a window (16 rows) at once, and q, k, v, β, α for the window go to a chunked scan (the WY form of the delta
   rule) that gives every S q exactly; the state carries on between windows, and the gradient stops at a
   window's start. In inference it runs one tick at a time: per block it holds S and the 3-tick q, k, v FIFO, and
   does the convs, five 1×1 projections, and 81 × 21 small 24×24 updates and reads, with the same results as
   training, by construction.

Pane B's legend repeats the colours used there and adds: L2 (q, k scaled to unit length per head, which keeps S
bounded), the conv 3×3 + ReLU (no BatchNorm; He init, bias 0), the causal depthwise conv on q, k, v (a FIFO of
the 3 past ticks), the gate formulas β = σ(·) and α = exp(−2 exp(λ) σ(·)) with λ per head, (+) as the residual
add, and the note that S and the FIFO are reset at each document start.

## Training (for reference)

- From scratch, in one continuous run (v791 to step 31,552,208, v802 to step 35,675,344, then v803, each continued from the last one's checkpoint), still going: the published weights are replaced
  as it improves, and the [model card](https://huggingface.co/siliconperception/vla) gives the step they were taken at, the
  bytes and updates so far, the scores, the training chart and the full log. A step is one tick (one byte) for
  each of 16 rows, so 16 bytes per step and 4,096 per optimizer update.
- Data: FineWeb sample-10BT, text only, as UTF-8 bytes. Every document is read once, in a random order (seeded
  by the run): a resume goes on in the same order past every document already read, so no document is trained
  on twice. 1 document in 32, chosen by a hash of its text, is held out for evaluation.
- Each row trains on windows of 256 consecutive ticks. Within a window the convs run on all ticks at once, and
  the memories are trained over the whole window by an exact chunked parallel scan. The state carries on from
  one window into the next, but the gradient stops at a window's start. The spatial mixing of each block, and
  each block's activations, are recomputed in the backward pass to save memory.
- **Document starts:** the state (memories and FIFOs) is reset to zero at every document start, in training as
  in evaluation.
- Optimizer: plain SGD (no momentum) on every trained parameter, no weight decay, no gradient clipping. The
  learning rate η ramps linearly from 0 to 1.0 over the first 1,000,000 steps and is then held at 1.0. The
  sharpness λ, the top eigenvalue of the training-loss Hessian on one 256-tick window, is measured every 50,000
  steps by 8 Lanczos iterations on central finite-difference Hessian-vector products (warm-started from the
  last top eigenvector) and only logged: after the ramp it sits at about 2/η, the edge of stability (Cohen et
  al. 2021), where gradient descent on a quadratic of curvature λ stops being stable. Whenever the loss
  became non-finite, the run resumed from its last checkpoint (at most 50,000 steps back) and went on with
  documents it had not read. The learning rate and the number of these restarts at the published step are on
  the [model card](https://huggingface.co/siliconperception/vla).
- From step 31,552,208 a weight-decay-like pull toward a ladder: in each block the 21 heads, ranked by their mean log window, are pulled toward 21 targets log-spaced from 1 to 8,192 ticks, the shortest head to the lowest (0.01 × the mean squared distance in log τ, applied as a gradient on log α). The ladder sees each window through a smooth ceiling, 1/(1/τ + 1/65,536), so its gradient stays bounded when a gate asks to keep its memory all but forever. From 31,552,208 to 35,675,344 (v802) the memory's own windows had that ceiling too; from 35,675,344 (v803) they have none. Before 31,552,208 there was no penalty or prior on the windows. Cross-entropy is the mean over the bytes predicted.
- **Published weights:** an exponential moving average of the trained weights, θ̄ ← θ̄ + (θ − θ̄)/300 after every
  update, kept through the whole run. It removes most of the update-to-update noise; the
  [model card](https://huggingface.co/siliconperception/vla) gives how much it gains over the weights it averages.
- Fixed, with no weights: the one-hot input and the identity output.
- Numerics: the convs and the q, k, v projection run in bf16 on the GPU, the rest in TF32. In float64, the
  parallel scan equals one-tick stepping to about 1e-14.

The training chart and the full training log of the published weights are on Hugging Face with the weights
([train.png](https://huggingface.co/siliconperception/vla/blob/main/train.png),
[train.log](https://huggingface.co/siliconperception/vla/blob/main/train.log)); `python tools/chart.py --log train.log`
redraws the chart from the log. The log is plain text: a STEP line every 256 steps (loss, gradient norm, η, mean τ
and β), the evals, the sharpness measurements (SHARP), the learned windows (MEM) and the generated samples (GEN,
GENSCORE). Every sample generated for the published weights, in full, is in
[samples.md](https://huggingface.co/siliconperception/vla/blob/main/samples.md).

## References

The model combines ideas from these papers:

- **Delta-rule fast-weight memory:** I. Schlag, K. Irie, J. Schmidhuber, *Linear Transformers Are Secretly Fast
  Weight Programmers* (2021), [arXiv:2102.11174](https://arxiv.org/abs/2102.11174).
- **Matrix-valued recurrent state, linear attention as an RNN:** A. Katharopoulos et al., *Transformers are RNNs:
  Fast Autoregressive Transformers with Linear Attention* (2020), [arXiv:2006.16236](https://arxiv.org/abs/2006.16236).
- **Gated delta rule (decay α with write strength β, L2-normalized q and k):** S. Yang, J. Kautz,
  A. Hatamizadeh, *Gated Delta Networks: Improving Mamba2 with Delta Rule* (2024),
  [arXiv:2412.06464](https://arxiv.org/abs/2412.06464).
- **Chunked parallel training of the delta rule (WY form):** S. Yang, B. Wang, Y. Zhang, Y. Shen, Y. Kim,
  *Parallelizing Linear Transformers with the Delta Rule over Sequence Length* (2024),
  [arXiv:2406.06484](https://arxiv.org/abs/2406.06484).
- **Data-dependent scalar decay per head:** T. Dao, A. Gu, *Transformers are SSMs: Generalized Models and
  Efficient Algorithms Through Structured State Space Duality* (2024), [arXiv:2405.21060](https://arxiv.org/abs/2405.21060).
- **Short causal conv before the memory:** D. Y. Fu et al., *Hungry Hungry Hippos: Towards Language Modeling with
  State Space Models* (2022), [arXiv:2212.14052](https://arxiv.org/abs/2212.14052); A. Gu, T. Dao, *Mamba:
  Linear-Time Sequence Modeling with Selective State Spaces* (2023), [arXiv:2312.00752](https://arxiv.org/abs/2312.00752).
- **Recurrent state at every position of a conv grid:** X. Shi et al., *Convolutional LSTM Network: A Machine
  Learning Approach for Precipitation Nowcasting* (2015), [arXiv:1506.04214](https://arxiv.org/abs/1506.04214).
- **Residual blocks:** K. He et al., *Deep Residual Learning for Image Recognition* (2015),
  [arXiv:1512.03385](https://arxiv.org/abs/1512.03385).
- **Initialization for ReLU convs:** K. He, X. Zhang, S. Ren, J. Sun, *Delving Deep into Rectifiers: Surpassing
  Human-Level Performance on ImageNet Classification* (2015), [arXiv:1502.01852](https://arxiv.org/abs/1502.01852).
- **Optimizer:** J. Cohen, S. Kaur, Y. Li, J. Z. Kolter, A. Talwalkar, *Gradient Descent on Neural Networks Typically Occurs at
  the Edge of Stability* (2021), [arXiv:2103.00065](https://arxiv.org/abs/2103.00065) (the sharpness, the edge of stability).
- **Weight averaging:** B. T. Polyak, A. B. Juditsky, *Acceleration of Stochastic Approximation by Averaging*
  (1992), [doi:10.1137/0330046](https://doi.org/10.1137/0330046).
- **Training data:** G. Penedo et al., *The FineWeb Datasets: Decanting the Web for the Finest Text Data at
  Scale* (2024), [arXiv:2406.17557](https://arxiv.org/abs/2406.17557).

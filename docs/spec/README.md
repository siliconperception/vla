# VLA functional specification (model)

This is what the model computes, tick by tick, for the published configuration (`siliconperception/vla`,
run v760, a ConvDelta model). It specifies the function, not an implementation. `vla.py` is the reference:
where this text and the code disagree, the code is right and this text is a bug.

![One clock tick of the model](../figures/vla_v760.svg)

## Dimensions

| Symbol | Value | Meaning |
|---|---|---|
| S | 9 | grid side (positions P = S × S = 81) |
| C | 256 | channels of the working grid x, through every block |
| B | 7 | ConvDelta blocks, in series |
| H | 12 | memory heads per block at each grid position |
| d | 24 | key, query and value width of a head (each memory is d × d) |
| n | 5 | 3×3 convs per block |
| T_q | 4 | ticks spanned by the causal conv on q, k, v (this tick and the 3 before it) |
| E | 256 | token embedding width (pythia-31m) |
| V | 50,304 | vocabulary (pythia-31m BPE), plus `<NUL>` as an input |
| f | 25 Hz | tick rate in training; one token per tick |

## State

Everything carried from one tick to the next, 5,388,768 values in all, fixed in size:

| Part | Shape | Values |
|---|---|---|
| Per block b = 1 … 7: memories M_b | 81 positions × 12 heads × 24 × 24 | 559,872 |
| Per block b = 1 … 7: q, k, v FIFO F_b | the last 3 ticks × 864 channels × 81 positions | 209,952 |
| **Total** | 7 × 769,824 | **5,388,768** |

There is no token history and no other register. The state never grows. It is set to zero at the start of every
example (a document, opened by `<NUL>`), in training and in evaluation: the memories M and the FIFOs F are zeroed
together. The model has no normalization statistics: there is no BatchNorm anywhere.

## Notation

- RMS(z): z / √(mean over channels of z² + ε), ε = 1e-12, for the token embedding.
- σ: the logistic sigmoid. ⊙: elementwise product. Conv k×k: zero padding unless "unpadded" is stated.
- Every 1×1 conv acts at each grid position separately; only the k×k convs (k ≥ 3) mix neighbouring positions.

## One tick

Input: the current token id w_t (or `<NUL>`, "nothing this tick"). Output: the next-token distribution and the
sampled token.

### 1. Input grid

1. **Embed.** e = RMS(Embed(w_t)), with the frozen pythia-31m embedding (V → E = 256); e = 0 for `<NUL>`.
2. **Replicate.** The same vector e at all 81 grid positions.
3. **Mix channels.** x = Conv1×1_in(e), 256 → 256, at each position (so every position starts out equal; the
   3×3 convs' zero padding is what first tells the positions apart).

Only the current token enters. Everything the model knows about earlier tokens is in its state.

### 2. Seven ConvDelta blocks

Each block b = 1 … 7 maps x (256 × 9 × 9) to x′ of the same shape, using and updating its memories M_b and its
FIFO F_b. All seven have this structure, each with its own weights:

1. **Spatial mixing.** u = x + Conv1×1_mix(Z(x)), where Z is 5 × [Conv3×3 (256 → 256) → ReLU] and
   Conv1×1_mix (256 → 256) is linear, initialized to the identity. The residual goes around all five convs and
   the 1×1, so u can carry signed values.
2. **Projections**, at each position p, from u:
   - z_t = Conv1×1_qkv(u), 256 → 864 = 3 × 12 × 24.
   - A causal depthwise conv over this tick and the last three: [q, k, v] = z_t + c + Σ_{j=0…3} K_j ∗ z_{t−j},
     where each of the 864 channels has its own 3×3 kernel K_j per lag j (zero padded on the grid) and its own
     bias c, all initialized to 0. z_{t−1}, z_{t−2}, z_{t−3} come from the FIFO F_b, which then shifts in z_t.
     A lag never reaches back past the document start (the FIFO is zero there).
   - The 864 channels split into one query, key and value of width 24 per head; q and k are scaled to unit
     length per head (L2).
   - β = σ(g_β) and α = exp(−2σ(g_α) / w_{b,h}), with (g_β, g_α) = Conv1×1(u), 256 → 2 × 12 (weights and
     bias initialized to 0). β ∈ (0, 1) is the write strength. α ∈ (0, 1) is the decay: the head forgets over a
     window of τ = −1/log α = w_{b,h} / (2σ(g_α)) ticks, at least w/2 and with no upper bound (σ(g_α) → 0 keeps
     the memory almost unchanged). At g_α = 0, τ = w. The base window w_{b,h} = exp(−λ_{b,h}) is a trained
     parameter per block and head, started log-spaced from 1 to 64 ticks over each block's 12 heads. The values
     the published weights have learned, and the mean per-token window the gate opens in training (much longer
     than these bases), are listed on the [model card](https://huggingface.co/siliconperception/vla), since they change with every weights release.
3. **Gated delta rule**, for each position p and head h, on that position's memory M (24 × 24):

   M ← α · M · (I − β k kᵀ) + β v kᵀ

   That is: decay the whole memory by α, erase what it held at key k (in proportion β), and write v there.
   With unit k and β < 1 the erase step cannot grow M, so the memory stays bounded.
4. **Read.** o_h = M q, with the memory just written: 12 heads × 24 = 288 values per position.
5. **Output.** y = Conv1×1_out(o), 288 → 256 (weights initialized to 0.1 × PyTorch's default, bias to 0), and
   x′ = u + y.

The memories have no weights of their own: M is state, a fast weight written every tick. It is shaped only by
the projections feeding it.

### 3. Output and decoding

1. **Decode** the last block's x′ with no weights at all: its mean over the 81 grid positions (256 = E
   channels), then the frozen pythia-31m output layer (E → V). There is no `<NUL>` logit: the model never
   outputs `<NUL>` (it is only an input, at a document start). Embedding rows the tokenizer never uses are masked
   off.
2. **Emit.** Softmax, then min-p sampling: only tokens with at least p_min times the top token's probability
   are kept. p_min is stored with the weights; in training it is adjusted so that the model's own text,
   generated from `<NUL>`, scores a fluency of 100 (the current value is on the [model card](https://huggingface.co/siliconperception/vla)).
3. The sampled token is the next tick's input (in training, the dataset's next token is).

### Cost per tick

About 1.93 G multiply-accumulates per tick, 87 % of them in the 35 3×3 convs of the blocks (47.8 M each). Per
block, the 1×1 convs take about 29.7 M, the causal conv on q, k, v 2.5 M, and the 81 × 12 memory updates and
reads about 1.7 M. The decoder is one average (about 21 K additions), the input mix takes 5.3 M and the output layer
12.9 M. At 500 Hz that is 0.97 T multiply-accumulates per second, and every tick does exactly the same work.

### Streaming on a chip

Every 3×3 conv can be computed row by row from a line buffer of a few rows of its input. The skips are cheap:
the one around a block's convs spans a single block, and the one around the memory read is per position. No
full copy of an activation grid has to be held from one layer to a later one, except the q, k, v FIFO, which is
part of the state. There is no normalization to fold: every conv is followed only by a ReLU or nothing.

## Parameters

| Part | Parameters | Trained |
|---|---|---|
| Input: Conv1×1_in (256 → 256) | 65,792 | yes |
| Per block: 5 × Conv3×3 (256 → 256) | 2,950,400 | yes |
| Per block: Conv1×1_mix (256 → 256) | 65,792 | yes |
| Per block: q, k, v (1×1, 256 → 864) | 222,048 | yes |
| Per block: q, k, v causal conv (depthwise 3×3 × 4 ticks, 864 channels) | 31,968 | yes |
| Per block: β, α gates (1×1, 256 → 24) | 6,168 | yes |
| Per block: base windows λ (one per head) | 12 | yes |
| Per block: Conv1×1_out (288 → 256) | 73,984 | yes |
| 7 blocks | 23,452,604 | yes |
| Decoder (the mean over the grid) | 0 | |
| Token embedding | 12,877,824 | frozen |
| Output layer | 12,877,824 | frozen |
| **Total** | **49,274,044** (23,518,396 trained) | |

## The figure

[`docs/figures/vla_v760.svg`](../figures/vla_v760.svg) draws one clock tick (40 ms at 25 Hz) in two
panes, 1920 × 2160. Colours encode the kind of operation, the same in both panes: grey hatched = frozen
(embedding, output layer); violet = RMS norm and replication; blue = linear 1×1 convs; green = conv 3×3 +
ReLU; purple = the causal depthwise conv on q, k, v; yellow = the delta-rule memory (Δ) and its read;
orange = the β, α gates; brown = L2 normalization; cyan = the decoder (one average); pink = softmax and sampling. A box
drawn like a D flip-flop (Q, D and a clock notch) is state: a register written once per tick. Solid arrows are
data and state paths; dashed arrows carry the old state into an update.

### Pane A (top): the whole model

The subtitle line gives the configuration: `--lm` (text only), C 256, the 9×9 grid, 7 blocks, H 12 heads × d 24
per position, 25 Hz, 23.52 M trained parameters, a fixed state of 5,388,768 values, the input as this token
copied to every grid position, training on 256-tick windows with every document reset, and plain SGD, its
learning rate ramped to 1/λ₀ and then held.

Left to right:

1. **text** enters at the left through an input mux.
2. **tok_embed (frozen)**, hatched grey: pythia-31m, 50304 × 256.
3. **RMS · replicate 1×1 → 9×9**, violet: the embedding scaled to unit RMS and copied to every position
   (labelled **256×9×9**).
4. **ctx_cat 1×1 256 → 256**, blue: the channel mix (input step 3).
5. **block 1 … block 7**, seven rounded light-blue boxes in series. Inside each, left to right: five green bars
   (the five conv 3×3 + ReLU) and a blue bar (the 1×1), a skip line from the block's input over them to a
   **(+)**, then a yellow circle **Δ** (the delta-rule memory) whose read is added in. Below each Δ is a
   flip-flop **S**, its memory state: a solid arrow from Δ down into S (the write) and a dashed arrow from S back
   up into Δ (the old state it updates). Under each block, **5 × conv, 1×1** names the mixing and
   **81×12×24×24** is the size of the block's memory. The caption reads "each block: u = x + 1×1(5 × (conv 3×3 +
   ReLU)), then x′ = u + (delta-rule memory Δ read)".
6. A dashed orange frame around block 2, "one block, zoomed in: pane B ▼", points to pane B.
7. The last block's output, the dot labelled **o**, goes straight to the decoder.
8. **text_dec**: one cyan box, **mean over 9×9 → 256**, "no weights".
9. **lmhead 256 → 50304 (frozen)**, hatched grey.
10. **softmax + sample**, pink. A line from it runs along the top back to the input mux, labelled
    "the sampled token → the next tick's input (training: the dataset's)".

Below the diagram, the **Legend** lists these colours, the (+) residual add, the flip-flop symbol ("D flip-flop
register, clocked every tick (S and the FIFO: reset at each document start)") and the two arrow styles.

### Pane B (bottom): one block

Its title says all 7 blocks have this structure, each with its own weights and memory; the subtitle gives x as
256×9×9 per tick, H = 12 heads of d = 24 at each of the 81 positions, that every operation is per position except
the 3×3 convs, and the base windows exp(−λ), learned, starting log-spaced over the heads from 1 to 64 ticks,
pulled toward a power-law spread.

Left to right along the main line:

1. **x from below** (the previous block's output, or the input grid for block 1) splits: one branch goes
   through five green bars, **conv 3×3 · ReLU**, and a blue **1×1 conv (linear)**, in series; the other
   runs underneath as the skip, labelled "spatial mixing, per tick". They meet at a **(+)**. The sum is **u**.
2. From u, the main line runs straight right to a final **(+)** and on as **x′ to the next block**.
3. Below, u fans out into five 1×1 convs ("per position: 12 heads × 24"): **1×1 conv → q** (query), **1×1 conv →
   k** (key) and **1×1 conv → v** (value) in blue, which all pass through one purple box, **dw conv 3×3 × 4
   ticks (causal) + residual**; q and k then each pass a brown **L2** box. **1×1 conv → β** ("write strength
   σ(·)") and **1×1 conv → α** ("decay exp(−2 exp(λ) σ(·))") are orange. A dashed box under α, **document start:
   S and the FIFO zeroed**, marks the reset.
4. k, v, β and α enter the large yellow **gated delta rule** box: "S ← α · S (I − β k kᵀ) + β v kᵀ", "erase what
   k pointed at, write v there, decay the rest by α", "per position, per head: d×d = 24×24, about 3d² MACs each
   per tick", and in bold "no weights of its own: S is state (fast weights), learned only through the 1×1 convs
   feeding it".
5. Under it, the flip-flop **S**, "81 × 12 × 24×24 = 559,872", with a solid arrow in from the update and a dashed
   arrow, labelled **S (t−1)**, back into it.
6. The updated memory, **S (t)**, goes up to **read S q** (yellow), which also takes q from the L2 box along the
   top. The read goes to **1×1 out** (blue), then up, labelled **y**, into the final (+).
7. The panel **training vs the chip**, at the right: in training, everything before Δ runs on all 256 ticks of
   a window (16 rows) at once, and q, k, v, β, α for the window go to a chunked scan (the WY form of the delta
   rule) that gives every S q exactly; the state carries on between windows, and the gradient stops at a
   window's start. On the chip it runs one tick at a time: per block it holds S and the 3-tick q, k, v FIFO, and
   does the convs, five 1×1 projections, and 81 × 12 small 24×24 updates and reads, with the same results as
   training, by construction.

Pane B's legend repeats the colours used there and adds: L2 (q, k scaled to unit length per head, which keeps S
bounded), the causal depthwise conv on q, k, v (a FIFO of the 3 past ticks), the gate formulas β = σ(·) and
α = exp(−2 exp(λ) σ(·)) with λ per head, (+) as the residual add, and the note that S and the FIFO are
reset at each document start.

## Training (for reference)

- From scratch, in one run (v760) with one architecture and one optimizer setting, still going: the
  published weights are replaced as it improves, and the [model card](https://huggingface.co/siliconperception/vla) gives the step they were taken at, the
  tokens and updates so far, the scores, the training chart and the full log. A step is one tick (one token) for
  each of 16 rows, so 16 tokens per step and 4,096 per optimizer update.
- Data: FineWeb-Edu sample-10BT (about 10 B tokens), text only, every document drawn in a fresh random order
  each pass; 1 document in 32, chosen by a hash of its text, is held out for evaluation.
- Each row trains on windows of 256 consecutive ticks. Within a window the convs run on all ticks at once, and
  the memories are trained over the whole window by an exact chunked parallel scan. The state carries on from
  one window into the next, but the gradient stops at a window's start. Each block's activations are recomputed
  in the backward pass to save memory.
- **Document starts:** the state (memories and FIFOs) is reset to zero at every document start, in training as
  in evaluation.
- Optimizer: plain SGD (no momentum) on every trained parameter, no weight decay, no gradient clipping. The
  learning rate η is set by the sharpness of the initial weights. Before the first update, λ₀, the top eigenvalue
  of the training-loss Hessian on one 256-tick window, is measured by up to 8 Lanczos iterations on central
  finite-difference Hessian-vector products (step 1e-3 × the weight norm, the weights restored exactly after):
  λ₀ = 5.30. η then ramps linearly from 0 to 1/λ₀ = 0.1887 over the first 100,000 steps and is held there
  (Cohen et al. 2021, appendix F: a fixed step from the initial sharpness trains better than one that follows it).
  The sharpness is still measured every 50,000 steps, warm-started from the last top eigenvector, but only
  logged: since the ramp it has stayed well above 2/η (ηλ about 2.5 to 6 so far), beyond the 2 at which
  gradient descent is stable on a quadratic of curvature λ, without diverging; a peak of 2/λ₀ or 1.9/λ₀ diverged within 135,000
  steps on this corpus. The learning rate at the published step is on the [model card](https://huggingface.co/siliconperception/vla).
- **Window prior:** 0.1 × KL(q ‖ p) is added to the loss, per block, averaged over the blocks. q is the
  distribution of every token's window τ = −1/log α over the window's ticks, positions and heads; p puts 60 % of
  the mass below one tick and spreads the rest as a power law, p(τ) ∝ τ^−1.35 e^(−τ/7850), 7,850 ticks being the
  99th percentile document length. Every term is smooth (a soft edge at one tick, the entropy from a Gaussian
  kernel histogram of log τ). It keeps the windows spread over time scales instead of collapsing to a few or
  running away. Training only: it does not change the model.
- Cross-entropy is normalized per word, not per token.
- **Published weights:** an exponential moving average of the trained weights, θ̄ ← θ̄ + (θ − θ̄)/300 after every
  update, kept through the whole run. It removes most of the update-to-update noise; the
  [model card](https://huggingface.co/siliconperception/vla) gives how much it gains over the weights it averages.
- Frozen: the token embedding and the output layer (pythia-31m).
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
- **RMS normalization:** B. Zhang, R. Sennrich, *Root Mean Square Layer Normalization* (2019),
  [arXiv:1910.07467](https://arxiv.org/abs/1910.07467).
- **Tokenizer, frozen embedding and output layer:** S. Biderman et al., *Pythia: A Suite
  for Analyzing Large Language Models Across Training and Scaling* (2023), [arXiv:2304.01373](https://arxiv.org/abs/2304.01373).
- **Optimizer:** J. Cohen, S. Kaur, Y. Li, J. Z. Kolter, A. Talwalkar, *Gradient Descent on Neural Networks Typically Occurs at
  the Edge of Stability* (2021), [arXiv:2103.00065](https://arxiv.org/abs/2103.00065) (the sharpness).
- **Weight averaging:** B. T. Polyak, A. B. Juditsky, *Acceleration of Stochastic Approximation by Averaging*
  (1992), [doi:10.1137/0330046](https://doi.org/10.1137/0330046).
- **Training data:** G. Penedo et al., *The FineWeb Datasets: Decanting the Web for the Finest Text Data at
  Scale* (2024), [arXiv:2406.17557](https://arxiv.org/abs/2406.17557).

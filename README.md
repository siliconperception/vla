# VLA: a recurrent CNN vision-language-action model

`vla.py` is a language model with a fixed-size state and no positional encoding, built from convolutions on a
9 × 9 grid. The published model, v803, is a byte-level ConvDelta model: no tokenizer, one UTF-8 byte per
tick in and out. Its input is only the current byte, one-hot, copied to every grid position. Four residual blocks
follow, each nine 3 × 3 convolutions with ReLU (no normalization; nine are enough for every grid position to see
every other) and a 1 × 1 around a skip, then an associative memory at every grid position (21 heads of 24 × 24)
written by the gated delta rule, each head forgetting over its own learned time scale (all started at 1 tick,
which the input can halve or stretch without limit; from step 31,552,208 each block's heads are pulled toward a
ladder of windows from 1 to 8,192 ticks). Every clock tick the model reads one byte, updates its
memories, and the average of the last block's grid is the next byte's 256 logits. It is trained completely from scratch, in one continuous run on a single consumer GPU (an NVIDIA RTX 4090), so the results are broadly reproducible.

Most commercial applications for autonomous, agile robots do not require superintelligence. They need
conversational common sense, grounded in and modulated by what the device perceives: sound, video, touch. To
achieve superhuman hand-eye coordination, they need it at frame rates up to 500 Hz, with low and deterministic
latency, so the model can sit inside an embedded control loop, and on a power budget a battery can supply.

That rules out a large model streaming its weights from external DRAM. The design target is a
vision-language-action model on a single chip: a CNN is parameter-efficient enough that every weight fits in
on-chip SRAM, so there is no external memory, and the weights stay programmable. Leaving out external memory also
saves power: there are no DRAM chips to keep refreshed and no high-speed interface driving signals between chips,
and reading a weight from on-chip SRAM takes on the order of a hundred times less energy than fetching it from
off-chip DRAM. One set of small convolution kernels is reused at every grid position and every tick, so about
twenty-four million trained weights, all of them in the convolutions (bytes need no embedding or output tables),
drive a state of 5.4 million values. And the state never grows, so every tick does the
same work in the same time, however long the model has been running.

![One clock tick of the VLA](docs/figures/vla_v803.svg)

*One clock tick of the published model, v803. Top: the whole model, text only: the current byte, one-hot, on
every position of the 9 × 9 grid, four ConvDelta blocks, and the decoder (the mean over the grid, which is the next
byte's logits). Bottom: one block, nine 3 × 3 convs and a 1 × 1 around a skip, then a gated delta-rule memory at
every grid position. The [functional spec](docs/spec/README.md) walks through the
figure part by part.*

- **Model:** [huggingface.co/siliconperception/vla](https://huggingface.co/siliconperception/vla)
- **Page:** [siliconperception.github.io/vla](https://siliconperception.github.io/vla/)
- **Functional spec:** [docs/spec](docs/spec/README.md)
- **Paper:** in preparation ([paper/](paper/))

## Quickstart

```bash
git clone https://github.com/siliconperception/vla && cd vla
pip install -r requirements.txt

# generate from the published weights (downloads ~100 MB once); --n counts bytes
for p in "The colors of the rainbow are" \
         "The best way to learn a new language is" \
         "My grandmother's recipe for apple pie starts with" \
         "When you plant a vegetable garden, the first thing to do is" \
         "The history of the bicycle began in"; do
  python vla.py --pretrained --generate --n 800 --prompt "$p" --device cuda
done
# or from nothing: <NUL> alone, no prompt
python vla.py --pretrained --generate --n 1500 --prompt "" --seed 1 --device cuda

# score them on held-out text, in nats per byte (FineWeb, the corpus they were trained on, from the Hugging Face hub)
python vla.py --pretrained --eval --eval_corpora fineweb --eval_docs 100 --device cuda
```

`--pretrained` restores the weights and every setting they were trained with. `--device cpu` works too, more
slowly.

## How it works

Each tick (see [docs/spec](docs/spec/README.md) for the exact computation):

1. The current byte, one-hot over 256 channels, is copied to all 81 positions of the 9 × 9 grid, then mixed by
   a 1 × 1 convolution (256 → 256), in effect a learned byte embedding. Earlier bytes reach the model only through
   its state.
2. Four ConvDelta blocks, in series. Each block:
   - applies nine 3 × 3 convolutions, each followed by a ReLU, and a linear 1 × 1 convolution, around a
     skip, giving u (nine 3 × 3 layers reach 8 positions in every direction: each output sees the whole grid);
   - at every grid position, computes 21 heads of query q, key k, value v (1 × 1 convolutions plus a causal
     depthwise 3 × 3 convolution over the last 4 ticks; q and k unit length), a write strength β and a decay α,
     α = exp(−2σ(g) / w) with a learned base window w per head (all started at 1 tick);
   - updates each head's 24 × 24 memory M by the gated delta rule, M ← α M (I − β k kᵀ) + β v kᵀ: decay,
     erase what was stored at key k, write v there;
   - reads M q and adds it to u through a 1 × 1 convolution.
3. The last block's grid is averaged to one vector of 256 (no weights): those are the next byte's logits. There
   is no output layer.

No convolution reads the state; only the memories carry over from tick to tick. So in training the convolutions
run on all 256 ticks of a window at once, and the memories are trained over the window by an exact chunked
parallel scan (the WY form of the delta rule). The state carries on between windows. On a chip the model runs
one tick at a time, with the same result, and every conv streams row by row from a few-row line buffer.

The state (the memories and the last 3 ticks of q, k, v) is reset to zero at every document start, in training
(`--reset_prob 1`) and in evaluation.

## Training your own

```bash
# The published model's configuration: bytes of FineWeb (sample-10BT, its arrow cache on an SSD; --shards 14
# --shard_offset 1: the 14 training files), every document once in a random order, 16 rows x 256-tick windows,
# every document reset; 4 blocks of 9 He-initialized 3x3 convs, 21 heads of 24, base windows all starting at 1 tick
# with no prior, the decoder the grid average (the logits); plain SGD, the lr ramped from 0 to 1.0 over 1M steps,
# then held; the sharpness logged every 50,000 steps; a running average of the weights (time constant 300 updates)
# is kept and evaluated alongside the live weights; samples at min_p 0.05.
RUN=(--dataset fineweb --mix fineweb:1 --shards 14 --shard_offset 1 --full_shuffle --eval_corpora fineweb
    --lm --tokenizer byte --byte_onehot --context 9 --n_hidden 256 --c_context 256 --linout_kernel 0
    --convdelta 4 --cd_convs 9 --cd_heads 21 --cd_dim 24 --cd_taps 0 --cd_chunk 32
    --cd_mix_out --cd_mix_init he --cd_mix_ckpt --cd_mem_res --cd_no_gp --cd_no_bn --cd_out_init 0.1
    --cd_qkv_conv 3x3x4 --cd_windows 1:1 --tau_pl 0 --dec_pool
    --batch 16 --bptt 256 --ckpt_ticks --reset_prob 1 --clock_hz 25 --nul_weight 1 --loss_norm words
    --optimizer sgd --momentum 0 --weight_decay 0 --weight_ema 300
    --schedule decay --lr_max 1e-9 --lr_final 1.0 --decay_start 0 --decay_steps 1000000 --lr_shape linear
    --sharp 50000 --sharp_iters 8 --min_p 0.05 --fluency_target 0
    --eval_interval 50000 --checkpoint 50000
    --save checkpoint/my_run.pt --log log/exp.my_run)

# v791: from scratch to step 31,552,208 (--run_steps 31552208; a resume, --load checkpoint/my_run.pt with the same
# flags, goes on in the same data order past every document already read)
python vla.py "${RUN[@]}" --run_steps 31552208

# v802: v791's checkpoint continued to step 35,675,344 with each block's heads pulled toward a ladder of windows
# log-spaced from 1 to 8,192 ticks (ramped in over 200,000 steps) and a smooth ceiling of 65,536 ticks on every window
python vla.py "${RUN[@]}" --load checkpoint/my_run.pt --run_steps 4123136 \
    --cd_tau_cap 65536 --tau_ladder 0.01 --tau_ladder_range 1:8192 --tau_ladder_ramp 200000

# v803: v802's checkpoint continued with the memory's ceiling removed and kept only in the ladder (which sees
# each window through it, so its gradient stays bounded); the model card gives the step of the published weights
python vla.py "${RUN[@]}" --load checkpoint/my_run.pt \
    --cd_tau_cap 0 --tau_ladder 0.01 --tau_ladder_range 1:8192 --tau_ladder_cap 65536 --tau_ladder_ramp 0
```

The published weights are this run's running average (`--use_ema 300` on `--load` gives the same weights from a
checkpoint); `--load` resumes a checkpoint with its optimizer state and its average. The run is still going, and
the weights on Hugging Face are replaced as it improves: the [model card](https://huggingface.co/siliconperception/vla) gives
their step, scores and samples, with the training chart and the full log.

![The training run of the published weights](https://huggingface.co/siliconperception/vla/resolve/main/train.png)

*The run that produced the published weights, drawn from its log
([train.log](https://huggingface.co/siliconperception/vla/blob/main/train.log)) by `python tools/chart.py --log train.log`:
loss and held-out eval (trained and averaged weights), gradient norm and learning rate, mean memory window and
write strength, and the measured sharpness λ against 2/η.*

The same `vla.py` also trains the earlier register models (`--ctx_ema`, `--write_gate`, `--layers`) and
multimodal runs (`--mix` with image and video corpora, `--streams 3`). `tools/run.sh` is the launcher used for
every published run: it records the full command line and keeps the log and checkpoint names in step. Local
corpora (BabyLM, image and video features) are built by the `tools/*_prep.py` scripts under `$VLA_DATA`
(default `/data`).

## Repository

| Path | What |
|---|---|
| `vla.py` | model, training, evaluation, generation, hub export (`--push`) and import (`--pretrained`) |
| `tools/` | launcher, watchers, data preparation, reference scoring, figures, release pages |
| `docs/` | this project's web page, figures, functional spec and the published run's training log |
| `paper/` | the white paper (in preparation) |
| `tests/` | smoke test |
| `archive/` | earlier Silicon Perception projects (IE120R image encoder, DX120P pose decoder, CNN_LM), kept for reference |

## Built on

- Gated delta rule: S. Yang, J. Kautz, A. Hatamizadeh, [Gated Delta Networks: Improving Mamba2 with Delta Rule](https://arxiv.org/abs/2412.06464) (2024)
- Chunked parallel training of the delta rule: S. Yang et al., [Parallelizing Linear Transformers with the Delta Rule over Sequence Length](https://arxiv.org/abs/2406.06484) (2024)
- Delta-rule fast weights: I. Schlag, K. Irie, J. Schmidhuber, [Linear Transformers Are Secretly Fast Weight Programmers](https://arxiv.org/abs/2102.11174) (2021)
- Matrix-valued recurrent state: A. Katharopoulos et al., [Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention](https://arxiv.org/abs/2006.16236) (2020)
- Data-dependent decay per head: T. Dao, A. Gu, [Transformers are SSMs](https://arxiv.org/abs/2405.21060) (Mamba-2, 2024)
- Short causal conv before the memory: D. Y. Fu et al., [Hungry Hungry Hippos](https://arxiv.org/abs/2212.14052) (2022); A. Gu, T. Dao, [Mamba](https://arxiv.org/abs/2312.00752) (2023)
- A state at every position of a conv grid: X. Shi et al., [Convolutional LSTM Network](https://arxiv.org/abs/1506.04214) (2015)
- Residual blocks: K. He et al., [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385) (2015); their initialization: K. He et al., [Delving Deep into Rectifiers](https://arxiv.org/abs/1502.01852) (2015)
- Optimizer: plain SGD, the sharpness measured as at the edge of stability: J. Cohen et al., [Gradient Descent on Neural Networks Typically Occurs at the Edge of Stability](https://arxiv.org/abs/2103.00065) (2021); weight averaging: B. T. Polyak, A. B. Juditsky, [Acceleration of Stochastic Approximation by Averaging](https://doi.org/10.1137/0330046) (1992); data (FineWeb): G. Penedo et al., [The FineWeb Datasets](https://arxiv.org/abs/2406.17557) (2024)

## License

MIT, Copyright (c) 2024-2026 Silicon Perception Inc. See [LICENSE](LICENSE). The license covers the software and
the published weights; it grants no patent rights (see [PATENTS](PATENTS)). The published model has no
third-party weights. Runs on a pythia tokenizer (`--tokenizer pythia31m`) use EleutherAI's frozen
[pythia-31m](https://huggingface.co/EleutherAI/pythia-31m) embedding and output layer (Apache-2.0). Image runs (`--image_encoder`) add a
frozen ResNet-50 from [timm](https://huggingface.co/timm/resnet50.a1_in1k) (Apache-2.0).

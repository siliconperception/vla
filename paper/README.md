# Paper (in preparation)

An arXiv-style white paper on the recurrent CNN VLA. It covers:

- **The architecture:** ConvDelta blocks of 3 × 3 convolutions on a 9 × 9 grid, each followed by a gated
  delta-rule memory at every grid position, with a fixed-size state and the same work every tick.
- **Memory time scales:** fixed base decay windows, log-spaced over all heads, that the input can move within a
  band, compared with learned windows.
- **Training:** windows trained at once by an exact chunked parallel scan, with the state carried between windows.
- **Results:** against pythia-70m at matched training tokens and fully trained, on held-out FineWeb-Edu, FineWeb
  and BabyLM text, and on BLiMP and ComVE minimal pairs, with the use of context by position in the document.
- **The path to a single chip and its limits.**

The LaTeX source and the built PDF will live here. Figures come from `../docs/figures/`; the published model is
described in `../docs/spec/README.md`.

## Experiment plan (draft, 2026-11-11)

The aim is that every constant in the training procedure is either justified in the text, shown not to matter,
or chosen by an ablation reported in the paper. The reference configuration is the current run: a 9 × 9 grid,
256 channels, 7 ConvDelta blocks of 6 heads × 32, a 3 × 3 × 4 q, k, v conv, windows that start at 16 ticks under
a smooth ceiling of 2w (`--cd_ceil`), AdamW, FineWeb-Edu, a 1B-token budget.

Throughput is about 70 steps/s (16 tokens per step), so 1M steps take about 4 hours and the full budget
(62.5M steps) about 10 days. Ablations therefore run at a short horizon and only the headline runs go the full
budget.

### 0. Clean reproduction command (before any ablation)

- Strip the flags left from the video and audio runs (`--clock_hz`, `--loss_norm`, `--nul_weight`, `--streams`,
  `--fifo3`, the audio flags, `--ctx_ema`, `--depth`, `--n_hidden`). Check each is inert on the ConvDelta text
  path: rerun a checkpoint's eval with and without it and require identical scores.
- The paper gives one minimal command line with only the active flags; every result is produced from it plus
  the stated overrides.

### 1. Evaluation protocol (fixed first, so the ablations are measurable)

- **A large final held-out set** (for example 5,000 FineWeb-Edu documents, about 5M tokens), scored once per
  reported model. The 100-document eval used during training is for monitoring only. Its noise is a few
  hundredths of a nat, the size of the effects being compared.
- **Seeds.** Three seeds for the headline comparison and for the baseline of each ablation, so every difference
  is reported against the measured run-to-run spread.
- **Raw and averaged weights.** Report both the raw weights and the weight EMA (time constant 300 updates) for
  every result, and say which one the headline uses.
- **Context use** (EVALX, the gain from distant context by position): more rows for the final numbers. Define
  the metric in the text.
- **Generation fluency** (GENSCORE / min_p, scored by a frozen pythia-70m between real and word-shuffled text):
  define it precisely or move it to an appendix. Standard benchmarks (BLiMP, ComVE) carry the main claims.

### 2. Essential ablations

Each at 4M steps (64M tokens), with a short linear decay to zero over the last 10% so that runs are compared
annealed, against the same-length reference.

| # | Constant | Reference | Variants | Question answered |
|---|---|---|---|---|
| A1 | lr schedule | 20K warmup, constant 1e-3 | + cosine decay to 10%; + linear decay over the last 20%; reduce-on-plateau | Are the reported results converged? (A constant lr understates the final loss.) |
| A2 | peak lr | 1e-3 | 5e-4, 2e-3 | Is the reference near the optimum? |
| A3 | BPTT length | 256 ticks | 64, 128, 512 | How do windows of thousands of ticks learn when gradients reach back 256? |
| A4 | window start w | 16 for every head | 4, 64; log-spaced 1..1024 | Does the start matter once w is learned? |
| A5 | window ceiling | smooth 2w, w learned | w frozen (fixed ceiling); default gate (floor w/2, no ceiling); τ² penalty | Is the bound needed, and does it cost long-range use? |
| A6 | q, k, v FIFO taps T | 4 | 1 (none), 2, 8 | What the short conv contributes beside the memories |
| A7 | warmup length | 20K steps | 5K, 50K | Sensitivity only |

A1 decides the schedule used by every later full-budget run, so it runs first.

### 3. Secondary checks (one run each, or a sentence in the text)

- **Batch size** (16 rows): 8 and 32 at equal tokens.
- **AdamW** (β 0.9, 0.95; weight decay 0.01, memory and gate parameters exempt): one run with decay on every
  parameter; the β values cited as standard.
- **BatchNorm in a streaming model:** show that streaming inference (one token at a time from a reset state)
  reproduces the batch eval exactly, and give the momentum (0.1) as the configuration.
- **The 0.05-tick floor of `--cd_ceil`:** 0.01 and 0.2, expected to make no difference (a numerical guard, not a
  model choice).
- **Architecture shape** (grid, channels, blocks, heads, convs per block, kernel sizes): stated as the
  configuration, with a table of the variants tried in development (grids 7 × 7 to 13 × 13, convs per block 3
  against 5, block counts) rather than new runs.

### 4. Settings justified in the text, no ablation

- State reset at every document start (`--reset_prob 1`).
- No gradient clipping and no hard clamps anywhere: every bound is a smooth function (sigmoid, tanh), a design
  principle of the model.
- Zero-initialized gates and memory read-out (τ = w and β = 0.5 at the start; each block starts as the identity
  plus its convs).
- The chunked parallel scan (`--cd_chunk`) and checkpointing are exact rewrites: speed only.
- The 1B-token budget, about 40 tokens per trained parameter, compared with the compute-optimal figure of about
  20 (Hoffmann et al. 2022) and with pythia-70m's training.

### 5. Order and cost

1. Clean command and inertness checks (hours, CPU and short GPU evals).
2. Large eval set built and the current model scored (hours).
3. A1, then A2 (6 runs, about 4 days).
4. A3 to A7 (about 14 runs, about 10 days).
5. Headline runs at the full budget with the chosen settings, 3 seeds (about 30 days of GPU time on one GPU;
   the 2-seed fallback is about 20).
6. Secondary checks, fitted around the headline runs.

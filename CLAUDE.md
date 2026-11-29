# CLAUDE.md

Guidance for Claude Code (claude.ai/code) in this repository.

## Project

`vla.py` is the whole model: a recurrent CNN (`--layers` in series) whose state is K 2-D register grids per
layer (plus, with `--attn`, a fixed-size recall ring), trained one token per row per step with truncated backpropagation through time. It trains, evaluates (`--eval`), generates (`--generate`),
exports to the Hugging Face hub (`--push`) and loads from it (`--pretrained`). The model is specified in
`docs/spec/README.md`; when the spec and the code disagree, fix the spec (its template, see Releases).

## Layout

- `vla.py`: everything above; its `--help` is the reference for flags.
- `tools/`: `run.sh` (the launcher: records the resolved command line in `./doit`, keeps `log/exp.<name>` and
  `checkpoint/<name>.pt` in step), `snapwatch.sh`, `logwatch.py`, `chart.py` (plots a log: `--log log/exp.<name>`, `--save` for a file), the `*_prep.py` data builders, `pairs_ref.py`.
- `docs/`: the github.io page (`index.html`), figures, functional spec, model card.
- `paper/`, `tests/` (`tests/smoke.sh`: CPU, network), `archive/` (retired projects, not maintained).
- Local only (gitignored): `checkpoint/`, `log/`, `lab/` (the research record), `doit`.

## Releases

Hugging Face holds one model, `siliconperception/vla`, overwritten by each release (history squashed to one commit).
Two kinds (procedure in detail: `tools/release_weights.py`'s docstring):

- **Full release** (a new run becomes the release): edit `tools/release/*.in` and `tools/release/release.json`,
  run `python tools/release_docs.py github` (writes `README.md`, `docs/index.html`, `docs/spec/README.md`), commit
  and `git tag vNNN`, then `python tools/release_weights.py --ckpt <copy> --log log/exp.<run> --out <dir> --push
  --force` (the first push of a version skips the score gate).
- **Weights release** (same run, better weights; Hugging Face only): `vla.py --release_every_h H --release_push`
  runs `tools/release_weights.py` detached on the CPU at checkpoint steps with EVALBL + EVALSB. It pushes only
  when the primary score (release.json) beats the published one, checks `vla.py --pretrained --eval` against it
  exactly, and rolls back otherwise. The github.io page reads `metrics.json`, the chart and samples from the hub.

The token is `~/.config/vla/hf_token` (mode 600), read only by `release_weights.py`.

## Conventions

- Local corpora live under `$VLA_DATA` (default `/data`).
- Never write a test checkpoint over a live run's `checkpoint/<name>.pt`.
- The model and weights are MIT; the silicon implementation is proprietary and does not belong in this repo
  (see `PATENTS`).

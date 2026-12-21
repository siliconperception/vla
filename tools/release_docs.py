#!/usr/bin/env python
"""Render the release pages from one source.

GitHub content is weight-independent: it describes the model, and is rendered only at a full release from
release.json (the identity: version, code tag, Hugging Face repo, run). Everything that changes with the weights
(step, scores, samples, learned windows, the training chart and log) lives on Hugging Face: metrics.json and the
model card rendered from it, both rewritten by every weights release (tools/release_weights.py). The github.io page
reads metrics.json from Hugging Face when it opens.

  python tools/release_docs.py github                      # docs/index.html, docs/spec/README.md, README.md
  python tools/release_docs.py card --metrics M --out C    # the Hugging Face card (README.md there) from metrics.json

Both fail if a placeholder is left unfilled; `github` also fails if a GitHub template asks for a weight-dependent
field.
"""
import argparse, html, json, os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GITHUB = {'index.html.in': 'docs/index.html', 'spec.md.in': 'docs/spec/README.md', 'README.md.in': 'README.md'}
IDENTITY = ('VERSION', 'TAG', 'HF_REPO')


def identity(src):
    r = json.load(open(os.path.join(src, 'release.json')))
    return r, {'VERSION': r['version'], 'TAG': r['tag'], 'HF_REPO': r['hf_repo']}


def tok(x):
    """33.6 M / 1,234 M / 300 B, as the page and card print token counts."""
    return f'{x / 1e9:,.0f} B' if x >= 1e10 else f'{x / 1e6:,.{1 if x < 1e9 else 0}f} M'


def g2(x):
    """Two significant figures, thousands separated."""
    x = float(f'{x:.2g}')
    return f'{x:,.0f}' if x >= 100 else f'{x:g}'


def nan_restarts(h):
    """The card's sentence on the NaN restarts: h = the steps that went non-finite (metrics.json training.nan_restarts,
    up to the published step); None in a metrics.json written before it was counted."""
    tail = ('the run resumed from its last checkpoint (at most 50,000 steps back) and went on with documents it had '
            'not read before, past the bad stretch.')
    if h is None:
        return 'Whenever the loss became non-finite, ' + tail
    if not h:
        return 'The loss never became non-finite.'
    at = {}                                      # 1.01 M twice: one entry, counted
    for x in sorted(h):
        k = f'{x / 1e6:.2f} M'
        at[k] = at.get(k, 0) + 1
    at = [k + ('' if c == 1 else ' (twice)' if c == 2 else f' ({c} times)') for k, c in at.items()]
    where = at[0] if len(at) == 1 else ', '.join(at[:-1]) + ' and ' + at[-1]
    n = len(h)
    times = {1: 'once', 2: 'twice', 3: 'three times', 4: 'four times', 5: 'five times', 6: 'six times',
             7: 'seven times', 8: 'eight times', 9: 'nine times', 10: 'ten times'}.get(n, f'{n:,} times')
    return (f'The loss became non-finite {times} (near step{"s" if len(at) > 1 else ""} {where}); '
            + ('each time ' if n > 1 else '') + tail)


def card_fields(m):
    """Card placeholders from metrics.json (all weight-dependent fields)."""
    s = m['scores']
    v = {'STEP': f'{m["step"]:,}', 'TOKENS': tok(m['tokens']), 'UPDATES': f'{m["updates"]:,}', 'DATE': m['date'],
         'FW': f'{s["fineweb"]["nats"]:.3f}', 'FWEDU': f'{s["fwedu"]["nats"]:.3f}', 'BABY': f'{s["babylmdev"]["nats"]:.3f}',
         'RUNAWAY': f'{s[m.get("primary", "fineweb")]["runaway_pct"]:g} %', 'MINP': f'{m["min_p"]:.4f}' if m.get('min_p') else 'n/a',
         'LR_END': f'{m["training"]["lr"]:.3g}', 'TAU_MEAN': f'{m["training"]["tau_mean"]:,.0f}',
         'EMA_GAIN': (f'{m["training"]["ema_gain"][0]:.2f} to {m["training"]["ema_gain"][1]:.2f}'
                      if m['training'].get('ema_gain') else 'n/a'),
         'FW_BPB': f'{s["fineweb"]["nats"] / 0.6931471805599453:.3f}', 'FWEDU_BPB': f'{s["fwedu"]["nats"] / 0.6931471805599453:.3f}',
         'BABY_BPB': f'{s["babylmdev"]["nats"] / 0.6931471805599453:.3f}',
         'WINDOWS_RANGE': f'{g2(m["windows_range"][0])} … {g2(m["windows_range"][1])}'}
    v['NAN_RESTARTS'] = nan_restarts(m['training'].get('nan_restarts'))
    W = m['windows']
    tab = ['| block | ' + ' | '.join(f'h {h + 1}' for h in range(len(W[0]))) + ' |', '|---|' + '---|' * len(W[0])]
    tab += [f'| {b + 1} | ' + ' | '.join(g2(x) for x in w) + ' |' for b, w in enumerate(W)]
    v['WINDOWS_TABLE'] = '\n'.join('  ' + t for t in tab)
    v['WINDOWS_NOTE'] = (f'Across the blocks the bases run from {g2(m["windows_range"][0])} to '
                         f'{g2(m["windows_range"][1])} ticks.')
    for k in ('blimp', 'supplement', 'ewok', 'entity'):              # the BabyLM zero-shot suite
        d = s['babylm_suite'].get(k)
        v[f'BL_{k.upper()}'] = f'{d["acc"]:.1f}' if d else '–'
        v[f'BL_{k.upper()}_N'] = f'{d["n"]:,}' if d else '–'
        v[f'BL_{k.upper()}_CHANCE'] = f'{d["chance"]:.0f}' if d and d.get('chance') is not None else '–'
    v['BENCH_ROWS'] = '\n'.join(f'| {d["label"]} | {d["n"]:,} | **{d["acc"]:.1f} %** | {d["acc_norm"]:.1f} % | '
                                 f'{d["chance"]:.0f} % |' for d in s['bench'].values()) or '| (not measured) | | | | |'
    v['SAMPLES_MD'] = '\n\n'.join(f'> **{x["prompt"]}** {x["text"]}' for x in m['samples'])
    v['SAMPLES_NULL_MD'] = '\n\n'.join(f'> {x["text"]}' for x in m.get('samples_null') or []) or '(none)'
    v['N_NULL'] = str(len(m.get('samples_null') or []))
    v['PRIMARY'] = m.get('primary', 'fineweb')
    return v


def render(path, v):
    s = open(path).read()
    missing = sorted(set(re.findall(r'\{\{(\w+)\}\}', s)) - set(v))
    if missing:
        sys.exit(f'{path}: no value for {", ".join(missing)}')
    return re.sub(r'\{\{(\w+)\}\}', lambda mm: v[mm.group(1)], s)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('what', choices=['github', 'card'])
    ap.add_argument('--src', default=os.path.join(ROOT, 'tools', 'release'), help='release.json and the *.in templates')
    ap.add_argument('--out', default=None, help='github: the root docs/ is written under (default the repo); '
                                                'card: the file to write')
    ap.add_argument('--metrics', default=None, help='card: metrics.json')
    a = ap.parse_args()
    r, ident = identity(a.src)
    if a.what == 'github':
        root = a.out or ROOT
        for src, dst in GITHUB.items():
            s = render(os.path.join(a.src, src), ident)    # identity only: a weight field here is an error
            os.makedirs(os.path.dirname(os.path.join(root, dst)) or '.', exist_ok=True)
            open(os.path.join(root, dst), 'w').write(s)
            print(f'wrote {os.path.join(root, dst)}')
    else:
        m = json.load(open(a.metrics))
        if m['version'] != r['version']:
            sys.exit(f'metrics.json is {m["version"]}, the release is {r["version"]}: a new version is a full release')
        s = render(os.path.join(a.src, 'model_card.md.in'), {**ident, **card_fields(m)})
        open(a.out, 'w').write(s)
        print(f'wrote {a.out}')

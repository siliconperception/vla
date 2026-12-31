# Copyright (c) 2024 Silicon Perception Inc (www.siliconperception.com)
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

# Chart a vla.py log: every STEP column, the eval lines, and the restarts.
#
# Panels (each drawn only when the log has its data):
#   restarts   only with --arg_restarts / --all_restarts: a lane of labels, the step each NaN restart halted at
#              and the arguments each restart changed (ARGS lines). By default the restarts are only the dotted
#              lines and their count in the title.
#   loss       training loss (dots), EVAL clean / median, EVALW cold / warm, only for the corpora the run
#              trains on (--mix of the latest ARGS); best EVAL starred and listed below the legend, last EVAL annotated.
#              A run that trains on a limited vocabulary (--target_softmax / --target_loss, vla.py) draws the
#              EVALTV loss it trains on instead of EVAL clean: ce_okr (softmax over the allowed tokens) or ce_ok
#   distance   EVALB loss by position in the document: near on the left axis, the rest right
#   optimizer  grad (left), lr (right, linear; the momentum is in the header)
#   state      dff_std and dff_mean (left, one shared scale), dff_max (right)
#   generation GENSCORE min_p (left), GENSCORE / EVALG fluency % (right)
#   eval diag  EVALW warm penalty (left), EVAL runaway % and GENSCORE rep1 % (right)
#   data       ep_* passes (left), ex_* examples and steps/s from the wall clock (right)
#   other      'tau': any STEP column not named above or below (tau, win*, loss_<corpus>, ...), so nothing is dropped.
#              With MEM lines (p50) the STEP tau is replaced by the heads' median effective window over their base
#              window, p50 / w (left, log), at each MEM step: three lines, the geometric mean over the low, mid and
#              high thirds of every block's ladder, and lines at 1 (the base window) and 0.5 (the default gate's
#              floor w/2, only for a run on that gate)
#   gates      beta (the write gate) and fgate (--cd_gate_sig's forget-gate dial), both means of sigmoids, (0, 1),
#              with a line at 0.5
#   dw         DW lines: per weight group, u the mean update per optimizer step relative to the weights
#              (left, log) and r net move / path length (right; dotted, with the 1/sqrt(K) jitter floor)
#   babylm     eval accuracy %: EVALBL macro per BabyLM suite (blimp, supplement, ewok, entity; circles, ema solid,
#              live dashed) and EVALSB acc per standard benchmark (hellaswag, arc, piqa, winogrande, mmlu; squares),
#              with a dotted line at each task's chance (20, 25, 50)
#   fluency    GENSCORE fluency % (dots, rolling 15 solid; 100 = held-out text, dotted) and EVALG fluency % per corpus
#   sharp      SHARP lam: the raw top Hessian eigenvalue of one training window's loss (the sharpness), and 2/lr
#   reach      EVALX: the excess loss (nats, log axis) on spliced rows when the history older than c tokens is lost,
#              one line per c range (c0 .. c256-511, short = warm, long = cool), tail64 dashed: how far back the
#              model's memory reaches, and whether that reach grows with training
# --view default draws restarts, loss, optimizer, other, babylm, fluency, sharp and reach; --view all draws every panel.
# A dotted vertical line on every panel marks each restart (STARTUP) after a NaN: vla.py's '*** HALT: non-finite'
# in log/exp.<run>.out (and the .out of each run a --load came from), then longrun.sh's resume from the last
# checkpoint; data dependent, so the run recovers. --arg_restarts: also the restarts that changed a training
# argument; --all_restarts: every restart.
# Under the step axis: the training time (wall clock between STEP lines, stops and restarts left out), and under
# that the training tokens (bytes with --tokenizer byte), from the STEP lines' tok_t.

import argparse
import datetime
import os
import re

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import matplotlib.transforms as mtransforms

parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
parser.add_argument('--log', help='log file name', default='log')
parser.add_argument('--since', default=None, type=float,
                    help='first step to plot (default: drop the startup transient, see --outliers)')
parser.add_argument('--until', default=None, type=float, help='last step to plot')
parser.add_argument('--yfrom', default=1e6, type=float,
                    help='every y axis covers only the data from this step on (1M: the end of the lr ramp, so the '
                         'loss zooms in on the flatter part); each panel keeps its own headroom and outlier cap. '
                         '0: the whole run, every linear axis from 0')
parser.add_argument('--head', help='remove first head STEP lines from log', default=0, type=int)
parser.add_argument('--outliers', default=False, action='store_true',
                    help='plot every sample and show all of it: a global override. By default the leading samples '
                         'are dropped until the body of the run reaches at least half the height of the loss and '
                         'grad panels, so the startup transient does not set their scale, the SHARP panel is capped '
                         'at --lam_max, spiky panels are capped, and --yfrom zooms every axis; with --outliers every '
                         'y axis on every panel widens to its full data range (never narrower than its default)')
parser.add_argument('--lam_max', default=1000.0, type=float,
                    help='the SHARP panel\'s y-axis top (lam, log scale): the probe spikes (100s) stay in view, a '
                         'failed probe (1e13) or the warmup start does not set the scale; --outliers shows all')
parser.add_argument('--sigma', default=0.0, type=float,
                    help='cap the grad and dff_std panels at the median + N standard deviations '
                         'of the last 1000 samples instead of scaling to the samples drawn')
parser.add_argument('--smooth', default=20, type=int,
                    help='rolling-mean window over STEP samples (sets the loss panel range; smooths the grad and other STEP lines)')
parser.add_argument('--no-restarts', dest='restarts', default=True, action='store_false',
                    help='do not mark the restarts')
parser.add_argument('--out_logs', default='',
                    help="comma-separated .out files to search for NaN halts, besides <log>.out (a copied log, such "
                         "as a release's train.log, has none next to it)")
parser.add_argument('--all_restarts', default=False, action='store_true',
                    help='mark every restart; by default only the resumes after a NaN (HALT in the .out)')
parser.add_argument('--arg_restarts', default=False, action='store_true',
                    help='also mark the restarts that changed a training argument (not a plain resume, nor one '
                         'that changed only evals, generation, logging or releases)')
parser.add_argument('--constants', default=False, action='store_true',
                    help='draw STEP columns that are constant over the plotted range (default: not drawn, value in the header)')
parser.add_argument('--view', default='default', choices=['default', 'all'],
                    help='default: restarts, loss, grad/lr, tau (MEM p50/w and the other STEP columns), EVALBL, fluency, SHARP and EVALX; all: every panel')
parser.add_argument('--save', default=None, help='write the chart to this file instead of showing it')
parser.add_argument('--dpi', default=110, type=int, help='--save resolution')
args = parser.parse_args()
if args.save:
    matplotlib.use('Agg')

_NUM = r'(-?(?:[\d.]+(?:[eE][-+]?\d+)?|nan|inf))'
_SUFFIX = {'K': 1e3, 'M': 1e6, 'G': 1e9, 'T': 1e12}


def _num(s):
    """A STEP value: plain float, nan, or vla.py's abbreviated count (879.3K)."""
    s = s.rstrip('%')
    try:
        return float(s)
    except ValueError:
        if s and s[-1] in _SUFFIX:
            try:
                return float(s[:-1]) * _SUFFIX[s[-1]]
            except ValueError:
                return None
    return None


def _ns_args(line):
    """ARGS Namespace(a=1, b='x,y', ...) -> {a: '1', b: "'x,y'"}"""
    return dict(re.findall(r"(\w+)=('[^']*'|\"[^\"]*\"|\[[^\]]*\]|\([^)]*\)|[^,()]+)",
                           line[len('ARGS '):]))


# ── parse ─────────────────────────────────────────────────────────────────────

ev_pat = re.compile(r'^EVAL\s+step\s+(\d+)\s+corpus\s+(\S+)\s+clean\s+' + _NUM
                    + r'.*?median\s+' + _NUM + r'.*?runaway\s+' + _NUM + '%')
evw_pat = re.compile(r'^EVALW\s+step\s+(\d+)\s+corpus\s+(\S+).*?cold\s+' + _NUM + r'\s+warm\s+'
                     + _NUM + r'\s+d\s+([-+]?[\d.]+)')
evb_pat = re.compile(r'^EVALB\s+step\s+(\d+)\s+corpus\s+(\S+)\s+(.*)')
band_pat = re.compile(r'r(\d+)(?:-(\d+)|\+)\s+' + _NUM)
gs_pat = re.compile(r'^GENSCORE\s+step\s+(\d+).*?nats\s+' + _NUM + r'\s+fluency\s+' + _NUM
                    + r'%\s+rep1\s+' + _NUM + r'(?:\s+min_p\s+' + _NUM + ')?')
eg_pat = re.compile(r'^EVALG\s+step\s+(\d+)\s+corpus\s+(\S+).*?\snats\s+' + _NUM + r'.*?fluency\s+'
                    + _NUM + '%')
st_pat = re.compile(r'^STARTUP\s+step\s+(\d+)')
rx_pat = re.compile(r'^EVALX\s+step\s+(\d+)\s+corpus\s+(\S+).*?\|\s*mean\s+([-+]?[\d.]+)\s+tail64\s+([-+]?[\d.]+)\s*\|(.*?)(?:\||$)')
rxc_pat = re.compile(r'\bc(\d+)(?:-(\d+))?\s+([-+]?[\d.]+)')
mem_pat = re.compile(r'^MEM\s+step\s+(\d+)\s+block\s+(\d+)(?:\s+h\s*(\d+)-\s*\d+)?\s+w\s+(.*?)\s+hm\s+.*?'
                     r'\s+p50\s+(.*?)\s+p90\s+')
memfit_pat = re.compile(r'^MEMFIT\s+step\s+(\d+).*?per block: (b c rms(?: floor)?)\s*(\|.*)')
halt_pat = re.compile(r'^\*\*\* HALT: non-finite \w+ at step (\d+)')


def _nan_resumes(fn, argsets, extra=()):
    """{resume step: [halted steps]}: a STARTUP that follows a '*** HALT: non-finite' in the .out of this log, of
    every run a --load came from (log/exp.<name>.out next to this log) and in extra (--out_logs). Two NaNs can
    resume from the same checkpoint: the list holds both."""
    d = os.path.dirname(fn) or '.'
    outs = list(dict.fromkeys(os.path.abspath(o) for o in [fn + '.out', *extra] if o))
    for a in argsets:
        ld = (a or {}).get('load', '').strip(chr(39) + '"')
        if ld.endswith('.pt'):
            o = os.path.abspath(os.path.join(d, 'exp.' + os.path.basename(ld)[:-3] + '.out'))
            if o not in outs:
                outs.append(o)
    res = {}
    for o in outs:
        try:
            f = open(o, errors='replace')
        except OSError:
            continue
        halt = None
        with f:
            for l in f:
                m = halt_pat.match(l)
                if m:
                    halt = int(m.group(1))
                    continue
                m = st_pat.match(l)
                if m and halt is not None:
                    res.setdefault(int(m.group(1)), []).append(halt)
                    halt = None
    return res
dw_pat = re.compile(r'^DW\s+step\s+(\d+)\s+K\s+(\d+)\s+(.*)')
sh_pat = re.compile(r'^SHARP\s+step\s+(\d+).*?\blam\s+' + _NUM + r'.*?2/lr\s+' + _NUM + r'.*?eta\*lam\s+' + _NUM
                    + r'\s+limit\s+' + _NUM + r'(?:.*?\|\s*lr\s+' + _NUM + r'\s+->\s+' + _NUM + r'(?:.*?\(target\s+' + _NUM + r')?)?')
tv_pat = re.compile(r'^EVALTV\s+step\s+(\d+)\s+corpus\s+(\S+)\s+ok\s+' + _NUM + r'%\s+ce_ok\s+' + _NUM
                    + r'\s+ce_okr\s+' + _NUM + r'\s+ce_rare\s+' + _NUM + r'\s+ce_all\s+' + _NUM)
bl_pat = re.compile(r'^EVALBL\s+step\s+(\d+)\s+(\S+)\s+(\S+)\s+n\s+\d+\s+macro\s+' + _NUM + r'%(?:\s+chance\s+'
                    + _NUM + '%)?')
sb_pat = re.compile(r'^EVALSB\s+step\s+(\d+)\s+(\S+)\s+(\S+)\s+n\s*\d+\s+acc\s+' + _NUM + r'%.*?chance\s+' + _NUM + '%')
BL_CHANCE = dict(entity=20.0)                   # older EVALBL lines have no chance field (pair suites: 50)
dwg_pat = re.compile(r'\|\s*(\w+)\s+u\s+' + _NUM + r'\s+r\s+' + _NUM + r'\s+e\s+' + _NUM)

# arguments that change at a restart without changing the training
_ARG_NOISE = {'seed', 'load', 'save', 'log', 'min_p', 'decay_start', 'mom_start', 'run_steps',
              'push_dir', 'card', 'eval_json', 'doc_log_file', 'free_save', 'video_save',
              'prompt_tune_save', 'hub_repo', 'pretrained', 'revision', 'hub_tag', 'push',
              'private',
              # evals, generation and logging: they change what the log reports, not the weights
              'eval', 'monitor', 'dead', 'dw', 'checkpoint', 'doc_log', 'gen_vis', 'sample_vis', 'fluency_target',
              'target_vocab'}                   # target_vocab alone adds EVALTV; --target_loss / _softmax train
_ARG_NOISE_PREFIX = ('eval_', 'gen_', 'txt_', 'release_')   # txt_: TXT-SAMPLE length; release_: --release_every_h


def _noise(k):
    return k in _ARG_NOISE or k.startswith(_ARG_NOISE_PREFIX)


def _vla_defaults():
    """{dest: repr(default)} for vla.py's arguments, read from its add_argument calls (not imported).
    A flag added to vla.py after a run's earlier launch is absent from that launch's ARGS; at its default
    it reproduces the old behaviour, so it is not a change. Defaults that are not literals are left out."""
    import ast
    fn = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'vla.py')
    try:
        tree = ast.parse(open(fn).read())
    except (OSError, SyntaxError):
        return {}
    out = {}
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and getattr(node.func, 'attr', '') == 'add_argument'):
            continue
        names = [a.value for a in node.args if isinstance(a, ast.Constant) and isinstance(a.value, str)]
        kw = {k.arg: k.value for k in node.keywords}
        dest = kw['dest'].value if isinstance(kw.get('dest'), ast.Constant) else next(
            (s[2:].replace('-', '_') for s in names if s.startswith('--')), None)
        if dest is None:
            continue
        act = kw['action'].value if isinstance(kw.get('action'), ast.Constant) else None
        if 'default' in kw:
            try:
                out[dest] = repr(ast.literal_eval(kw['default']))
            except ValueError:
                pass
        elif act in ('store_true', 'store_false'):
            out[dest] = repr(act == 'store_false')
        else:
            out[dest] = 'None'
    return out


def _gate_floor(a):
    """True when the run's forget gate is the default one, whose window cannot go below w/2: not under
    --cd_gate_sig (a plain sigmoid, no floor), --cd_gate_z (floor-free) or --cd_tau (fixed windows, no gate).
    A flag missing from an older ARGS line is at its default (the floored gate)."""
    on = lambda k: a.get(k, 'False') not in ('False', 'None', "''", '')
    return not (on('cd_gate_sig') or on('cd_gate_z') or on('cd_tau'))


def _tmode(a):
    """The EVALTV column a limited-vocabulary run trains on: ce_okr (--target_softmax), ce_ok (--target_loss), or
    None (the run trains on every token). The ARGS line is printed before --target_softmax sets target_loss."""
    on = lambda k: a.get(k, 'False') == 'True'
    return 'ce_okr' if on('target_softmax') else 'ce_ok' if on('target_loss') else None


def parselog(fn):
    rows, steps, walls = [], [], []
    ev, evw, evb, gs, eg = {}, {}, {}, [], {}
    tv = {}                                     # corpus -> [(step, ok %, ce_ok, ce_okr, ce_rare, ce_all)]
    dw = {}                                     # step -> (K, {group: (u, r, e)}); a resume repeats lines
    sh = {}                                     # step -> (lam, 2/lr, eta*lam, limit, lr from, lr to, target)
    bl = {}                                     # (weights, suite) -> {step: macro %}; a resume repeats lines
    rx = {}                                     # corpus -> {step: (mean, tail64, [(c range, excess)])} (EVALX)
    chance, bench = {}, set()                   # suite -> chance %; the EVALSB benchmarks among the suites
    mem = {}                                    # step -> {(block, head): (w, p50)} (MEM lines with p50)
    memfit = {}                                 # step -> [(b, c, rms, floor or nan)] per block (MEMFIT)
    starts, argsets = [], []
    with open(fn, errors='replace') as f:
        for l in f:
            if l.startswith('STEP '):
                t = l.split()
                try:
                    s = float(t[1])
                except (IndexError, ValueError):
                    continue
                row, i = {}, 2
                if len(t) > 4 and t[2] == 'wall':
                    walls.append(t[3] + ' ' + t[4])
                    i = 5
                else:
                    walls.append('')
                while i < len(t) - 1:                   # name value pairs, whatever they are
                    k, v = t[i], t[i + 1]
                    if _num(k) is None:
                        if '/' in v:                    # win 16.0/1.0 -> win1, win2
                            parts = [_num(p) for p in v.split('/')]
                            if all(p is not None for p in parts):
                                for j, p in enumerate(parts):
                                    row[f'{k}{j + 1}'] = p
                                i += 2
                                continue
                        x = _num(v)
                        if x is not None:
                            row[k] = x
                            i += 2
                            continue
                    i += 1
                steps.append(s)
                rows.append(row)
                continue
            m = ev_pat.match(l)
            if m:
                ev.setdefault(m.group(2), []).append(
                    (float(m.group(1)), float(m.group(3)), float(m.group(4)), float(m.group(5))))
                continue
            m = tv_pat.match(l)
            if m:
                tv.setdefault(m.group(2), []).append(tuple(float(v) for v in m.groups()[:1] + m.groups()[2:]))
                continue
            m = evw_pat.match(l)
            if m:
                evw.setdefault(m.group(2), []).append(
                    (float(m.group(1)), float(m.group(3)), float(m.group(4)), float(m.group(5))))
                continue
            m = evb_pat.match(l)
            if m:
                bands = [(f'{a}-{b}' if b else f'{a}+', float(v))
                         for a, b, v in band_pat.findall(m.group(3))]
                if bands:
                    evb.setdefault(m.group(2), []).append((float(m.group(1)), bands))
                continue
            m = gs_pat.match(l)
            if m:
                gs.append((float(m.group(1)), float(m.group(2)), float(m.group(3)), float(m.group(4)),
                           float(m.group(5)) if m.group(5) else np.nan))
                continue
            if l.startswith('MEM'):
                m = mem_pat.match(l)
                if m:
                    ws = [_num(v) for v in m.group(4).split()]
                    ps = [_num(v) for v in m.group(5).split()]
                    h0, blk = int(m.group(3) or 0), int(m.group(2))
                    e = mem.setdefault(float(m.group(1)), {})
                    for j, (w_, p_) in enumerate(zip(ws, ps)):
                        if w_ is not None and p_ is not None:
                            e[(blk, h0 + j)] = (w_, p_)
                    continue
                m = memfit_pat.match(l)
                if m:
                    fl = 'floor' in m.group(2)
                    out = []
                    for g in m.group(3).split('|')[1:]:
                        v = [_num(x) for x in g.split()]
                        v = [np.nan if x is None else x for x in v]
                        out.append(tuple(v[:3]) + ((v[3] if fl and len(v) > 3 else np.nan),))
                    memfit[float(m.group(1))] = out
                    continue
            m = dw_pat.match(l)
            if m:
                g = {n: (float(u), float(r), float(e)) for n, u, r, e in dwg_pat.findall(' ' + m.group(3))}
                if g:
                    dw[float(m.group(1))] = (int(m.group(2)), g)
                continue
            m = rx_pat.match(l)
            if m:
                cs = [(f'c{a}-{b}' if b else f'c{a}', float(v)) for a, b, v in rxc_pat.findall(m.group(5))]
                if cs:
                    rx.setdefault(m.group(2), {})[float(m.group(1))] = (float(m.group(3)), float(m.group(4)), cs)
                continue
            m = bl_pat.match(l)
            if m:
                bl.setdefault((m.group(2), m.group(3)), {})[float(m.group(1))] = float(m.group(4))
                chance[m.group(3)] = float(m.group(5)) if m.group(5) else BL_CHANCE.get(m.group(3), 50.0)
                continue
            m = sb_pat.match(l)
            if m:                                   # a benchmark rides in bl, its key marked by chance/bench
                bl.setdefault((m.group(2), m.group(3)), {})[float(m.group(1))] = float(m.group(4))
                chance[m.group(3)] = float(m.group(5))
                bench.add(m.group(3))
                continue
            m = sh_pat.match(l)
            if m:
                a = argsets[-1] if argsets else {}
                tg = float(a['sharp_target']) if a.get('schedule', '').strip("'") == 'sharp' and \
                    'sharp_target' in a else np.nan
                if m.group(8):                  # the line's own target (vla.py from 2026-11-17)
                    tg = float(m.group(8))
                elif 'not steering' in l:       # --sharp_warmup: no target yet
                    tg = np.nan
                sh[float(m.group(1))] = tuple(float(v) if v else np.nan for v in m.groups()[1:7]) + (tg,)
                continue
            m = eg_pat.match(l)
            if m:
                eg.setdefault(m.group(2), []).append((float(m.group(1)), float(m.group(3)),
                                                      float(m.group(4))))
                continue
            if l.startswith('ARGS '):
                argsets.append(_ns_args(l))
                continue
            m = st_pat.match(l)
            if m:
                # the ARGS this run started with: the latest before its STARTUP (a launch that died
                # before its first step leaves an ARGS with no STARTUP)
                starts.append((float(m.group(1)), argsets[-1] if argsets else None))
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    cols = {k: np.array([r.get(k, np.nan) for r in rows], dtype=float)[args.head:] for k in keys}
    restarts = []                               # (step, ['arg old→new', ...])
    defaults = _vla_defaults()                  # a flag new since the earlier launch, at its default: no change
    nan = _nan_resumes(fn, argsets, args.out_logs.split(','))  # resume step -> the steps that went non-finite
    for j, (s, b) in enumerate(starts):
        changed = []
        a = starts[j - 1][1] if j else None
        if a is not None and b is not None:
            changed = [f'{k} {b[k].strip(chr(39))}' for k in b
                       if not _noise(k) and a.get(k, defaults.get(k)) != b[k]]
        h = nan.pop(int(s), None)               # pop: a step resumed twice is labelled once, with both NaNs
        if h is not None:
            changed = [f'NaN at {", ".join(f"{x:,}" for x in h)}'] + changed
        # default: only the resumes after a NaN (data dependent: the run recovers); a plain resume, or one that
        # changed only evals or logging, does not change the training: drawn only with --all_restarts
        if h is not None or args.all_restarts or (args.arg_restarts and changed):
            restarts.append((s, changed))
    return dict(step=np.array(steps, dtype=float)[args.head:], wall=np.array(walls)[args.head:],
                cols=cols, ev=ev, evw=evw, evb=evb, gs=np.array(gs, dtype=float).reshape(-1, 5),
                eg=eg, restarts=restarts, dw=dict(sorted(dw.items())),
                sh=np.array([(k,) + v for k, v in sorted(sh.items())], dtype=float).reshape(-1, 8),
                bl={k: np.array(sorted(v.items()), dtype=float).reshape(-1, 2) for k, v in bl.items()},
                chance=chance, bench=bench, tv=tv, rx={k: dict(sorted(v.items())) for k, v in rx.items()}, mem=dict(sorted(mem.items())), memfit=memfit, tmode=_tmode(argsets[-1] if argsets else {}),
                gfloor=_gate_floor(argsets[-1] if argsets else {}),
                tokenizer=(argsets[-1].get('tokenizer', '') if argsets else '').strip("'"), mix=(argsets[-1].get('mix', '') if argsets else '').strip("'"))


print('loading', args.log)
d = parselog(args.log)
step, cols = d['step'], d['cols']
if not step.size:
    raise SystemExit('no STEP lines')
print(f'{step.size} STEP rows, columns: {" ".join(cols)}')

# ── x range ───────────────────────────────────────────────────────────────────

TAIL   = 1000   # trailing samples --sigma scales to
HALF   = 0.5    # share of the y range the body of the run has to reach
MAXCUT = 0.5    # never drop more than this share of the samples to get there
CAP    = 0.125  # where the body lands on a panel that has to be capped instead (see ylim_top)


def trim_start(series):
    """First sample index to plot: drop leading samples until the median of what remains
    reaches at least half the axis height, so the startup transient does not set the scale.
    Each series asks for the smallest cut that works for it and the largest wins; a series
    whose outliers recur through the run (grad spikes) asks for nothing and is capped instead."""
    n = min(s.size for s in series)
    if n < 10:
        return 0
    stride, limit = max(1, n // 200), int(n * MAXCUT)

    def _fills(a):
        a = a[np.isfinite(a)]
        top = float(a.max()) * 1.05 if a.size else 0.0
        return 0.0 if top <= 0 else float(np.median(a)) / (HALF * top)

    def _first_k(a):
        for k in range(0, limit + 1, stride):
            if _fills(a[k:]) >= 1.0:
                return k
        return 0
    return max(_first_k(s) for s in series)


def ylim_top(a, name=''):
    """Top y-limit: the largest sample +5%, capped (so the median sits CAP up the panel) when
    recurring spikes would flatten the body; --sigma zooms on the last TAIL samples instead."""
    a = a[np.isfinite(a)]
    if a.size == 0:
        return None
    if args.outliers:
        return float(a.max()) * 1.05 or 1.0
    if args.sigma:
        w = a[-TAIL:]
        top = float(np.median(w)) + args.sigma * float(w.std())
    else:
        top, body = float(a.max()) * 1.05, float(np.median(a))
        if top > 0 and body < CAP * top:
            top = body / CAP
    if not np.isfinite(top) or top <= 0:
        return float(a.max()) * 1.05 or 1.0
    hidden = int((a > top).sum())
    if hidden:
        print(f'{name}: {hidden}/{a.size} samples above the axis top {top:.4g} (max {a.max():.4g})')
    return top


if args.since is not None:
    x0 = args.since
elif args.outliers:
    x0 = step[0]
else:
    _cut = trim_start([cols[k] for k in ('loss', 'grad') if k in cols])
    x0 = step[_cut]
    if _cut:
        print(f'trimmed the first {_cut}/{step.size} samples (through step {x0:.0f}); '
              f'--outliers or --since keeps them')
# default end: the last step any series reaches (a log cut at an eval ends with EVAL lines past the last STEP line)
_last = [step[-1]] + [float(np.max(np.array(v, dtype=float).reshape(len(v), -1)[:, 0]))
                      for v in list(d['ev'].values()) + list(d['bl'].values()) + [d['gs'], d['sh']] if len(v)]
_last += [max(v) for v in d['rx'].values() if v]
x1 = args.until if args.until is not None else max(_last)
keep = (step >= x0) & (step <= x1)
step = step[keep]
cols = {k: v[keep] for k, v in cols.items()}
cols = {k: v for k, v in cols.items() if np.isfinite(v).any()}
lr_col = cols.get('lr')                         # the SHARP panel's 2/lr, drawn even when lr is constant
# a column constant over the whole range (momentum 0.9 throughout, say) is not drawn; its value goes in the header
const = {k: v[np.isfinite(v)][-1] for k, v in cols.items()
         if not args.constants and k != 'loss' and np.ptp(v[np.isfinite(v)]) == 0}
cols = {k: v for k, v in cols.items() if k not in const}
if const:
    print('constant, not drawn: ' + ', '.join(f'{k} {v:g}' for k, v in const.items()) + ' (--constants draws them)')
walls = d['wall'][keep]


def _in(s):
    return (s >= x0) & (s <= x1)


def _arr(rows):
    a = np.array(rows, dtype=float).reshape(len(rows), -1) if rows else np.zeros((0, 4))
    return a[_in(a[:, 0])] if a.size else a


ev = {k: _arr(v) for k, v in d['ev'].items()}
# the loss curves: EVAL clean (and median), or for a limited-vocabulary run the EVALTV loss it trains on
TVCOL = d['tmode'] if d['tmode'] and any(d['tv'].values()) else None
if TVCOL:
    _c = 2 if TVCOL == 'ce_ok' else 3
    evl = {k: _arr([(r[0], r[_c], np.nan) for r in v]) for k, v in d['tv'].items()}
else:
    evl = ev
EVL = f'EVALTV {TVCOL}' if TVCOL else 'EVAL'
evw = {k: _arr(v) for k, v in d['evw'].items()}
eg = {k: _arr(v) for k, v in d['eg'].items()}
evb = {k: [(s, b) for s, b in v if x0 <= s <= x1] for k, v in d['evb'].items()}
gs = d['gs'][_in(d['gs'][:, 0])] if d['gs'].size else d['gs']
restarts = [(s, c) for s, c in d['restarts'] if x0 < s <= x1] if args.restarts else []
dw = {s: v for s, v in d['dw'].items() if x0 <= s <= x1}
sh = d['sh'][_in(d['sh'][:, 0])] if d['sh'].size else d['sh']
bl = {k: v[_in(v[:, 0])] for k, v in d['bl'].items()}
bl = {k: v for k, v in bl.items() if v.size}
xr = {k: {s: r for s, r in v.items() if x0 <= s <= x1} for k, v in d['rx'].items()}   # EVALX (rx is roll's)
xr = {k: v for k, v in xr.items() if v}
mem = {s: v for s, v in d['mem'].items() if x0 <= s <= x1 and v}


def roll(x, y, w):
    """Centred rolling mean over finite samples, 'valid' so there is no ramp at the ends."""
    ok = np.isfinite(y)
    x, y = x[ok], y[ok]
    w = int(max(1, min(w, y.size)))
    if y.size < 3 or w < 2:
        return x, y
    r = np.convolve(y, np.ones(w) / w, mode='valid')
    h = (w - 1) // 2
    return x[h:h + r.size], r


def _fmt_step(s):
    return f'{s / 1e6:.3f}M' if s >= 1e6 else (f'{s / 1e3:.0f}K' if s >= 1e3 else f'{s:.0f}')


# ── layout ────────────────────────────────────────────────────────────────────

KNOWN = {'loss', 'grad', 'g1', 'lr', 'mom', 'dff_mean', 'dff_std', 'dff_max'}
_data_cols = [k for k in cols if re.match(r'(ex|ep|tok)_', k)]
_other = [k for k in cols if k not in KNOWN and k not in _data_cols]
_gates = [k for k in ('beta', 'fgate') if k in _other]  # the sigmoid dials, both in (0, 1): the gates panel
_train = {c.split(':')[0] for c in d['mix'].split(',') if c}    # the corpora the run trains on now
_trained = lambda k: not _train or k.split('~', 1)[0] in _train   # an EVAL key is corpus[~ema]
_ev_main = (sorted((not _trained(k), k) for k, a in ev.items() if a.size)[0][1]   # a trained corpus first
            if any(a.size for a in ev.values()) else None)
_have = dict(
    restarts=bool(restarts) and (args.arg_restarts or args.all_restarts),   # labels only when they name arguments
    loss='loss' in cols or _ev_main is not None,
    distance=any(evb.values()),
    optimizer=any(k in cols for k in ('grad', 'lr', 'mom')),
    state=any(k in cols for k in ('dff_mean', 'dff_std', 'dff_max')),
    generation=bool(gs.size) or any(a.size for a in eg.values()),
    diag=any(a.size for a in evw.values()) or _ev_main is not None,
    data=bool(_data_cols) or walls.size > 1,
    other=any(k not in _gates for k in _other) or bool(mem),
    gates=bool(_gates),
    dw=bool(dw),
    babylm=bool(bl),
    fluency=bool(gs.size) or any(a.size for a in eg.values()),
    sharp=bool(sh.size),
    reach=bool(xr),
)
_VIEW = dict(default=('restarts', 'loss', 'optimizer', 'other', 'gates', 'babylm', 'fluency', 'sharp', 'reach'))
panels = [p for p, h in _have.items() if h and (args.view == 'all' or p in _VIEW[args.view])]
if not panels:
    raise SystemExit('nothing to draw')
HEIGHT = dict(restarts=2.1, loss=3.6, distance=2.2, optimizer=2.2, state=2.0, generation=2.2, diag=2.0, data=1.8,
              other=2.4, gates=1.8, dw=2.6, babylm=3.0, fluency=2.2, sharp=2.4, reach=2.8)

plt.style.use('dark_background')
fig = plt.figure(figsize=(15, 1.8 + sum(HEIGHT[p] for p in panels)))     # (0.6 in of it: the training-time axis)
gsp = fig.add_gridspec(len(panels), 1, height_ratios=[HEIGHT[p] for p in panels], hspace=0.08)
axes = {}
for i, p in enumerate(panels):
    axes[p] = fig.add_subplot(gsp[i], sharex=axes[panels[0]] if i else None)


def twin(ax, color, offset=0.0):
    """A right-hand y axis; offset > 0 moves its spine out so a second one fits."""
    t = ax.twinx()
    if offset:
        t.spines['right'].set_position(('axes', 1.0 + offset))
    t.tick_params(axis='y', colors=color, labelsize=8)
    t.yaxis.label.set_color(color)
    return t


def _logticks(a):
    """Plain-number ticks at 1, 2, 5 x 10^k on a log axis (no 10^k labels, no unlabelled decades)."""
    a.yaxis.set_major_locator(ticker.LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    a.yaxis.set_minor_locator(ticker.LogLocator(base=10, subs=(3.0, 4.0, 6.0, 7.0, 8.0, 9.0)))
    a.yaxis.set_major_formatter(ticker.FuncFormatter(lambda y, _: f'{y:g}'))
    a.yaxis.set_minor_formatter(ticker.NullFormatter())


def style(ax, ylabel, color='w'):
    ax.set_ylabel(ylabel, color=color, fontsize=9)
    ax.tick_params(axis='y', colors=color, labelsize=8)
    ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())
    ax.grid(axis='y', which='major', color=color, linewidth=1, alpha=0.15)
    ax.grid(axis='x', which='major', color='w', linewidth=0.5, alpha=0.08)


def legend(ax, handles=None, loc='upper right'):
    hs = handles if handles is not None else ax.get_legend_handles_labels()[0]
    if hs:
        ax.legend(handles=hs, loc=loc, fontsize=7, framealpha=0.3, ncol=min(4, len(hs)))


CONTROL = '#ff1744'                             # red: the variables set by hand (lr, --sharp_target)
EV_COLORS = ['#4fc3f7', '#81c784', '#f06292', '#ba68c8', '#ffd54f']

# loss ---------------------------------------------------------------------------------------
if 'loss' in axes:
    ax = axes['loss']
    vals = []
    # scaled to the training-loss rolling mean and the evals, not the raw samples: the scatter
    # of single STEP means is ~0.1 nats, wider than the eval changes this panel is read for
    if 'loss' in cols:
        y = cols['loss']
        ax.plot(step, y, '.', color='w', markersize=1, alpha=0.3, label='train loss')
        rx, ry = roll(step, y, args.smooth)    # not drawn (the evals are the curves to read); it sets the y range
        vals += list(ry)
    for i, (k, a) in enumerate(sorted(evw.items())):
        if a.size and _trained(k):
            ax.plot(a[:, 0], a[:, 1], '--', color=EV_COLORS[i % 5], linewidth=0.8, alpha=0.7,
                    label=f'EVALW {k} cold')
            ax.plot(a[:, 0], a[:, 2], ':', color=EV_COLORS[i % 5], linewidth=0.8, alpha=0.7,
                    label=f'EVALW {k} warm')
            vals += list(a[:, 1]) + list(a[:, 2])
    bests = []                                      # best-EVAL labels, listed below the legend
    for i, (k, a) in enumerate(sorted(evl.items())):
        if not a.size or not _trained(k):
            continue
        c = EV_COLORS[i % 5]
        ax.plot(a[:, 0], a[:, 1], 'o-', color=c, markersize=3, linewidth=1.0, label=f'{EVL} {k}')
        vals += list(a[:, 1])
        if np.isfinite(a[:, 2]).any():
            ax.plot(a[:, 0], a[:, 2], '-', color=c, linewidth=0.6, alpha=0.4, label=f'EVAL {k} median')
            vals += list(a[:, 2])
        b = int(np.argmin(a[:, 1]))
        ax.plot(a[b, 0], a[b, 1], '*', color='#ffeb3b', markersize=11, zorder=5)
        tag = k.split('~', 1)[1] if '~' in k else 'live'
        bests.append(f'best {tag} {a[b, 1]:.4f} @ {_fmt_step(a[b, 0])}')
        if b != a.shape[0] - 1:
            ax.annotate(f'{a[-1, 1]:.4f}', (a[-1, 0], a[-1, 1]), textcoords='offset points',
                        xytext=(4, 6), fontsize=8, color=c)
    if vals:
        lo, hi = float(np.nanmin(vals)), float(np.nanmax(vals))
        pad = 0.08 * (hi - lo or 1.0)
        ax.set_ylim(lo - pad, hi + pad)
    style(ax, 'loss (nats/token)')
    legend(ax)
    if bests:                                       # directly below the legend (upper right), right-aligned with it
        lg = ax.get_legend()
        bb = (lg.get_window_extent(fig.canvas.get_renderer()).transformed(ax.transAxes.inverted())
              if lg else None)
        x, y = (bb.x1, bb.y0) if bb is not None else (0.995, 0.99)
        ax.text(x, y - 0.01, '\n'.join(bests), transform=ax.transAxes, ha='right', va='top', fontsize=8,
                color='#ffeb3b', linespacing=1.4)

# distance (EVALB) ---------------------------------------------------------------------------
if 'distance' in axes:
    ax = axes['distance']
    k = sorted(k for k, v in evb.items() if v)[0]
    rows = evb[k]
    names = [n for n, _ in rows[-1][1]]
    s = np.array([r[0] for r in rows])
    band = {n: np.array([dict(r[1]).get(n, np.nan) for r in rows]) for n in names}
    hs = ax.plot(s, band[names[0]], 'o-', color='#4fc3f7', markersize=2.5, linewidth=1.0,
                 label=f'tokens {names[0]} (left)')
    style(ax, f'tokens {names[0]}', '#4fc3f7')
    if len(names) > 1:
        t = twin(ax, '#f48fb1')
        for n, c in zip(names[1:], ['#f48fb1', '#ce93d8', '#ffcc80']):
            hs += t.plot(s, band[n], 'o-', color=c, markersize=2.5, linewidth=1.0,
                         label=f'tokens {n} (right)')
        t.set_ylabel('tokens ' + ' / '.join(names[1:]), fontsize=9)
    legend(ax, hs)
    ax.set_title(f'EVALB {k}: loss by position in the document', fontsize=8, loc='left', pad=2)

# optimizer ----------------------------------------------------------------------------------
if 'optimizer' in axes:
    ax = axes['optimizer']
    hs = []
    if 'g1' in cols:                    # logs before 2026-12-27: g1 the last update's norm, grad the mean of
                                        # --monitor updates (from then on grad is the last update's, no g1)
        hs += ax.plot(step, cols['g1'], '.', color='#ffb74d', markersize=1.5, alpha=0.4, label='g1 (last update)')
    if 'grad' in cols:
        ax.plot(step, cols['grad'], '.', color='y', markersize=1, alpha=0.3)    # a point cloud, as tau and beta
        rx, ry = roll(step, cols['grad'], args.smooth)
        hs += ax.plot(rx, ry, '-', color='y', linewidth=1.0, alpha=0.8, label='grad')
    ga = [cols[k] for k in ('grad', 'g1') if k in cols]   # the range covers both (old logs have no g1)
    if ga:
        ga = np.concatenate(ga)
        top = ylim_top(ga, 'grad')
        if top:                         # from 0, with room on top (30 %) for the upper-right legend
            ax.set_ylim(0, top * 1.3)
    style(ax, 'grad norm', 'y')
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda y, _: f'{y:g}' if y >= 0 else ''))  # no ticks <0
    if 'lr' in cols:
        t = twin(ax, CONTROL)
        hs += t.plot(step, cols['lr'], '-', color=CONTROL, linewidth=1.0, label='lr')
        lp = cols['lr'][np.isfinite(cols['lr']) & (cols['lr'] > 0)]
        if lp.size:                     # linear: the schedules are piecewise linear (ramp, hold)
            t.set_ylim(0, lp.max() * 1.45)   # the held lr sits under the legend, not through it
        t.set_ylabel('lr', fontsize=9)
        t.yaxis.set_major_formatter(ticker.FormatStrFormatter('%g'))
    legend(ax, hs, 'upper right')

# state --------------------------------------------------------------------------------------
if 'state' in axes:
    ax = axes['state']
    hs = []
    if 'dff_std' in cols:
        hs += ax.plot(step, cols['dff_std'], '-', color='r', linewidth=1.0, alpha=0.6, label='dff_std')
    if 'dff_mean' in cols:
        hs += ax.plot(step, cols['dff_mean'], '-', color='#64b5f6', linewidth=1.0, alpha=0.6,
                      label='dff_mean')
    top = ylim_top(cols['dff_std'], 'dff_std') if 'dff_std' in cols else None
    top = max(top or 0, np.nanmax(cols['dff_mean']) * 1.05 if 'dff_mean' in cols else 0) or 1.0
    bot = min(0.0, np.nanmin(cols['dff_mean']) * 1.05) if 'dff_mean' in cols else 0.0
    if bot < 0:                         # a negative mean has to read as negative
        bot = min(bot, -0.15 * top)
        ax.axhline(0, color='w', linewidth=0.5, alpha=0.3)
    ax.set_ylim(bot, top)
    style(ax, 'dff std / mean', 'r')
    if 'dff_max' in cols:
        t = twin(ax, 'm')
        hs += t.plot(step, cols['dff_max'], '-', color='m', linewidth=0.8, alpha=0.5, label='dff_max')
        t.set_ylim(0, ylim_top(cols['dff_max'], 'dff_max') or 1)
        t.set_ylabel('dff_max', fontsize=9)
    legend(ax, hs)

# generation ---------------------------------------------------------------------------------
if 'generation' in axes:
    ax = axes['generation']
    hs = []
    if gs.size and np.isfinite(gs[:, 4]).any():
        hs += ax.plot(gs[:, 0], gs[:, 4], '.', color='#aed581', markersize=2, alpha=0.5,
                      label='min_p')
        rx, ry = roll(gs[:, 0], gs[:, 4], 10)
        hs += ax.plot(rx, ry, '-', color='#aed581', linewidth=1.5, label='min_p (10)')
        ok = gs[:, 4][np.isfinite(gs[:, 4])]
        ax.set_ylim(0, np.percentile(ok, 99.5) * 1.15)
        ax.yaxis.set_major_formatter(ticker.FormatStrFormatter('%g'))
    style(ax, 'min_p (lower = better)', '#aed581')
    t = twin(ax, '#ffb74d')
    if gs.size:
        rx, ry = roll(gs[:, 0], gs[:, 2], 15)
        hs += t.plot(rx, ry, '-', color='#ffb74d', linewidth=1.0, alpha=0.8,
                     label='GENSCORE fluency % (15; its nats rescaled)')
    for i, (k, a) in enumerate(sorted(eg.items())):
        if a.size:
            hs += t.plot(a[:, 0], a[:, 2], 's-', color=EV_COLORS[i % 5], markersize=2.5,
                         linewidth=0.8, label=f'EVALG {k} fluency %')
    t.set_ylabel('fluency %', fontsize=9)
    legend(ax, hs)

# eval diagnostics ---------------------------------------------------------------------------
if 'diag' in axes:
    ax = axes['diag']
    hs = []
    for i, (k, a) in enumerate(sorted(evw.items())):
        if a.size:
            hs += ax.plot(a[:, 0], a[:, 3], 'o-', color=EV_COLORS[i % 5], markersize=2.5,
                          linewidth=1.0, label=f'warm penalty {k}')
            ax.annotate(f'{a[-1, 3]:+.4f}', (a[-1, 0], a[-1, 3]), textcoords='offset points',
                        xytext=(4, 4), fontsize=8, color=EV_COLORS[i % 5])
    style(ax, 'warm - cold (nats)', EV_COLORS[0])
    t = twin(ax, '#ef9a9a')
    for k, a in sorted(ev.items()):
        if a.size:
            hs += t.plot(a[:, 0], a[:, 3], 'x-', color='#ef9a9a', markersize=3, linewidth=0.7,
                         alpha=0.8, label=f'runaway % {k}')
    if gs.size:
        rx, ry = roll(gs[:, 0], 100 * gs[:, 3], 15)
        hs += t.plot(rx, ry, '-', color='#ce93d8', linewidth=1.0, alpha=0.8, label='rep1 % (15)')
    t.set_ylim(bottom=0)
    t.set_ylabel('%', fontsize=9)
    legend(ax, hs)

# data ---------------------------------------------------------------------------------------
if 'data' in axes:
    ax = axes['data']
    hs = []
    for k in [k for k in _data_cols if k.startswith('ep_')]:
        hs += ax.plot(step, cols[k], '-', color='#80deea', linewidth=1.2, alpha=0.8, label=k)
    style(ax, 'passes (ep_*)', '#80deea')
    off = 0.0
    exs = [k for k in _data_cols if k.startswith(('ex_', 'tok_'))]
    if exs:
        t = twin(ax, '#b0bec5')
        for k in exs:
            hs += t.plot(step, cols[k], '-', color='#b0bec5', linewidth=1.0, alpha=0.6, label=k)
        t.set_ylabel('examples', fontsize=9)
        off = 0.06
    # steps/s from the wall clock, per STEP interval; intervals across a restart are dropped
    try:
        tw = np.array([datetime.datetime.strptime(w, '%Y-%m-%d %H:%M:%S.%f').timestamp()
                       if w else np.nan for w in walls])
        ds, dt = np.diff(step), np.diff(tw)
        sps = np.where((ds > 0) & (dt > 0) & (dt < 600), ds / np.where(dt > 0, dt, 1), np.nan)
        if np.isfinite(sps).any():
            t = twin(ax, '#fff59d', offset=off)
            rx, ry = roll(step[1:], sps, 10)
            hs += t.plot(rx, ry, '-', color='#fff59d', linewidth=1.0, alpha=0.8, label='steps/s')
            t.set_ylim(0, np.nanpercentile(sps, 99) * 1.2)
            t.set_ylabel('steps/s', fontsize=9)
    except ValueError:
        pass
    legend(ax, hs, 'upper left')

# other STEP columns (the tau panel) -----------------------------------------------------------
if 'other' in axes:
    ax = axes['other']
    hs = []
    # beta and fgate have their own panel (gates, below); of the rest, a column an order of magnitude below the
    # largest goes on a right axis
    # with MEM lines the left axis is theirs (p50 / w per head, log) and the STEP tau is not drawn: the rest of
    # the columns share one right axis
    rest = [k for k in _other if k not in _gates and not (mem and k == 'tau')]
    mags = {k: np.nanmedian(np.abs(cols[k])) for k in rest}
    big = max(mags.values()) if mags else 0
    small = rest if mem else [k for k in rest if big and mags[k] < big / 20]
    groups = [] if mem else [(ax, [k for k in rest if k not in small], '')]
    if small:
        groups.append((twin(ax, '#bdbdbd'), small, ' (right)'))
    if mem:
        # the heads in thirds of each block's ladder (by head index, short to long base windows): low, mid, high;
        # each line the geometric mean of p50 / w over its heads in every block
        _H = 1 + max(h for v in mem.values() for _, h in v)
        _thirds = np.array_split(np.arange(_H), 3)
        ss = np.array(list(mem))
        for name, hh, c in zip(('low w', 'mid w', 'high w'), _thirds, ('#4fc3f7', '#ffd54f', '#f06292')):   # not beta's green
            hset = set(hh.tolist())
            ys = np.array([np.exp(np.mean([np.log(p_ / w_) for (_, h), (w_, p_) in v.items()
                                           if h in hset and w_ > 0 and p_ > 0] or [np.nan])) for v in mem.values()])
            hs += ax.plot(ss, ys, '.-', color=c, markersize=3, linewidth=1.2, alpha=0.9,
                          label=f'{name} (heads {hh[0]}-{hh[-1]})')
        hs += ax.plot([x0, x1], [1, 1], '-', color='w', linewidth=0.8, alpha=0.4, label='p50 = w')
        if d['gfloor']:                         # only the default gate has the w/2 floor
            hs += ax.plot([x0, x1], [0.5, 0.5], ':', color='w', linewidth=1.0, alpha=0.6, label='w/2 (gate floor)')
        ax.set_yscale('log')
        _logticks(ax)
        allr = np.concatenate([l.get_ydata() for l in ax.lines if l.get_label().endswith(')')])
        allr = allr[np.isfinite(allr)]
        ax.set_ylim(min(0.4, allr.min() / 1.15), max(1.3, allr.max() * 1.4))
        sl = max(mem)
        lr_ = np.array([p_ / w_ for w_, p_ in mem[sl].values() if w_ > 0 and p_ > 0])
        ax.set_title(f'MEM: median window p50 over base window w, geometric mean over the low, mid and high thirds of '
                     f'every block\'s ladder; '
                     f'at {_fmt_step(sl)}: '
                     + (f'{np.sum(lr_ < 0.55)} of {lr_.size} heads within 10% of w/2, ' if d['gfloor'] else
                        f'{np.sum(lr_ < 0.5)} of {lr_.size} heads below w/2, ')
                     + f'geometric mean p50/w {np.exp(np.log(lr_).mean()):.3f}', fontsize=8, loc='left', pad=2)
    for a_, ks, sfx in groups:
        for k in ks:
            c = EV_COLORS[_other.index(k) % 5]
            # drawn as the train loss is: the samples as fine dots, a rolling mean as a thin line
            a_.plot(step, cols[k], '.', color=c, markersize=1, alpha=0.3)
            rx, ry = roll(step, cols[k], args.smooth)
            hs += a_.plot(rx, ry, '-', color=c, linewidth=1.0, alpha=0.8, label=k + sfx)
    style(ax, 'memory window / base' if mem else 'tau')
    if mem:
        _logticks(ax)                               # after style(), which sets a linear minor locator
    # a little room above, more below, so the lower-right legend sits under the data on every axis
    for a_, ks, _ in groups:
        v = np.concatenate([cols[k][np.isfinite(cols[k])] for k in ks]) if ks else np.array([])
        if v.size:
            lo, hi = float(v.min()), float(v.max())
            r = (hi - lo) or abs(hi) or 1.0
            a_.set_ylim(lo - 0.35 * r, hi + 0.08 * r)
    if mem:                                         # the floor's points fill the bottom right
        ax.legend(handles=hs, loc='upper left', fontsize=7, framealpha=0.3, ncol=6)
    else:
        legend(ax, hs, 'lower right')

# gates: the write gate beta and (--cd_gate_sig) the forget gate's dial fgate, means of sigmoids in (0, 1) ---------
if 'gates' in axes:
    ax = axes['gates']
    hs = []
    for k, c in zip(_gates, ('#81c784', '#f06292')):
        ax.plot(step, cols[k], '.', color=c, markersize=1, alpha=0.3)
        rx, ry = roll(step, cols[k], args.smooth)
        hs += ax.plot(rx, ry, '-', color=c, linewidth=1.0, alpha=0.9, label=k)
    hs += ax.plot([x0, x1], [0.5, 0.5], ':', color='w', linewidth=0.8, alpha=0.5,
                  label='0.5' + (' (fgate: each head at its base window)' if 'fgate' in _gates else ''))
    ax.set_ylim(0, 1)
    style(ax, 'gate (sigmoid)')
    legend(ax, hs, 'lower right')

# DW: weight movement per group ----------------------------------------------------------------
DW_COLORS = dict(all='w', conv='#4fc3f7', qkv='#81c784', mout='#f06292', gate='#ffd54f', dec='#ba68c8')
if 'dw' in axes:
    ax = axes['dw']
    hs = []
    s = np.array(list(dw))
    groups = []
    for _, g in dw.values():
        groups += [n for n in g if n not in groups]
    t = twin(ax, '#bdbdbd')
    for i, n in enumerate(groups):
        c = DW_COLORS.get(n, EV_COLORS[i % 5])
        u = np.array([g.get(n, (np.nan,) * 3)[0] for _, g in dw.values()])
        r = np.array([g.get(n, (np.nan,) * 3)[1] for _, g in dw.values()])
        hs += ax.plot(s, u, '-', color=c, linewidth=1.0, alpha=0.8, label=n)
        t.plot(s, r, ':', color=c, linewidth=0.9, alpha=0.7)
    K = np.array([k for k, _ in dw.values()], dtype=float)
    hs += t.plot(s, 1 / np.sqrt(K), '--', color='#bdbdbd', linewidth=0.7, alpha=0.6, label='r jitter floor')
    ax.set_yscale('log')
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi * 4)                     # headroom for the legend
    t.set_ylim(0, 1.05)
    t.set_ylabel('r  net / path (dotted)', fontsize=9)
    style(ax, 'u  |dw| / |w| per update', 'w')
    ax.yaxis.set_minor_locator(ticker.LogLocator(subs='auto'))
    ax.legend(handles=hs, loc='upper left', fontsize=7, framealpha=0.3, ncol=len(hs))
    ax.set_title('DW: weight movement per group (u solid, left log; r dotted, right)', fontsize=8,
                 loc='left', pad=2)

# SHARP: top Hessian eigenvalue against the SGD limit ---------------------------------------------
if 'babylm' in axes:                            # EVALBL: macro accuracy per suite; ema solid, live dashed
    ax = axes['babylm']
    hs = []
    ORDER = ('blimp', 'supplement', 'ewok', 'entity', 'hellaswag', 'arc_easy', 'arc_challenge', 'piqa',
             'winogrande', 'mmlu')
    suites = sorted({k[1] for k in bl}, key=lambda x: (ORDER.index(x) if x in ORDER else 99, x))
    BLC = ['#4fc3f7', '#81c784', '#f06292', '#ffd54f', '#ba68c8', '#ff8a65', '#e0e0e0', '#4db6ac', '#aed581',
           '#a1887f', '#ffb74d', '#90a4ae']
    chance, bench = d['chance'], d['bench']
    ends = []                                       # last ema value of each task, labelled after the limits are set
    for (w, su), a in sorted(bl.items(), key=lambda kv: (suites.index(kv[0][1]), kv[0][0] == 'live')):
        c = BLC[suites.index(su) % len(BLC)]
        live, sb = w == 'live', su in bench
        hs += ax.plot(a[:, 0], a[:, 1], ('s' if sb else 'o') + ('--' if live else '-'), color=c,
                      markersize=2.5 if live else 3.5, linewidth=0.8 if live else 1.0, alpha=0.6 if live else 0.95,
                      label=su + (' (live)' if live else ''))
        if not live:
            ends.append([a[-1, 0], a[-1, 1], f'{a[-1, 1]:.1f} {su}', c])
    cs = sorted({chance.get(su, 50.0) for su in suites})
    for ch in cs:                                   # chance: 50 pairs, 25 four-way, 20 entity tracking
        ax.axhline(ch, color='#9e9e9e', linestyle=':', linewidth=0.8, alpha=0.6)
    style(ax, 'eval accuracy %', '#4fc3f7')
    v = np.concatenate([a[:, 1] for a in bl.values()] + [np.array(cs)])
    ax.set_ylim(v.min() - 2, v.max() + 0.45 * (v.max() - v.min() + 4))
    lo, hi = ax.get_ylim()
    gap = (hi - lo) * 7.5 / (ax.get_window_extent().height * 72 / fig.dpi)   # one 7 pt text line in data units
    ends.sort(key=lambda e: e[1])
    ly = -np.inf
    tr = mtransforms.offset_copy(ax.transData, fig=fig, x=4, units='points')
    for x, y, t, c in ends:                         # bottom up: each label at least one line above the last
        ly = max(y, ly + gap)
        ax.text(x, ly, t, transform=tr, fontsize=7, color=c, va='center', clip_on=False)
    ax.legend(handles=hs, loc="upper left", fontsize=7, framealpha=0.3, ncol=min(6, len(hs)))  # headroom above keeps it off the points
    ax.set_title('EVAL accuracy %: BabyLM suites (EVALBL macro, circles) and standard benchmarks (EVALSB acc, '
                 f'squares); dotted: chance {", ".join(f"{x:g}" for x in cs)}', fontsize=8, loc='left', pad=2)

if 'fluency' in axes:                           # GENSCORE (and EVALG) fluency %: 100 = held-out text
    ax = axes['fluency']
    hs, v = [], []
    if gs.size:
        ax.plot(gs[:, 0], gs[:, 2], '.', color='#ffb74d', markersize=2, alpha=0.35)
        rx, ry = roll(gs[:, 0], gs[:, 2], 15)
        hs += ax.plot(rx, ry, '-', color='#ffb74d', linewidth=1.2, alpha=0.9, label='GENSCORE fluency % (15)')
        v.append(gs[:, 2])
    for i, (k, a) in enumerate(sorted(eg.items())):
        if a.size:
            hs += ax.plot(a[:, 0], a[:, 2], 's-', color=EV_COLORS[i % 5], markersize=2.5,
                          linewidth=0.8, label=f'EVALG {k} fluency %')
            v.append(a[:, 2])
    ax.axhline(100, color='#ffb74d', linestyle=':', linewidth=0.7, alpha=0.5)
    ok = np.concatenate(v) if v else np.array([])
    ok = ok[np.isfinite(ok)]
    if ok.size:
        ax.set_ylim(min(0, np.percentile(ok, 1)), max(110, np.percentile(ok, 99) * 1.1))
    style(ax, 'fluency %', '#ffb74d')
    legend(ax, hs)

if 'sharp' in axes:                             # the raw probe: the sharpness lam
    ax = axes['sharp']
    s, lam = sh[:, 0], sh[:, 1]
    hs = ax.plot(s, lam, '.-', color='#ff8a65', markersize=4, linewidth=0.9, alpha=0.85, label='lam')
    v = list(lam[np.isfinite(lam)])
    if lr_col is not None:                      # the momentum-0 SGD edge: lam above it is past the stability limit
        lr = lr_col
        ok = np.isfinite(lr) & (lr > 0)
        if ok.any():
            hs += ax.plot(step[ok], 2 / lr[ok], '-', color='#ffffff', linewidth=1.0, alpha=0.5, label='2/lr',
                          zorder=4)             # above the lam points, which would otherwise hide it
            v.append(2 / lr[ok][-1])            # its current level sets the range (a warmup from 0 runs off the top)
    if v:
        # log scale: the spikes (10-100x the body) and the body both readable
        v = np.array(v, dtype=float)
        v = v[np.isfinite(v) & (v > 0)]
        fin = lam[np.isfinite(lam) & (lam > 0)]
        if args.outliers:                       # everything, spikes included
            top = v.max() * 3                   # headroom for the legend (log)
        else:                                   # a fixed top: a failed probe (8e13) or the warmup start is cut off
            top = min(args.lam_max, v.max() * 3)
            hidden = int((fin > top).sum())
            if hidden:
                print(f'lam: {hidden}/{fin.size} probes above the SHARP axis top {top:.4g} '
                      f'(max {fin.max():.4g}; --outliers shows them)')
        ax.set_yscale('log')
        ax.set_ylim(v[v <= top].min() / 1.5 if (v <= top).any() else top / 10, top)
    style(ax, 'lam (log)' if ax.get_yscale() == 'log' else 'lam', '#ff8a65')
    if ax.get_yscale() == 'log':
        _logticks(ax)                           # after style(), which sets a linear minor locator
    ax.legend(handles=hs, loc='upper left', fontsize=7, framealpha=0.3, ncol=len(hs))
    ax.set_title('SHARP: lam, the top Hessian eigenvalue of one training window\'s loss (the sharpness; '
                 'in units of the base lr), and 2/lr, the momentum-0 SGD stability edge', fontsize=8, loc='left', pad=2)

if 'reach' in axes:                             # EVALX: excess loss by the age of the history cut off
    ax = axes['reach']
    k = _ev_main if _ev_main in xr else sorted(xr)[0]     # the main eval corpus (EVALX runs on one)
    pts = xr[k]
    S = np.array(list(pts), dtype=float)
    names = []
    for _, _, cs in pts.values():                   # every c range any line has, short to long
        names += [n for n, _ in cs if n not in names]
    names.sort(key=lambda n: int(n[1:].split('-')[0]))
    cmap = plt.get_cmap('plasma')
    FLOOR = 1e-3                                    # nats: below it (and <= 0) a range is noise, not drawn
    hs, ends, v = [], [], []
    for i, n in enumerate(names):
        y = np.array([dict(cs).get(n, np.nan) for _, _, cs in pts.values()], dtype=float)
        y[~(y > FLOOR)] = np.nan
        c = cmap(0.92 - 0.82 * i / max(1, len(names) - 1))     # short range warm (yellow), long range cool (purple)
        hs += ax.plot(S, y, 'o-', color=c, markersize=2.5, linewidth=1.0, alpha=0.95, label=n)
        ok = np.isfinite(y)
        if ok.any():
            v += list(y[ok])
            j = np.flatnonzero(ok)[-1]
            ends.append([S[j], y[j], f'{y[j]:.3f} {n}', c])
    tail = np.array([r[1] for r in pts.values()], dtype=float)
    tail[~(tail > FLOOR)] = np.nan
    hs += ax.plot(S, tail, '--', color='w', linewidth=1.0, alpha=0.7, label='tail64')
    v += list(tail[np.isfinite(tail)])
    ax.set_yscale('log')
    _logticks(ax)
    if v:
        ax.set_ylim(max(FLOOR, min(v) / 1.5), max(v) * 2.5)    # headroom for the legend
    style(ax, 'excess loss (nats)', '#ce93d8')
    ax.yaxis.set_minor_locator(ticker.LogLocator(base=10, subs=(3.0, 4.0, 6.0, 7.0, 8.0, 9.0)))
    ax.yaxis.set_minor_formatter(ticker.NullFormatter())
    tr = mtransforms.offset_copy(ax.transData, fig=fig, x=4, units='points')
    lo, hi = np.log10(ax.get_ylim())
    gap = (hi - lo) * 7.5 / (ax.get_window_extent().height * 72 / fig.dpi)   # one 7 pt line, in log10 units
    ly = -np.inf
    for x, y, t, c in sorted(ends, key=lambda e: e[1]):     # end labels, bottom up, one line apart
        ly = max(np.log10(y), ly + gap)
        ax.text(x, 10 ** ly, t, transform=tr, fontsize=7, color=c, va='center', clip_on=False)
    last = list(pts.values())[-1]
    ax.legend(handles=hs, loc='upper left', fontsize=7, framealpha=0.3, ncol=min(11, len(hs)))
    ax.set_title(f'EVALX reach ({k}): excess loss when the history older than c tokens is cut off, by c range '
                 f'(log; <= {FLOOR:g} not drawn); last mean {last[0]:+.4f}, tail64 {last[1]:+.4f}',
                 fontsize=8, loc='left', pad=2)

# restarts -----------------------------------------------------------------------------------
for s, _ in restarts:
    for p, ax in axes.items():
        if p != 'restarts':
            ax.axvline(s, color='#bdbdbd', linestyle=':', linewidth=0.8, alpha=0.6)
if restarts and 'restarts' in axes:
    ax = axes['restarts']
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    for s, changed in restarts:
        label = ', '.join(changed) if changed else 'restart'
        label = label if len(label) <= 42 else label[:41] + '…'     # fits the 2.1 in lane
        ax.plot([s, s], [0, 0.06], '-', color='#bdbdbd', linewidth=1.0)
        ax.text(s, 0.08, label, rotation=90, va='bottom', ha='center', fontsize=6.5,
                color='#e0e0e0')
    ax.set_ylim(0, 1)
    ax.set_title('restarts: arguments changed' if args.arg_restarts or args.all_restarts else
                 'restarts after a NaN (resumed from the last checkpoint)', fontsize=8, loc='left', pad=2)

# x axis, title ------------------------------------------------------------------------------
last = panels[-1]
for p in panels:
    if p != last:
        axes[p].tick_params(labelbottom=False)
axes[last].set_xlabel('step')


def _training_hours():
    """Hours of training by step: the wall clock between STEP lines, gaps over 10 minutes (a stopped run,
    its restart) left out. (steps, hours), both increasing, or None."""
    try:
        tw = np.array([datetime.datetime.strptime(w, '%Y-%m-%d %H:%M:%S.%f').timestamp() if w else np.nan
                       for w in d['wall']])
    except ValueError:
        return None
    s_, ok = d['step'], np.isfinite(tw)
    s_, tw = s_[ok], tw[ok]
    if s_.size < 2:
        return None
    dt = np.diff(tw)
    h = np.concatenate([[0.0], np.cumsum(np.where((dt > 0) & (dt < 600), dt, 0.0))]) / 3600
    keep_ = np.concatenate([[True], np.diff(s_) > 0])      # strictly increasing steps for the interpolation
    return np.maximum.accumulate(s_[keep_]), np.maximum.accumulate(h[keep_])


_th = _training_hours()
_extra_bottom = 0.0
if _th is not None and _th[1][-1] > 0:
    _s, _h = _th
    _sx = np.concatenate([[-1e18], _s, [1e18]])            # flat beyond the log, so the inverse stays defined
    _hx = np.concatenate([[_h[0] - 1e-9], _h, [_h[-1] + 1e-9]])
    # under the step axis of the bottom panel: 0.55 in below its frame (the step ticks and label sit between)
    top = axes[last].secondary_xaxis(-0.55 / HEIGHT[last], functions=(lambda x: np.interp(x, _sx, _hx),
                                                                     lambda y: np.interp(y, _hx, _sx)))
    H = float(np.interp(x1, _s, _h)) - float(np.interp(x0, _s, _h))
    unit = next(u for u in (1, 2, 3, 6, 12, 24, 48, 72, 168, 336, 720, 1e9) if H / u <= 10)
    top.xaxis.set_major_locator(ticker.MultipleLocator(unit))
    top.xaxis.set_major_formatter(ticker.FuncFormatter(
        lambda y, _: f'{y / 24:g}d' if unit >= 24 else (f'{y:g}h' if y < 24 else f'{int(y // 24)}d {y % 24:g}h')))
    top.tick_params(axis='x', labelsize=8, colors='#bdbdbd')
    top.set_xlabel('training time (wall clock, stops left out)', fontsize=9, color='#bdbdbd', labelpad=2)
    _extra_bottom = 0.6


def _training_tokens():
    """Training tokens by step, from the STEP lines' tok_t (cumulative over the run, resumes included).
    (steps, tokens), both increasing, or None."""
    t = cols.get('tok_t')
    if t is None:
        return None
    s_, ok = step, np.isfinite(t)
    s_, t = s_[ok], t[ok]
    if s_.size < 2 or t[-1] <= 0:
        return None
    keep_ = np.concatenate([[True], np.diff(s_) > 0])
    return np.maximum.accumulate(s_[keep_]), np.maximum.accumulate(t[keep_])


def _fmt_count(v):
    v = abs(v)
    for u, k in ((1e12, 'T'), (1e9, 'G'), (1e6, 'M'), (1e3, 'K')):
        if v >= u:
            return f'{v / u:g}{k}'
    return f'{v:g}'


_tt = _training_tokens()
if _tt is not None:
    _ts, _t = _tt
    # extended linearly at the run's mean rate past both ends (a far-away flat pad breaks the tick placement)
    _r = (_t[-1] - _t[0]) / max(_ts[-1] - _ts[0], 1)
    _span = 10 * max(_ts[-1] - _ts[0], 1)
    _ksx = np.concatenate([[_ts[0] - _span], _ts, [_ts[-1] + _span]])
    _ktx = np.concatenate([[_t[0] - _r * _span], _t, [_t[-1] + _r * _span]])
    # below the training-time axis (or in its place when the log has no wall clock)
    tk = axes[last].secondary_xaxis(-(0.55 + _extra_bottom) / HEIGHT[last],
                                    functions=(lambda x, sx=_ksx, tx=_ktx: np.interp(x, sx, tx),
                                               lambda y, sx=_ksx, tx=_ktx: np.interp(y, tx, sx)))
    tk.xaxis.set_major_locator(ticker.MaxNLocator(nbins=10, steps=[1, 2, 2.5, 5, 10]))
    tk.xaxis.set_major_formatter(ticker.FuncFormatter(lambda y, _: _fmt_count(y)))
    tk.tick_params(axis='x', labelsize=8, colors='#bdbdbd')
    _what = 'bytes' if d.get('tokenizer') == 'byte' else 'tokens'
    tk.set_xlabel(f'training {_what} (all rows)', fontsize=9, color='#bdbdbd', labelpad=2)
    _extra_bottom += 0.6
    fig.set_figheight(fig.get_figheight() + 0.6)
axes[last].xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: _fmt_step(v)))
axes[panels[0]].set_xlim(x0, x1 + 0.01 * (x1 - x0))

name = os.path.basename(args.log)
name = name[4:] if name.startswith('exp.') else name
head = f'{name}   step {step[-1]:,.0f}'
try:
    t0 = datetime.datetime.strptime(d['wall'][0], '%Y-%m-%d %H:%M:%S.%f')
    t1 = datetime.datetime.strptime(d['wall'][-1], '%Y-%m-%d %H:%M:%S.%f')
    head += (f'   {t1:%Y-%m-%d %H:%M}, {datetime.timedelta(seconds=int((t1 - t0).total_seconds()))} '
             f'since step {d["step"][0]:,.0f}')
except (ValueError, IndexError):
    pass
facts = []
if _ev_main:
    a = evl[_ev_main] if evl.get(_ev_main) is not None and evl[_ev_main].size else ev[_ev_main]
    b = int(np.argmin(a[:, 1]))
    facts.append(f'{EVL if a is not ev[_ev_main] else "EVAL"} {_ev_main} {a[-1, 1]:.4f} @ {_fmt_step(a[-1, 0])} (best {a[b, 1]:.4f} @ '
                 f'{_fmt_step(a[b, 0])})')
    if _ev_main in evw and evw[_ev_main].size:
        a = evw[_ev_main]
        facts.append(f'cold {a[-1, 1]:.4f}, warm penalty {a[-1, 3]:+.4f}')
    if evb.get(_ev_main):
        facts.append('bands ' + ' / '.join(f'{v:.3f}' for _, v in evb[_ev_main][-1][1]))
if gs.size and np.isfinite(gs[:, 4]).any():
    ok = gs[:, 4][np.isfinite(gs[:, 4])]
    facts.append(f'min_p {ok[-1]:.4f} (last 10: {ok[-10:].mean():.4f})')
if sh.size:
    facts.append(f'lam {sh[-1, 1]:.2f}, eta*lam {sh[-1, 3]:.2f} @ {_fmt_step(sh[-1, 0])}')
for k in ('lr', 'mom'):
    if k in cols:
        facts.append(f'{k} {cols[k][np.isfinite(cols[k])][-1]:g}')
    elif k in const:
        facts.append(f'{k} {const[k]:g} (constant)')
_nans = sum(len(c[0][len('NaN at '):].split(', ')) for _, c in restarts if c and c[0].startswith('NaN at '))
if _nans:
    head += f'   ·   NaN restarts {_nans} (dotted lines)'
fig.suptitle(head + '\n' + '   ·   '.join(facts), fontsize=10, x=0.01, ha='left', y=0.995)
fig.subplots_adjust(left=0.055, right=0.88, top=1 - 0.75 / fig.get_figheight(),
                    bottom=(0.45 + _extra_bottom) / fig.get_figheight())



def _xy(a_):
    """(x, y, points) of every data-space line and scatter on an axis (not axvlines, bands or text); points: a
    cloud of markers (no connecting line), whose range is taken robustly."""
    out = []
    for l in a_.lines:
        if l.get_transform() == a_.transData and np.size(l.get_ydata()):
            out.append((np.asarray(l.get_xdata(), dtype=float), np.asarray(l.get_ydata(), dtype=float),
                        l.get_linestyle() in ('None', '', ' ', 'none')))
    for c in a_.collections:
        if (hasattr(c, 'get_offsets') and len(c.get_offsets()) and c.get_offset_transform() == a_.transData
                and type(c).__name__ == 'PathCollection'):
            o = np.asarray(c.get_offsets(), dtype=float)
            out.append((o[:, 0], o[:, 1], True))
    return out


def _yfrom(a_, x_from):
    """Rescale an axis's y limits to its visible data at steps >= x_from, keeping the panel's headroom above and
    below its data in proportion (in log10 on a log axis). Points outside the current limits (capped outliers)
    stay out, and a cloud of single-step points (train loss, g1) counts from its 0.5th to 99.5th percentile.
    Unchanged when the data from x_from on are flat or missing."""
    lg = a_.get_yscale() == 'log'
    f = (lambda v: np.log10(np.where(v > 0, v, np.nan))) if lg else (lambda v: v)
    lo, hi = (float(v) for v in f(np.asarray(a_.get_ylim(), dtype=float)))
    if not (np.isfinite(lo) and np.isfinite(hi) and hi > lo):
        return
    all_, new = [], []
    for x, y, pts in _xy(a_):
        y = f(y)
        ok = np.isfinite(x) & np.isfinite(y) & (y >= lo) & (y <= hi)
        for keep, dst in ((ok, all_), (ok & (x >= x_from), new)):
            v = y[keep]
            if pts and v.size > 50:
                v = np.percentile(v, [0.5, 99.5])
            dst.append(v)
    all_, new = np.concatenate(all_ or [np.zeros(0)]), np.concatenate(new or [np.zeros(0)])
    if not new.size or not all_.size:
        return
    d0, d1, n0, n1 = all_.min(), all_.max(), new.min(), new.max()
    if not (n1 - n0 > 1e-9 * max(1.0, abs(n1)) and d1 > d0):
        return
    r = n1 - n0
    below = min(0.5, max(0.03, (d0 - lo) / (d1 - d0)))     # bottom legend room kept; a 0-anchored panel loses its gap
    above = min(3.0, max(0.05, (hi - d1) / (d1 - d0)))     # legend headroom kept
    nlo, nhi = n0 - below * r, n1 + above * r
    a_.set_ylim(*((10 ** nlo, 10 ** nhi) if lg else (nlo, nhi)))


_zoom = args.yfrom and x1 > args.yfrom * 1.1 and x0 < args.yfrom and not args.outliers
for a_ in fig.axes:          # --yfrom: every y axis covers the data from that step on (the end of the lr ramp)
    if _zoom and a_.get_visible() and a_.name == 'rectilinear' and a_.get_yscale() in ('linear', 'log'):
        _yfrom(a_, args.yfrom)

for a_ in fig.axes:                                 # every linear y axis starts at 0 (unless its data go below 0)
    if _zoom or a_.get_yscale() != 'linear' or not a_.get_visible() or a_.name != 'rectilinear':
        continue
    lo, hi = a_.get_ylim()
    ys = [np.asarray(l.get_ydata(), dtype=float) for l in a_.lines if np.size(l.get_ydata())]
    ys += [c.get_offsets()[:, 1].astype(float) for c in a_.collections if hasattr(c, 'get_offsets') and len(c.get_offsets())]
    dmin = min((np.nanmin(y) for y in ys if np.isfinite(y).any()), default=0.0)
    if hi > 0 and dmin >= 0:
        a_.set_ylim(0.0, hi)
    elif hi > 0 and dmin < 0 <= lo:
        a_.set_ylim(dmin, hi)



def _show_all(a_):
    """--outliers: widen an axis's y limits (never narrow them) until every sample drawn in its x range is inside,
    with a 3% margin (in log10 on a log axis): overrides every panel's caps (SHARP's --lam_max, ylim_top, the
    percentile clips) and --yfrom's zoom."""
    lg = a_.get_yscale() == 'log'
    xa, xb = sorted(a_.get_xlim())
    ys = []
    for x, y, _ in _xy(a_):
        ok = np.isfinite(x) & np.isfinite(y) & (x >= xa) & (x <= xb) & ((y > 0) if lg else True)
        ys.append(y[ok])
    v = np.concatenate(ys or [np.zeros(0)])
    if not v.size:
        return
    f, g = (np.log10, lambda t: 10 ** t) if lg else (lambda t: t, lambda t: t)
    lo, hi = (float(f(t)) for t in a_.get_ylim())
    d0, d1 = float(f(v.min())), float(f(v.max()))
    m = 0.03 * max(d1 - d0, 1e-9)
    if d0 < lo or d1 > hi:
        a_.set_ylim(g(min(lo, d0 - m)), g(max(hi, d1 + m)))


if args.outliers:                                   # the full range of every panel, last (after the 0 anchoring)
    for a_ in fig.axes:
        if a_.get_visible() and a_.name == 'rectilinear' and a_.get_yscale() in ('linear', 'log'):
            _show_all(a_)

if args.save:
    fig.savefig(args.save, dpi=args.dpi, facecolor=fig.get_facecolor())
    print('wrote', args.save)
else:
    plt.show()

#!/usr/bin/env python
"""Weights release: publish a checkpoint of the current full release's run to Hugging Face, nothing else.

Hugging Face is the authority on everything that depends on the weights: model.safetensors, config.json (and its
older name vla_args.json, kept for vla.py before config.json),
metrics.json (every weight-dependent number, read live by the github.io page), the card README.md rendered from
the template model_card.md.in, train.png / train.svg (tools/chart.py's default view of the whole run), train.log
and samples.md (every generated sample in full). GitHub is not touched; it changes only at a full release, by
hand (which also tags the code, and uploads the weight-independent copies Hugging Face keeps, such as the
architecture figure).

  python tools/release_weights.py --ckpt COPY_OF_RUN_CHECKPOINT --log log/exp.<run> --out DIR            # dry run
  python tools/release_weights.py ... --push        # gate, upload, squash the history, verify, roll back on failure
  python tools/release_weights.py --meta_only --out DIR [--push]   # the published files + config.json, fresh card

vla.py --release_every_h H runs this detached (nice, CPU only) at checkpoint steps that have EVALBL and EVALSB.

Steps: health checks (finite weights, no NaN / non-finite / Traceback in the log since the last release); freeze
the running average (--ema); CPU evals (FineWeb, FineWeb-Edu, BabyLM dev; --eval_json reuses earlier ones); the
BabyLM suite and benchmarks from the trainer's own GPU evals at this step (CPU only if missing); samples (fixed
prompts, seed 1, plus --null samples from <NUL> alone, seeds 1..N); metrics.json; the log cut at the step and the
chart drawn from it; the card; the weights. With --push: only if the primary corpus (release.json "primary", the
one the run trains on) beats the metrics.json now on Hugging Face (same version; when Hugging Face holds another
version, the first weights of this one go up without a score to beat), then one commit,
super_squash_history, and a --pretrained eval that must reproduce metrics.json exactly; on a mismatch the previous
files are uploaded again.

The Hugging Face token is read from --token_file (default ~/.config/vla/hf_token, a fine-grained token that can
write only the release repo), never from the environment or the hub's login cache.
"""
import argparse, datetime, fcntl, glob, json, math, os, re, shutil, statistics, subprocess, sys, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import release_docs  # noqa: E402,F401  (the card renderer, run as a script below)

PROMPTS = ['The colors of the rainbow are', 'The best way to learn a new language is',
           "My grandmother's recipe for apple pie starts with",
           'When you plant a vegetable garden, the first thing to do is', 'The history of the bicycle began in']
CORPORA = {'fineweb': 'fineweb', 'fwedu': 'fwedu', 'babylmdev': 'babylmdev'}

ap = argparse.ArgumentParser()
ap.add_argument('--ckpt', default=None, help='a COPY of the run checkpoint (never the live file)')
ap.add_argument('--log', default=None, help='the run\'s training log')
ap.add_argument('--out', required=True, help='the folder uploaded to Hugging Face (created)')
ap.add_argument('--src', default=os.path.join(ROOT, 'tools', 'release'), help='release.json and the templates')
ap.add_argument('--ema', default=300, type=int, help='running average to publish (--weight_ema time constant)')
ap.add_argument('--eval_json', default=None, help='reuse this --eval_json output instead of running the evals')
ap.add_argument('--samples_pick', default='1,2,3,4,5', help='which of the 5 prompts go on the card (1-based)')
ap.add_argument('--n_prompt', type=int, default=None, help='tokens generated after each prompt (default: release.json n_prompt, else 200)')
ap.add_argument('--sentences', type=int, default=5, help='sentences kept per prompted sample on the card')
ap.add_argument('--null', type=int, default=6, help='samples generated from <NUL> alone (no prompt)')
ap.add_argument('--n_null', type=int, default=None, help='tokens per <NUL> sample (default: release.json n_null, else 400)')
ap.add_argument('--bench', type=int, default=1000, help='benchmark items each, when they must run on the CPU')
ap.add_argument('--since', type=int, default=None, help='health check: log lines after this step (default: the '
                                                        'step of the metrics.json on Hugging Face, else 0)')
ap.add_argument('--bench_device', default='cpu', help='where the BabyLM suite and benchmarks run when the log '
                'lacks them (cuda: minutes instead of hours; the corpus evals stay on the CPU)')
ap.add_argument('--bench_gpu', default='0', help='--bench_device cuda: CUDA_VISIBLE_DEVICES for that eval')
ap.add_argument('--threads', type=int, default=8, help='CPU threads for the evals and generation')
ap.add_argument('--python', default=sys.executable)
ap.add_argument('--token_file', default=os.path.expanduser('~/.config/vla/hf_token'))
ap.add_argument('--push', action='store_true', help='upload to Hugging Face (default: dry run, the folder only)')
ap.add_argument('--force', action='store_true', help='--push even if the primary score does not beat the published one '
                                                     '(the first push of a new version, a full release)')
ap.add_argument('--no_verify', action='store_true', help='--push: skip the --pretrained eval round trip')
ap.add_argument('--meta_only', action='store_true',
                help='no new weights: take the files now on Hugging Face, add config.json (the hub-download counter '
                     'counts requests for it; vla.py --pretrained reads it) and re-render the card from the published '
                     'metrics.json and the current template; --push uploads, squashes and verifies (no --ckpt, --log)')
ap.add_argument('--keep', action='store_true', help='keep the checkpoint copy and the frozen checkpoint')
a = ap.parse_args()
if not a.meta_only and not (a.ckpt and a.log):
    ap.error('--ckpt and --log are required (except with --meta_only)')

rel = json.load(open(os.path.join(a.src, 'release.json')))
PRIMARY = rel.get('primary', 'fineweb')
a.n_prompt = a.n_prompt or rel.get('n_prompt', 200)     # a byte model writes more ticks per word
a.n_null = a.n_null or rel.get('n_null', 400)
os.makedirs(a.out, exist_ok=True)
work = os.path.join(a.out, '.work')
os.makedirs(work, exist_ok=True)
VLA = [a.python, os.path.join(ROOT, 'vla.py')]
CPU = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS=str(a.threads), MKL_NUM_THREADS=str(a.threads))
for k in ('HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN'):      # subprocesses never see a token
    CPU.pop(k, None)
REPO = rel['hf_repo']

_lock = open(os.path.join(os.path.dirname(os.path.abspath(a.out)), '.release.lock'), 'w')
try:
    fcntl.flock(_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
except OSError:
    sys.exit('another release_weights.py holds the lock in this folder')


def log(msg):
    line = f'{datetime.datetime.now():%Y-%m-%d %H:%M:%S} {msg}'
    print(line, flush=True)
    open(os.path.join(work, 'release.log'), 'a').write(line + '\n')


def run(cmd, out=None, env=None):
    log('$ ' + ' '.join(repr(c) if (' ' in c or not c) else c for c in cmd))
    r = subprocess.run(cmd, env=env or CPU, cwd=ROOT, text=True, capture_output=True, stdin=subprocess.DEVNULL)
    if out:
        open(out, 'w').write(r.stdout + r.stderr)
    if r.returncode:
        sys.exit(f'failed ({r.returncode}): {" ".join(cmd)}\n{r.stderr[-2000:]}')
    return r.stdout


def published():
    """metrics.json on Hugging Face now, or None."""
    try:
        return json.load(urllib.request.urlopen(f'https://huggingface.co/{REPO}/resolve/main/metrics.json', timeout=30))
    except Exception as ex:                                     # noqa: BLE001
        log(f'no metrics.json on {REPO} ({ex})')
        return None


cur = published()


def push_verified(msg, step_, nats):
    """Upload a.out, squash, check that --pretrained reproduces nats on PRIMARY, else restore the previous files."""
    from huggingface_hub import HfApi, snapshot_download
    if not os.path.exists(a.token_file):
        sys.exit(f'no token file {a.token_file}')
    if os.stat(a.token_file).st_mode & 0o077:
        sys.exit(f'{a.token_file} is readable by others: chmod 600 it')
    api = HfApi(token=open(a.token_file).read().strip())
    backup = os.path.join(work, 'previous')
    if cur is not None:
        snapshot_download(REPO, local_dir=backup, token=api.token)
        log(f'saved the published files (step {cur.get("step")}) in {backup}')
    api.upload_folder(repo_id=REPO, folder_path=a.out, ignore_patterns=['.work/*', '.work', '.cache/*', '.cache'],
                      commit_message=msg)
    api.super_squash_history(repo_id=REPO)
    log(f'uploaded to https://huggingface.co/{REPO} and squashed the history')
    if not a.no_verify:
        vj = os.path.join(work, 'verify.json')
        run(VLA + ['--pretrained', REPO, '--eval', '--device', 'cpu', '--eval_corpora', PRIMARY, '--eval_docs', '100',
                   '--eval_json', vj, '--log', os.path.join(work, 'verify.log')])
        got = round(json.load(open(vj))['results'][PRIMARY]['clean'], 6)
        ok = got == nats
        log(f'verify: --pretrained {PRIMARY} {got} {"==" if ok else "!="} metrics.json {nats}')
        if not ok:
            if os.path.isdir(backup):
                api.upload_folder(repo_id=REPO, folder_path=backup, ignore_patterns=['.cache/*', '.cache'],
                                  commit_message=f'roll back: step {step_} did not verify')
                api.super_squash_history(repo_id=REPO)
                log('ROLLED BACK to the previous files')
            sys.exit('VERIFY FAILED: the published weights do not reproduce metrics.json')
    shutil.rmtree(backup, ignore_errors=True)
    log('published')


if a.meta_only:                                             # the published files, plus config.json and a fresh card
    if cur is None:
        sys.exit('--meta_only: nothing is published yet')
    from huggingface_hub import snapshot_download
    snapshot_download(REPO, local_dir=a.out, ignore_patterns=['.gitattributes'])
    shutil.rmtree(os.path.join(a.out, '.cache'), ignore_errors=True)
    cfg, old = os.path.join(a.out, 'config.json'), os.path.join(a.out, 'vla_args.json')
    if not os.path.exists(cfg):
        shutil.copy(old, cfg)                               # vla_args.json stays: older vla.py reads it
    subprocess.run([a.python, os.path.join(HERE, 'release_docs.py'), 'card', '--src', a.src, '--metrics',
                    os.path.join(a.out, 'metrics.json'), '--out', os.path.join(a.out, 'README.md')], check=True)
    log(f'staged {sorted(x for x in os.listdir(a.out) if not x.startswith("."))} in {a.out}')
    if not a.push:
        log('dry run: nothing uploaded (--push to publish)')
        raise SystemExit(0)
    push_verified(f'{cur["version"]} weights at step {cur["step"]}: config.json', cur['step'],
                  cur['scores'][PRIMARY]['nats'])
    raise SystemExit(0)


def tidy():
    """Remove the checkpoint copy (when it sits beside --out, as vla.py --release_every_h puts it) and the frozen
    checkpoint, and the weights of all but the newest 3 bundles beside this one (their logs, cards and samples
    stay). Runs at exit, success or not."""
    if a.keep:
        return
    here = os.path.dirname(os.path.abspath(a.out))
    for p_ in glob.glob(os.path.join(work, 'frozen_*.pt')) + (
            [a.ckpt] if os.path.dirname(os.path.abspath(a.ckpt)) == here else []):
        if os.path.exists(p_):
            os.remove(p_)
    sib = sorted((d for d in glob.glob(os.path.join(os.path.dirname(here), '*')) if os.path.basename(d).isdigit()),
                 key=lambda d: int(os.path.basename(d)))
    for d in sib[:-3]:
        for f_ in glob.glob(os.path.join(d, 'hf', 'model.safetensors')) + glob.glob(os.path.join(d, 'ckpt.pt')):
            os.remove(f_)


import atexit  # noqa: E402
atexit.register(tidy)

# 0. health ------------------------------------------------------------------------------------------------------
import torch  # noqa: E402
torch.set_num_threads(a.threads)
c = torch.load(a.ckpt, map_location='cpu', weights_only=False)
sa = c.get('saved_args') or {}
sa = sa if isinstance(sa, dict) else vars(sa)
run_name = os.path.basename(str(sa.get('save') or '')).removesuffix('.pt')
if run_name and run_name != rel['run']:
    sys.exit(f'checkpoint is from {run_name}, the release is {rel["run"]}: a different run is a full release')
step = int(c['step'])
since = a.since if a.since is not None else (cur['step'] if cur and cur.get('run') == rel['run'] else 0)
bad = []
_pat = re.compile(r'^(?:STEP|[A-Z][A-Z-]*:?\s+step)\s+(\d+)')
_at = 0
for line in open(a.log):
    mm = _pat.match(line)
    if mm:
        _at = int(mm.group(1))
    if (since < _at <= step and line.startswith(('STEP', 'WARNING', 'Traceback', 'STOP', 'EVAL ', '*** HALT'))
            and re.search(r'\bnan\b|non-finite|Traceback|diverg', line, re.I)):        # not the sampled text
        bad.append(line.strip()[:160])
if bad:
    sys.exit(f'not released: {len(bad)} unhealthy log lines in steps ({since}, {step}], e.g. {bad[0]}')
w = c['weight_ema']
e = w.get(a.ema, w.get(str(a.ema)))
sd = c['state_dict']
for k in sd:
    if k in e:
        sd[k] = e[k].clone()
if not all(torch.isfinite(t).all() for t in sd.values() if t.is_floating_point()):
    sys.exit(f'not released: the ema{a.ema} weights at step {step} are not finite')
for k in ('optimizer', 'win_optimizer', 'weight_ema'):
    c.pop(k, None)
frozen = os.path.join(work, f'frozen_{step}.pt')
torch.save(c, frozen)
log(f'step {step}: healthy since step {since}; froze the ema{a.ema} weights into {frozen}')

# 1. evals -------------------------------------------------------------------------------------------------------
# The BabyLM suite (EVALBL) and the standard benchmarks (EVALSB) are slow on a CPU (HellaSwag: ~3 s an item), so
# they come from the trainer's own GPU evals of the same running average at this step when the log has them
# (vla.py --eval_babylm / --eval_bench); only what is missing runs here.
SUITE = {'blimp': 'BLiMP (grammar)', 'supplement': 'BLiMP supplement', 'ewok': 'EWoK (world knowledge)',
         'entity': 'Entity tracking'}
BENCH = {'hellaswag': 'HellaSwag', 'arc_easy': 'ARC-Easy', 'arc_challenge': 'ARC-Challenge', 'piqa': 'PIQA',
         'winogrande': 'WinoGrande', 'mmlu': 'MMLU'}
tag = f'ema{a.ema // 1000}K' if a.ema % 1000 == 0 else f'ema{a.ema}'
suite, bench = {}, {}
_num = r'([0-9.]+)'
for line in open(a.log):
    mm = re.match(r'^EVALBL\s+step\s+(\d+)\s+(\S+)\s+(\S+)\s+n\s*(\d+)\s+macro\s+' + _num + r'%(?:\s+chance\s+' + _num + '%)?', line)
    if mm and int(mm.group(1)) == step and mm.group(2) == tag:
        suite[mm.group(3)] = dict(n=int(mm.group(4)), acc=float(mm.group(5)),
                                  chance=float(mm.group(6)) if mm.group(6) else None)
    mm = re.match(r'^EVALSB\s+step\s+(\d+)\s+(\S+)\s+(\S+)\s+n\s*(\d+)\s+acc\s+' + _num + r'%\s+norm\s+' + _num +
                  r'%\s+chance\s+' + _num + '%', line)
    if mm and int(mm.group(1)) == step and mm.group(2) == tag:
        bench[mm.group(3)] = dict(n=int(mm.group(4)), acc=float(mm.group(5)), acc_norm=float(mm.group(6)),
                                  chance=float(mm.group(7)))
need_bl = not suite or any(v['chance'] is None for v in suite.values())
need_sb = not bench
log(f'from the log at step {step} ({tag}): BabyLM {sorted(suite) or "none"}, benchmarks {sorted(bench) or "none"}')
ej = a.eval_json or os.path.join(work, 'eval.json')
if not a.eval_json:
    cmd = VLA + ['--load', frozen, '--eval', '--device', 'cpu', '--eval_corpora', ','.join(CORPORA), '--eval_docs', '100',
                 '--eval_json', ej, '--log', os.path.join(work, 'eval.log')]
    extra = (['--eval_babylm', '1'] if need_bl else []) + (['--eval_bench', str(a.bench)] if need_sb else [])
    if need_sb:
        log(f'WARNING: no EVALSB at step {step} in the log; running the benchmarks on the {a.bench_device} '
            f'({a.bench} items each{", slow" if a.bench_device == "cpu" else ""})')
    E2 = None
    if extra and a.bench_device != 'cpu':
        # first (vla.py --release_every_h never gets here: its steps have EVALBL + EVALSB in the log), so a manual
        # full release can run this while the trainer is stopped and restart it before the slow CPU evals. The
        # corpus losses stay on the CPU (the --pretrained round trip reproduces them exactly there); the BabyLM
        # suite and the benchmarks are accuracies, which the device does not change
        ej2 = os.path.join(work, 'eval_bench.json')
        run(VLA + ['--load', frozen, '--eval', '--device', a.bench_device, '--eval_corpora', PRIMARY, '--eval_docs', '1',
                   '--eval_json', ej2, '--log', os.path.join(work, 'eval_bench.log')] + extra,
            out=os.path.join(work, 'eval_bench.out'), env=dict(CPU, CUDA_VISIBLE_DEVICES=a.bench_gpu))
        E2 = json.load(open(ej2))
        log(f'{a.bench_device} evals done: {", ".join(k for k in ("babylm", "bench") if E2["results"].get(k))}')
    else:
        cmd += extra
    run(cmd, out=os.path.join(work, 'eval.out'))
    if E2:
        E = json.load(open(ej))
        for k_ in ('babylm', 'bench'):
            if E2['results'].get(k_):
                E['results'][k_] = E2['results'][k_]
        json.dump(E, open(ej, 'w'), indent=1)
E = json.load(open(ej))
if int(E['step']) != step:
    sys.exit(f'{ej} is step {E["step"]}, the checkpoint {step}')
R = E['results']
for t_, d in (R.get('babylm') or {}).items():
    if need_bl:
        suite = {k: dict(n=v['n'], acc=v['macro'], chance=v['chance']) for k, v in d.items()}
for t_, d in (R.get('bench') or {}).items():
    if need_sb:
        bench = {k: dict(n=v['n'], acc=v['acc'], acc_norm=v['acc_norm'], chance=v['chance']) for k, v in d.items()}


# 2. samples -----------------------------------------------------------------------------------------------------
def generate(prompt, n, seed):
    o = run(VLA + ['--load', frozen, '--generate', '--n', str(n), '--prompt', prompt, '--seed', str(seed),
                   '--device', 'cpu', '--log', os.path.join(work, 'gen.log')])
    keep, body = False, []
    for line in o.split('\n'):               # the generated text sits between "── generated" and a closing rule
        if line.startswith('── generated'):
            keep = True
            continue
        if keep and line.strip() and set(line.strip()) <= set('─'):
            break
        if keep:
            body.append(line)
    t = ' '.join(' '.join(body).split())
    if t.startswith('<NUL>'):
        t = t[len('<NUL>'):].strip()
    if prompt and t.startswith(prompt):
        t = t[len(prompt):].strip()
    if not t:
        sys.exit(f'no generated text found for prompt {prompt!r} (the --generate output changed?)')
    return t


def sentences(t, k=None):
    """The first k sentences of t (all whole sentences if k is None), with an ellipsis if text was cut."""
    s = re.split(r'(?<=[.!?])\s+', t)
    if k is None:
        whole = s if re.search(r'[.!?]["\')\]]?$', t) else s[:-1]
        return ' '.join(whole or s) + ('' if len(whole) == len(s) else ' …')
    return ' '.join(s[:k]) + (' …' if len(s) > k else '')


full, samples, nulls = [], [], []
for p in PROMPTS:
    t = generate(p, a.n_prompt, 1)
    full.append((p, 1, t))
    samples.append(dict(prompt=p, text=sentences(t, a.sentences)))
for seed in range(1, a.null + 1):
    t = generate('', a.n_null, seed)
    full.append(('', seed, t))
    nulls.append(dict(seed=seed, text=sentences(t)))
pick = [samples[int(i) - 1] for i in a.samples_pick.split(',')]
if any(not s['text'] or s['text'][0] in '.,;:' for s in pick):
    log('WARNING: a picked sample is empty or starts with punctuation; check --samples_pick')
with open(os.path.join(a.out, 'samples.md'), 'w') as f:
    f.write(f'# Samples, {rel["version"]} at step {step:,}\n\nEvery sample generated for this update, in full, by '
            f'`python vla.py --pretrained --generate --n N --prompt P --seed S` (min_p {sa.get("min_p") or 0:.4f}, '
            f'temperature 1). Bold: the prompt. The model card shows them cut at a sentence end.\n\n')
    f.write(f'## From `<NUL>` alone (no prompt), {a.n_null} tokens each\n\n')
    for p, s_, t in full:
        if not p:
            f.write(f'**seed {s_}:** {t}\n\n')
    f.write(f'## From a prompt, {a.n_prompt} tokens each (seed 1)\n\n')
    for p, s_, t in full:
        if p:
            f.write(f'**{p}** {t}\n\n')
log(f'samples: {len(samples)} prompted, {len(nulls)} from <NUL>')

# 3. metrics.json ------------------------------------------------------------------------------------------------
lr, taus, raw, ema, minp = None, [], {}, {}, []
for line in open(a.log):
    if line.startswith('STEP '):
        f = line.split()
        s = int(f[1])
        if s <= step:
            lr = float(f[f.index('lr') + 1])
            if s > step - 200000:
                taus.append(float(f[f.index('tau') + 1]))
    elif line.startswith('EVAL step') and f' {PRIMARY}' in line:
        f = line.split()
        s = int(f[2])
        if step - 200000 < s <= step:
            (ema if f[4] == f'{PRIMARY}~ema{a.ema}' else raw if f[4] == PRIMARY else {})[s] = float(f[6])
    elif line.startswith('GENSCORE'):
        mm = re.search(r'step +(\d+).*min_p ([0-9.]+)', line)
        if mm and step - 250000 < int(mm.group(1)) <= step:
            minp.append(float(mm.group(2)))
gain = sorted(raw[s] - ema[s] for s in raw if s in ema)
# the NaN restarts up to the published step, as tools/chart.py marks them: a '*** HALT: non-finite' in the run's .out
# (vla.py writes it there, not to the log) followed by the STARTUP of the resume from the last checkpoint
nan_halts, halt = [], None
if os.path.exists(a.log + '.out'):
    for line in open(a.log + '.out', errors='replace'):
        mm = re.match(r'\*\*\* HALT: non-finite \w+ at step (\d+)', line)
        if mm:
            halt = int(mm.group(1))
        elif line.startswith('STARTUP') and halt is not None:
            if halt <= step:
                nan_halts.append(halt)
            halt = None
else:
    log(f'no {a.log}.out: the card counts no NaN restarts')
W = [[round(x, 4) for x in (-sd[f'cd.{b}.lam']).exp().tolist()] for b in range(len([k for k in sd if k.endswith('.lam')]))]
tokens = step * rel['rows']
git = subprocess.run(['git', '-C', ROOT, 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
m = {'schema': 2, 'version': rel['version'], 'tag': rel['tag'], 'run': rel['run'], 'code_commit': git,
     'primary': PRIMARY, 'step': step, 'tokens': tokens, 'updates': tokens // rel['tokens_per_update'],
     'date': datetime.date.today().isoformat(),
     'scores': {**{k: {'nats': round(R[c_]['clean'], 6), 'runaway_pct': R[c_]['runaway_pct'], 'docs': R[c_]['docs']}
                   for k, c_ in CORPORA.items()},
                'babylm_suite': {k: {'label': SUITE.get(k, k), **{f: (round(x, 1) if isinstance(x, float) else x)
                                                                   for f, x in v.items()}} for k, v in suite.items()},
                'bench': {k: {'label': BENCH.get(k, k), **{f: (round(x, 1) if isinstance(x, float) else x)
                                                          for f, x in v.items()}}
                          for k, v in sorted(bench.items(), key=lambda kv: list(BENCH).index(kv[0]) if kv[0] in BENCH else 99)}},
     'min_p': round(statistics.mean(minp), 4) if minp else None,
     'training': {'lr': lr, 'ema_gain': [round(gain[0], 3), round(gain[-1], 3)] if gain else None,
                  'tau_mean': round(statistics.mean(taus), 1) if taus else None,
                  'nan_restarts': nan_halts},
     'windows': W, 'windows_range': [min(map(min, W)), max(map(max, W))],
     'samples': pick, 'samples_null': nulls}
json.dump(m, open(os.path.join(a.out, 'metrics.json'), 'w'), indent=1, ensure_ascii=False)
log(f'metrics.json: {PRIMARY} {m["scores"][PRIMARY]["nats"]}, runaway {m["scores"][PRIMARY]["runaway_pct"]} %')

# 4. log, chart, card, weights -----------------------------------------------------------------------------------
n = 0
with open(a.log) as f, open(os.path.join(a.out, 'train.log'), 'w') as o:
    for line in f:
        mm = _pat.match(line)
        if mm and int(mm.group(1)) > step:
            break
        o.write(line)
        n += 1
log(f'train.log: {n} lines through step {step}')
for ext in ('png', 'svg'):                                  # chart.py's default view, every step from 0
    subprocess.run([a.python, os.path.join(ROOT, 'tools', 'chart.py'), '--log', os.path.join(a.out, 'train.log'),
                    '--since', '0', '--save', os.path.join(a.out, f'train.{ext}'), '--out_logs', a.log + '.out'],
                   env=dict(CPU, MPLBACKEND='Agg'), cwd=ROOT, check=True, capture_output=True)
card = os.path.join(a.out, 'README.md')
subprocess.run([a.python, os.path.join(HERE, 'release_docs.py'), 'card', '--src', a.src, '--metrics',
                os.path.join(a.out, 'metrics.json'), '--out', card], check=True)
fig = os.path.join(ROOT, 'docs', 'figures', f'vla_{rel["version"]}.svg')
if os.path.exists(fig):                                     # the card shows the architecture figure
    shutil.copy(fig, a.out)
run(VLA + ['--load', frozen, '--push', '--hub_repo', '-', '--push_dir', a.out, '--device', 'cpu'])
log(f'staged {sorted(x for x in os.listdir(a.out) if not x.startswith("."))} in {a.out}')


if not a.push:
    log('dry run: nothing uploaded (--push to publish)')
    raise SystemExit(0)

# 5. publish -----------------------------------------------------------------------------------------------------
if not a.force and (cur is None or cur.get('version') != rel['version']):
    # the first weights of a new full release (release.json, committed with its docs): no score to beat yet;
    # the checkpoint was already checked to be from release.json's run
    log(f'first push of {rel["version"]} to {REPO}' + (f': replacing {cur.get("version")} (step {cur.get("step")})' if cur else ''))
elif not a.force:
    prev = cur['scores'].get(cur.get('primary', 'fineweb'), {}).get('nats', math.inf)
    if m['scores'][PRIMARY]['nats'] >= prev:
        log(f'not published: {PRIMARY} {m["scores"][PRIMARY]["nats"]} does not beat the published {prev} '
            f'(step {cur["step"]})')
        raise SystemExit(0)
push_verified(f'{rel["version"]} weights at step {step}', step, m['scores'][PRIMARY]['nats'])

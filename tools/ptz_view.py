#!/usr/bin/env python
"""Active-vision PTZ viewer: a random but legal pan/tilt/zoom walk over TextCaps images.

Shows the raw image with the current region of interest, the discrete PTZ action values (one-hot
strips, illegal bins hatched) and the aperture the model would see (default 224x224 RGB). Each image
runs --seconds of walk at --fps ticks per second, then a new random image; every image starts
zoomed out and centred.

PTZ encoding (one tick = one absolute state, emitted by the action head, fed back as input):
  zoom z in 0..Z-1   square crop side s_z = S0 * (A / S0) ** (z / (Z-1)), S0 = min(W, H), A = aperture:
                     z = 0 is the centred short-side square (100% zoomed out), z = Z-1 is one image pixel
                     per aperture pixel. Geometric, so each zoom step is the same ratio.
  pan  p in 0..P-1   x0 = round(p / (P-1) * (W - s_z)): a fraction of the LEGAL range at this zoom,
  tilt t in 0..T-1   y0 = round(t / (T-1) * (H - s_z)). The crop always lies inside the image: real
                     pixels only, no borders. The centre bin is (P-1)/2.
  legal              an axis whose range is 0 (W == s_z or H == s_z, i.e. zoom 0 on the short side, both
                     axes on a square image) allows only its centre bin. Any legal state can follow any
                     other (--slew N: each axis moves at most N bins per tick, so zooming out to 0 from an
                     off-centre tilt must first re-centre the tilt).

  python tools/ptz_view.py                        # interactive window
  python tools/ptz_view.py --save /tmp/ptz.mp4    # file (mp4 needs ffmpeg; .gif works without)
  python tools/ptz_view.py --foveate 0.35         # zoomed-out and centred views most common
"""
import argparse
import glob
import io
import os
import random

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--data', default=os.path.join(os.environ.get('VLA_DATA', '/data'), 'textcaps/data/train-*.parquet'))
ap.add_argument('--aperture', type=int, default=224, help='aperture side in pixels (224: 4x4 stride 2 at layer 1, 3x3 stride 2 at layer 8, the other 30 valid 3x3: 224 111 109 .. 99 49 47 .. 3 1)')
ap.add_argument('--zoom', type=int, default=6, help='zoom levels (6 with a 224 aperture: x1.28 per step on a 768 px short side)')
ap.add_argument('--pan', type=int, default=17, help='pan bins (odd: a centre bin)')
ap.add_argument('--tilt', type=int, default=17, help='tilt bins (odd)')
ap.add_argument('--slew', type=int, default=0, help='most bins an axis moves per tick (0: no limit, any legal state is one tick away)')
ap.add_argument('--fps', type=float, default=10.0, help='ticks per second (the window prints the rate it achieves)')
ap.add_argument('--seconds', type=float, default=30.0, help='walk length per image')
ap.add_argument('--images', type=int, default=0, help='images to show (0: forever; with --save default 2)')
ap.add_argument('--dwell', default='0.2,1.2', help='seconds to rest at each reached target: min,max')
ap.add_argument('--foveate', type=float, default=0.0, metavar='SIGMA',
                help='foveated targets: zoom ~ |N(0, SIGMA x (zoom levels - 1))| (zoomed-out views common) and pan, tilt ~ '
                     'N(centre, SIGMA x 8 bins) (centred views common); e.g. 0.35. 0: the default (zoom biased in, '
                     'pan and tilt uniform)')
ap.add_argument('--resample', default='box', choices=['box', 'lanczos', 'bicubic', 'nearest'],
                help='crop -> aperture filter. box (area average) is the faithful downsample; nearest looks crisper '
                     'but aliases (text breaks up, moire); the aperture is soft at zoom 0 whatever the filter')
ap.add_argument('--seed', type=int, default=None)
ap.add_argument('--scale', type=float, default=1.0, help='window size (dpi 100 x SCALE): smaller is faster over ssh -X')
ap.add_argument('--save', default=None, help='write an .mp4/.gif instead of opening a window')
args = ap.parse_args()
assert args.pan % 2 and args.tilt % 2, 'odd --pan/--tilt, so there is a centre bin'
rng = random.Random(args.seed)
Z, P, T, A = args.zoom, args.pan, args.tilt, args.aperture
PC, TC = (P - 1) // 2, (T - 1) // 2


def side(z, W, H):
    """Crop side in image pixels at zoom z (an integer, A <= side <= min(W, H); smaller images: min(W, H))."""
    S0 = min(W, H)
    if S0 <= A:
        return S0
    return int(round(S0 * (A / S0) ** (z / (Z - 1))))


def crop_box(z, p, t, W, H):
    s = side(z, W, H)
    x0 = int(round(p / (P - 1) * (W - s)))
    y0 = int(round(t / (T - 1) * (H - s)))
    return x0, y0, s


def legal(z, p, t, W, H):
    if not (0 <= z < Z and 0 <= p < P and 0 <= t < T):
        return False
    s = side(z, W, H)
    return (W > s or p == PC) and (H > s or t == TC)


def legal_move(a, b, W, H):
    return legal(*b, W, H) and (not args.slew or max(abs(i - j) for i, j in zip(a, b)) <= args.slew)


def _gauss_bin(centre, sigma, n):
    """A bin drawn from N(centre, sigma), rounded; redrawn until it lies in 0..n-1 (a truncated Gaussian)."""
    while True:
        b = int(round(rng.gauss(centre, sigma)))
        if 0 <= b < n:
            return b


def target():
    """A random PTZ target (legality is checked by the caller, which redraws)."""
    if args.foveate > 0:          # foveated: zoomed-out and centred views most common
        f = args.foveate
        while True:               # zoom: a half Gaussian from 0 (zoomed out), truncated at Z-1
            z = int(round(abs(rng.gauss(0, f * (Z - 1)))))
            if z < Z:
                break
        return z, _gauss_bin(PC, f * PC, P), _gauss_bin(TC, f * TC, T)
    return min(Z - 1, int(rng.triangular(0, Z, Z * 0.7))), rng.randrange(P), rng.randrange(T)


def walk(W, H, n):
    """n ticks of PTZ states: from (0, centre, centre) (zoomed out, centred), jumps (--slew N: greedy legal
    steps) to random legal targets, resting a few ticks at each."""
    st, out = (0, PC, TC), []
    lo, hi = (max(0, int(round(float(v) * args.fps))) for v in args.dwell.split(','))
    rest, goal = 0, None
    while len(out) < n:
        out.append(st)
        if rest:
            rest -= 1
            continue
        if goal is None or st == goal:
            if goal is not None:
                rest = rng.randint(lo, hi)
            while True:          # a random legal target, zoom biased in (reading text needs it)
                g = target()
                sd = side(g[0], W, H)     # an axis with no room at this zoom: its centre (not a redraw,
                g = (g[0], g[1] if W > sd else PC, g[2] if H > sd else TC)    # which would make zoom 0 rare)
                if legal(*g, W, H) and g != st:
                    goal = g
                    break
            continue
        if not args.slew:        # no slew limit: jump straight to the target (a saccade)
            st = goal
            continue
        r = args.slew
        cand = [(st[0] + dz, st[1] + dp, st[2] + dt) for dz in range(-r, r + 1)
                for dp in range(-r, r + 1) for dt in range(-r, r + 1)]
        cand = [c for c in cand if legal_move(st, c, W, H)]
        d = lambda c: sum(abs(i - j) for i, j in zip(c, goal))
        best = min(d(c) for c in cand)
        st = rng.choice([c for c in cand if d(c) == best])
    for a, b in zip(out, out[1:]):
        assert legal_move(a, b, W, H), (a, b)
    return out


def view(img, z, p, t):
    W, H = img.size
    x0, y0, s = crop_box(z, p, t, W, H)
    assert 0 <= x0 and 0 <= y0 and x0 + s <= W and y0 + s <= H
    c = img.crop((x0, y0, x0 + s, y0 + s))
    m = dict(box=Image.BOX, lanczos=Image.LANCZOS, bicubic=Image.BICUBIC, nearest=Image.NEAREST)[args.resample]
    return c.resize((A, A), m if s >= A or args.resample == 'nearest' else Image.BICUBIC)


files = sorted(glob.glob(args.data))
if not files:                 # no local copy: one train shard (1,689 images, 433 MB) into the Hugging Face cache
    from huggingface_hub import hf_hub_download
    print(f'no parquet files at {args.data}: downloading one TextCaps train shard (433 MB, once)', flush=True)
    files = [hf_hub_download('lmms-lab-encoder/TextCaps', 'data/train-00000-of-00013.parquet', repo_type='dataset')]


def random_example():
    f = pq.ParquetFile(rng.choice(files))
    g = f.read_row_group(rng.randrange(f.num_row_groups), columns=['image', 'image_id', 'caption_str'])
    r = g.slice(rng.randrange(g.num_rows), 1).to_pylist()[0]
    return Image.open(io.BytesIO(r['image']['bytes'])).convert('RGB'), r['image_id'], r['caption_str']


import matplotlib
if args.save:
    matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import animation, patches

n_tick = int(round(args.seconds * args.fps))
n_img = args.images or (2 if args.save else 0)
fig = plt.figure(figsize=(13, 7.2), dpi=None if args.save else 100 * args.scale)
gs = fig.add_gridspec(4, 2, width_ratios=[2.2, 1], height_ratios=[3.2, 0.42, 0.42, 0.42], hspace=0.55, wspace=0.08, top=0.84, bottom=0.05)
ax_img, ax_ap = fig.add_subplot(gs[:, 0]), fig.add_subplot(gs[0, 1])
ax_z, ax_p, ax_t = (fig.add_subplot(gs[i, 1]) for i in (1, 2, 3))
for ax in (ax_img, ax_ap):
    ax.set_xticks([]), ax.set_yticks([])
live = not args.save          # window: blit the changing artists over a cached background
# every artist is made once and updated in place (rebuilding them each tick cost ~70 ms)
im_img = ax_img.imshow(np.zeros((2, 2, 3), np.uint8))
im_ap = ax_ap.imshow(np.zeros((A, A, 3), np.uint8), interpolation='nearest', animated=live)
rect = ax_img.add_patch(patches.Rectangle((0, 0), 1, 1, fill=False, ec='#ffd400', lw=2, animated=live))
line, = ax_img.plot([], [], '-', c='#ffd400', lw=0.8, alpha=0.6, animated=live)
ttl_img = ax_img.set_title('', fontsize=8, loc='left')
ttl_ap = ax_ap.text(0.5, 1.03, '', transform=ax_ap.transAxes, ha='center', va='bottom', fontsize=8, animated=live)
strips = []
for ax, n, name in ((ax_z, Z, 'zoom'), (ax_p, P, 'pan'), (ax_t, T, 'tilt')):
    cells = [ax.add_patch(patches.Rectangle((i, 0), 0.92, 1, fc='#ffffff', ec='#606060', lw=0.6, animated=live))
             for i in range(n)]
    ax.set_xlim(-0.1, n), ax.set_ylim(0, 1)
    if name == 'zoom':        # every level, the ends named: 0 = the whole short side, top = native pixels
        ax.set_yticks([]), ax.set_xticks([i + 0.46 for i in range(n)])
        ax.set_xticklabels(['0\nfit'] + [str(i) for i in range(1, n - 1)] + [f'{n - 1}\n1:1'], va='top')
    else:
        ax.set_yticks([]), ax.set_xticks(range(0, n, 2 if n > 9 else 1))
    ax.tick_params(labelsize=7, length=0)
    lab = ax.text(0, 1.12, '', transform=ax.transAxes, ha='left', va='bottom', fontsize=8, animated=live)
    strips.append((cells, lab, name, n))
dynamic = [im_ap, rect, line, ttl_ap] + [a for c, lab, _, _ in strips for a in c + [lab]]
state = {}


def new_image():
    img, iid, caps = random_example()
    W, H = img.size
    state.update(img=img, W=W, H=H, path=walk(W, H, n_tick), k=0, trail=[])
    im_img.set_data(np.asarray(img))
    im_img.set_extent((-0.5, W - 0.5, H - 0.5, -0.5))
    ax_img.set_xlim(-0.5, W - 0.5), ax_img.set_ylim(H - 0.5, -0.5)
    wrap = '\n'.join(c if len(c) < 80 else c[:77] + '...' for c in caps[:5])
    ttl_img.set_text(f'TextCaps {iid}  {W}x{H}\n{wrap}')
    if live:                  # the static part changed: redraw it once (on_draw caches it) and send it all
        fig.canvas.draw()
        fig.canvas.blit(fig.bbox)
        state.pop('img_box', None)


def on_draw(_):               # any full draw (a new image, a window resize): the new background
    state['bg'] = fig.canvas.copy_from_bbox(fig.bbox)


def regions():
    """The figure regions that change each tick: the aperture and the three strips with their labels, and
    on the image the crop box and its trail (with last tick's, to erase it). Only these are sent to the display,
    which over X11 forwarding (ssh -X) is what limits the rate."""
    from matplotlib.transforms import Bbox
    r = fig.canvas.get_renderer()
    out = [Bbox.union([ax_ap.bbox, ttl_ap.get_window_extent(r)])]
    out += [Bbox.union([cells[0].axes.bbox, lab.get_window_extent(r)]) for cells, lab, _, _ in strips]
    b = Bbox.union([rect.get_window_extent(r), line.get_window_extent(r)]).padded(4)
    b = Bbox.intersection(b, ax_img.bbox.padded(4)) or b
    prev, state['img_box'] = state.get('img_box'), b
    out.append(Bbox.union([b, prev]) if prev is not None else ax_img.bbox)
    return out


def update():
    """Advance one tick: move every dynamic artist."""
    if not state or state['k'] >= n_tick:
        new_image()
    z, p, t = state['path'][state['k']]
    W, H = state['W'], state['H']
    x0, y0, s = crop_box(z, p, t, W, H)
    rect.set_bounds(x0, y0, s, s)
    state['trail'].append((x0 + s / 2, y0 + s / 2))
    line.set_data(*zip(*state['trail'][-20:]))
    im_ap.set_data(np.asarray(view(state['img'], z, p, t)))
    ttl_ap.set_text(f'aperture {A}x{A} RGB  (crop {s}x{s} at {x0},{y0}; {s / A:.2f} px/px)\n'
                    f'tick {state["k"]}/{n_tick}  t={state["k"] / args.fps:.1f}s')
    cur = (z, p, t)
    near = lambda c: legal_move(cur, c, W, H) or c == cur
    for (cells, lab, name, n), axis in zip(strips, range(3)):
        for i, c in enumerate(cells):
            nb = list(cur)
            nb[axis] = i
            ok = near(tuple(nb))
            c.set_facecolor('#ffd400' if i == cur[axis] else ('#ffffff' if ok else '#d0d0d0'))
            c.set_hatch(None if ok else '////')
        lab.set_text(f'{name} = {cur[axis]}   (one-hot of {n}; hatched = illegal now)')
    state['k'] += 1


if args.save:
    n = n_img * n_tick
    anim = animation.FuncAnimation(fig, lambda _: update(), frames=n, interval=1000 / args.fps, blit=False)
    writer = animation.PillowWriter(fps=args.fps) if args.save.endswith('.gif') else animation.FFMpegWriter(fps=args.fps)
    anim.save(args.save, writer=writer, dpi=80)
    print(f'wrote {args.save}: {n_img} images x {n_tick} ticks')
else:
    import time
    total, period = (n_img * n_tick if n_img else None), 1.0 / args.fps
    shown, t0, t_rate, k_rate = 0, time.perf_counter(), time.perf_counter(), 0
    fig.canvas.mpl_connect('draw_event', on_draw)
    plt.show(block=False)
    while plt.fignum_exists(fig.number) and (total is None or shown < total):
        update()
        fig.canvas.restore_region(state['bg'])
        for a in dynamic:
            ax_of = a.axes
            ax_of.draw_artist(a)
        for b in regions():
            fig.canvas.blit(b)
        fig.canvas.flush_events()
        shown += 1
        k_rate += 1
        now = time.perf_counter()
        if now - t_rate > 5:      # the rate actually shown, for the terminal
            print(f'{k_rate / (now - t_rate):.1f} ticks/s shown (asked {args.fps:g})', flush=True)
            t_rate, k_rate = now, 0
        wait = t0 + shown * period - time.perf_counter()
        if wait > 0:
            fig.canvas.start_event_loop(wait)   # responsive, and no redraw (plt.pause redraws the whole figure)
        elif wait < -1:           # fell behind: do not try to catch up in a burst
            t0 = time.perf_counter() - shown * period

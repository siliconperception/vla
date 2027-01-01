"""Draw docs/figures/vla_<model>.svg: one clock tick of a VLA model, 16:9 (1920 x 1080).

usage: python tools/figure_vla.py [--model v498|v499|v502|v505|v511|v531|v533|v536|v538|v540|v541|v552|v564|v569|v579|v583|v592|v594|v597|v624|v626|v646|v650|v657|v662|v736|v739|v752|v760|v761|v765|v778|v791|v802|v803|v813|v820] [--out OUT]

v498: recurrent CNN + two order-2 Legendre memories (4096, 64 ticks) + copy + recall attention, never
reset. v499: no registers, the recall attention's ring is the whole state, reset at each example.
v502: the residual cascade of an EMA (512 ticks) and the residual copy, read through per-sample RMSnorm,
+ recall attention, reset at each example. v505: two recurrent layers in series, each with that cascade, no
recall attention; 1920 x 2160, two 16:9 panes: the whole tick on top, one layer zoomed in below. v511: v505
with the layers' EMA windows 16 (layer 1) and 64 (layer 2) ticks. v531: one layer, its EMA (16 ticks to start)
written at a learned rate per channel and position (--write_gate), plus the residual copy. v533: v531's
architecture, trained on with SGD lr 0.001 and Nesterov momentum 0.95. v536: --convdelta 6 --lm, a
text-only model of 6 residual blocks of per-tick convs, each carrying a gated delta-rule matrix memory per grid
position, trained a window at a time; 1920 x 2160, the whole model above and one block below. v538: v536
with --grid_hist 8 (the input grid a learned map of the last 8 tokens, starting as concentric rings) and
--reset_prob 0.5 (half the training documents start unreset: a stress test for perception discontinuities).
v540: v538 with a third conv 3x3 + BN + ReLU in every block (--cd_convs 3).
v541: v540's model, trained at a 10x lower learning rate (--lr_final 0.0001); drawn as v540.
v552: v540 without the time conv's FIFO (--cd_taps 1: a per-channel scale of RMS(x)), write strength
beta in (0, 2) (--cd_neg), decay windows within x2 of fixed bases (--cd_band 2, --cd_windows), every
document reset in training.
v564: 3 ConvDelta blocks of 7 conv 3x3 + BN + ReLU layers each (--convdelta 3 --cd_convs 7), no time conv
(--cd_taps 0), the token replicated to every grid position (no --grid_hist), every document reset.
v569: 7 blocks of 7 convs at 256 channels (--c_context 256 --convdelta 7 --cd_convs 7), each block's
memory first, then its convs (--cd_delta_first); otherwise as v564.
v579: 7 blocks at 256 channels, convs then memory, no skip around the convs (--cd_no_res --cd_mem_res: the
only add is the per-position one around the memory read), no ctx_cat, no per-position G, P, no linout, the
input grid the last 4 tokens on fixed concentric rings (--grid_hist 4 --grid_rings).
v583: v579 with a 1x1 conv after each block's convs (--cd_mix_out), base windows 16 … 16,384 ticks
(--cd_windows 16:16384), and the state never reset between documents (--reset_prob 0).
v592: 7 blocks at 256 channels, each u = x + 1x1(3 x (conv 3x3 + BN + ReLU)(x)) (the skip around the convs
back), then x' = u + out(S q); the token replicated through ctx_cat (no G, P), no linout, base windows
2 … 16,384 ticks, the state never reset.
v594: the same model as v592 (rerun from scratch after v593's 512-channel convs).
v597: v594 continued (lr 3e-4, batch 40), the same model as v592.
v624: v592 without BatchNorm (--cd_no_bn): each block u = x + 1x1(3 x (conv 3x3 + ReLU)(x)).
v626: v624 continued (AdamW lr 1e-3, weight decay 0.1), the same model as v624.
v646: v624 on a 9x9 grid with 5 convs per block (--context 9 --cd_convs 5), a causal depthwise 3x3 conv over
4 ticks on q, k, v (--cd_qkv_conv 3x3x4), the decoder 3x3 convs 9->7->5->3->1 with a ReLU after all but the
last (--dec_tree_kernels 3,3,3,3 --dec_relu), no weight decay, 16 rows.
v650: v646 with a BatchNorm before every ReLU, in the blocks (--no-cd_no_bn) and the decoder (--dec_bn), base
windows starting 1 … 256 ticks (--cd_windows 1:256), the q, k, v conv as an nn.Conv3d (the same function).
v657: v650 with fixed base windows, 1 … 1,024 ticks log-spaced over all 42 heads (--cd_tau), the gate moving
each within x/÷4 (--cd_band 4), every document reset (--reset_prob 1), AdamW weight decay 0.01 (none on the
gates), trained on FineWeb-Edu.
v662: v657's model, trained on from AdamW to plain SGD (no momentum, no weight decay, lr 0.1 then 0.2);
drawn as v657 with the training caption changed.
v736: v646 with 12 heads of 24 per position (--cd_heads 12 --cd_dim 24), learned base windows starting
1 … 64 ticks (--cd_windows 1:64) pulled toward a power-law spread (--tau_pl 0.1), every document reset, a
1x1 read-out starting small (--cd_out_init 0.1), trained on FineWeb by SGD with Nesterov momentum 0.9 and the
lr steered by the sharpness (--schedule sharp).
v739: v736's model trained by plain SGD (no momentum), the lr ramped 0 -> 0.5 over 250K steps, then steered by the
sharpness; drawn as v736 with the training caption changed.
v752: v739 with no text decoder weights (--dec_pool: the last block's output averaged over the 9x9 grid goes
straight to the frozen lm_head; the <NUL> logit masked off), the lr ramped to 2 / lam0 (--sharp_auto, lam0 the
sharpness of the initial weights) over 50K steps, then steered by the sharpness.
v760: v752's model trained on FineWeb-Edu, the lr ramped to 1 / lam0 over 100K steps, then held (--sharp_gain 0);
drawn as v752 with the training caption changed.
v761: v760's blocks on a 7x7 grid, 5 of them with 7 convs each (--convdelta 5 --cd_convs 7), passing one token
vector [256] between blocks instead of the feature map (--cd_vec): each block replicates its input vector over the
grid and returns the grid average of its output; no ctx_cat, the last block's vector straight to the frozen
lm_head; trained as v760.
v765: v761 on a 9x9 grid with 4 blocks of 9 convs each (--context 9 --convdelta 4 --cd_convs 9).
v778: v760's model reading and writing bytes (--tokenizer byte --byte_onehot): the embedding a fixed one-hot
256x256 (the identity) and the lm_head the identity (the 256 features of the grid mean are the byte logits), no
target masking; trained on FineWeb by plain SGD, the lr ramped 0 -> 0.2 over 10K steps, then held.
v791: v778 with 4 blocks of 9 convs (--convdelta 4 --cd_convs 9: every output of a block's convs depends on every
input position of the 9x9 grid) and 21 heads of 24 per position (the same 3,919,104 memory values as v778's 7 x
12), the convs He-initialized (--cd_mix_init he), every base window starting at 1 tick with no penalty on the
windows (--cd_windows 1:1 --tau_pl 0); the lr ramped 0 -> 1.0 over 1M steps, then held.
v802: v791 continued from its step 31,552,208 with each block's head windows pulled toward a log-spaced ladder
1 ... 8,192 ticks (--tau_ladder 0.01 --tau_ladder_range 1:8192) and a smooth ceiling of 65,536 ticks on every
window (--cd_tau_cap 65536: log a - 1/65536).
v803: v802 continued from its step 35,675,344 with the memory's ceiling removed (--cd_tau_cap 0), kept only in
the ladder's view of the windows (--tau_ladder_cap 65536).
v813: v791's blocks on a 7x7 grid, 7 blocks of 7 convs, 16 heads of 24 per position, base windows fixed on a
log-spaced ladder 1 ... 8,192 ticks per block (--cd_windows 1:8192 --cd_fixed_windows), and the forget gate a plain
sigmoid (--cd_gate_sig: alpha = sigmoid(g + c_w), c_w = logit(exp(-1/w))); pane A shrunk to fit, and a third pane
(C, 1920 x 3240 in all) drawing the gate: its dataflow next to the write gate, the old gate, alpha and tau against g,
and the windows measured per block at step 350K against v810.
v820: v813 without the q/k/v conv (--cd_qkv_conv ''): q, k, v straight from the 1x1 convs, no FIFO; the state is the
memories alone (3,161,088 values). No pane C (1920 x 2160); pane B redrawn as the convs, then one memory cell (everything
after the convs is per position): one 1x1 in, fade / look up / correct / read, one 1x1 out."""
import argparse
import re

ap = argparse.ArgumentParser()
ap.add_argument('--model', default='v498', choices=('v498', 'v499', 'v502', 'v505', 'v511', 'v531', 'v533', 'v536', 'v538', 'v540', 'v541', 'v552', 'v564', 'v569', 'v579', 'v583', 'v592', 'v594', 'v597', 'v624', 'v626', 'v646', 'v650', 'v657', 'v662', 'v736', 'v739', 'v752', 'v760', 'v761', 'v765', 'v778', 'v791', 'v802', 'v803', 'v813', 'v820'))
ap.add_argument('--out', default=None)
a = ap.parse_args()
NAME = a.model                            # the title and file name
if a.model == 'v541':
    a.model = 'v540'                      # same model as v540
if a.model in ('v594', 'v597'):
    a.model = 'v592'                      # same model as v592
V820 = a.model == 'v820'                  # v813 without the q/k/v conv (--cd_qkv_conv ''): no FIFO, q, k, v from the 1x1s
if V820:
    a.model = 'v813'
V813 = a.model == 'v813'                  # v791's model on 7x7, 7 blocks x 7 convs, 16 heads, a fixed window ladder, the sigmoid forget gate
if V813:
    a.model = 'v791'
V803 = a.model == 'v803'                  # v802 with the memory's ceiling removed (the ladder keeps its own)
if V803:
    a.model = 'v802'
V802 = a.model == 'v802'                  # v791 continued with a window ladder and a smooth window ceiling
if V802:
    a.model = 'v791'
V791 = a.model == 'v791'                  # v778 with 4 blocks of 9 convs, 21 heads, windows from 1, He init
if V791:
    a.model = 'v778'
V778 = a.model == 'v778'                  # v760's model on bytes: one-hot embedding, identity lm_head
if V778:
    a.model = 'v760'
V765 = a.model == 'v765'                  # v761 on a 9x9 grid, 4 blocks of 9 convs
if V765:
    a.model = 'v761'
V761 = a.model == 'v761'                  # v760 with one vector between 5 blocks of 7 convs, 7x7 grid
if V761:
    a.model = 'v760'
V760 = a.model == 'v760'                  # v752's model, lr ramped to 1 / lam0 then held, FineWeb-Edu
if V760:
    a.model = 'v752'
V752 = a.model == 'v752'                  # v739 with the grid average as the decoder, lr peak 2 / lam0
if V752:
    a.model = 'v739'
V739 = a.model == 'v739'                  # v736's model, plain SGD (lr ramp, then the sharpness controller)
if V739:
    a.model = 'v736'
V736 = a.model == 'v736'                  # v646 + 12 heads x 24, windows 1 … 64 learned, every document reset
if V736:
    a.model = 'v646'
if a.model == 'v662':
    a.model = 'v657'                      # same model as v657 (AdamW, then plain SGD)
V657 = a.model == 'v657'                  # v650 + fixed base windows 1 … 1,024 (x/÷4 band), every document reset
if V657:
    a.model = 'v650'
V650 = a.model == 'v650'                  # v646 + BatchNorm before every ReLU, windows 1 … 256
if V650:
    a.model = 'v646'
V646 = a.model == 'v646'                  # 9x9, 5 convs, q/k/v conv, ReLU decoder tree
QC = V646 and not V820                    # the q/k/v causal depthwise conv and its FIFO (v646 ... v813; not v820)
NOBN = a.model in ('v624', 'v626', 'v646') and not V650   # v592 without BatchNorm (--cd_no_bn)
if NOBN or V650:
    a.model = 'v592'
LMU = a.model == 'v498'                   # Legendre memories + copy
CASC = a.model == 'v502'                  # EMA + residual copy, RMSnorm reads
REGS = LMU or CASC                        # (v499: the ring alone)
CAT = {'v498': ('3×256 + 2048 + 256 + 256 + 5×512', 5888), 'v499': ('3×256 + 2048 + 256 + 256', 3328),
       'v502': ('3×256 + 2048 + 256 + 256 + 2×512', 4352), 'v505': ('', 0), 'v511': ('', 0),
       'v531': ('', 0), 'v533': ('', 0), 'v536': ('', 0), 'v538': ('', 0), 'v540': ('', 0), 'v552': ('', 0), 'v564': ('', 0), 'v569': ('', 0), 'v579': ('', 0), 'v583': ('', 0), 'v592': ('', 0)}[a.model]
EMA1, EMA2 = (16, 64) if a.model == 'v511' else (512, 512)    # two-layer models: each layer's EMA window

W, H = 1920, 1080
out = []
COL = dict(frozen='#e0e0e0', rep='#ce93d8', cat='#90a4ae', lin='#64b5f6', cnn='#81c784', dec='#4dd0e1',
           media='#ffffff', smp='#f48fb1', lmu='#fff176', norm='#bcaaa4', attn='#ffb74d', mel='#fff9c4',
           ink='#212121', soft='#616161', gate='#ff8a65', tconv='#b39ddb')


def esc(s):
    return s.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')


def text(x, y, s, size=12, anchor='middle', weight='normal', fill=COL['ink'], rotate=None):
    tr = f' transform="rotate({rotate} {x} {y})"' if rotate else ''
    out.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" '
               f'fill="{fill}"{tr}>{esc(s)}</text>')


def box(x, y, w, h, fill, lines=(), size=11, hatch=False, rx=3, vertical=False, dash=False):
    st = ' stroke-dasharray="5,3"' if dash else ''
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{COL["ink"]}" '
               f'stroke-width="1.2"{st}/>')
    if hatch:
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="url(#hatch)" opacity="0.5"/>')
    if vertical:
        cx, cy = x + w / 2, y + h / 2
        for i, s in enumerate(lines):
            text(cx + 4 + (i - (len(lines) - 1) / 2) * (size + 2), cy, s, size, rotate=-90,
                 weight='bold' if i == 0 else 'normal')
    else:
        n = len(lines)
        for i, s in enumerate(lines):
            text(x + w / 2, y + h / 2 + 4 + (i - (n - 1) / 2) * (size + 3), s, size if i == 0 else size - 1.5,
                 weight='bold' if i == 0 else 'normal', fill=COL['ink'] if i == 0 else '#424242')


def line(pts, color=COL['ink'], arrow=True, width=1.4, dash=False):
    d = ' '.join(f'{"M" if i == 0 else "L"} {x},{y}' for i, (x, y) in enumerate(pts))
    st = ' stroke-dasharray="5,3"' if dash else ''
    mk = ' marker-end="url(#arr)"' if arrow else ''
    out.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}"{st}{mk}/>')


def dot(x, y):
    out.append(f'<circle cx="{x}" cy="{y}" r="3.2" fill="{COL["ink"]}"/>')


def mux(x, y):
    out.append(f'<path d="M {x},{y - 15} L {x + 34},{y - 9} L {x + 34},{y + 9} L {x},{y + 15} z" fill="#e0e0e0" '
               f'stroke="{COL["ink"]}" stroke-width="1.2"/>')


def flop(x, y, name, size='512×7×7'):
    """A D flip-flop register symbol at (x, y), 64 x 46."""
    out.append(f'<rect x="{x}" y="{y}" width="64" height="46" fill="#ffffff" stroke="{COL["ink"]}" stroke-width="1.3"/>')
    out.append(f'<path d="M {x + 26},{y + 46} L {x + 32},{y + 39} L {x + 38},{y + 46}" fill="none" '
               f'stroke="{COL["ink"]}" stroke-width="1.1"/>')
    text(x + 9, y + 13, 'Q', 10, anchor='start')
    text(x + 55, y + 13, 'D', 10, anchor='end')
    text(x + 32, y + 30, name, 12, weight='bold')
    text(x + 32, y - 5, size, 9.5, fill=COL['soft'])


DEFS = ('<defs><marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
        'orient="auto-start-reverse"><path d="M 0,0 L 10,5 L 0,10 z" fill="#212121"/></marker>'
        '<pattern id="hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
        '<line x1="0" y1="0" x2="0" y2="6" stroke="#757575" stroke-width="1.2"/></pattern></defs>')


def legend(x, y, items, flop_note, w=460):
    """Legend box at (x, y): items [(fill, hatch, label)], then the register symbol and the line styles."""
    h = 48 + 28 * len(items) + 64 + 24
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="#fafafa" stroke="#bdbdbd"/>')
    text(x + 18, y + 26, 'Legend', 14, anchor='start', weight='bold')
    for i, (c, hch, s) in enumerate(items):
        yy = y + 48 + 28 * i
        box(x + 18, yy, 26, 18, c, hatch=hch, rx=2)
        text(x + 56, yy + 13, s, 12, anchor='start')
    yy = y + 48 + 28 * len(items)
    flop(x + 18, yy + 2, '', size='')
    text(x + 94, yy + 22, 'D flip-flop register, clocked every tick', 12, anchor='start')
    text(x + 94, yy + 38, flop_note, 11, anchor='start', fill=COL['soft'])
    yy += 70
    line([(x + 18, yy), (x + 50, yy)])
    text(x + 56, yy + 4, 'data / state path', 12, anchor='start')
    line([(x + 220, yy), (x + 252, yy)], dash=True, color='#757575')
    text(x + 258, yy + 4, 'old state into the update', 12, anchor='start')


def layer_block(x0, y0, name, cat, ins, cy, ema):
    """Pane A: one recurrent layer as a 360 x 390 block at (x0, y0): concat, ctx_cat, 8 convs, linout and
    its two registers fed back (the cascade itself is drawn in pane B). ins: the y of each input entering
    the concat; cy: the main path. -> the output point."""
    out.append(f'<rect x="{x0}" y="{y0}" width="360" height="390" rx="10" fill="#f5f9ff" stroke="{COL["ink"]}" '
               f'stroke-width="1.6"/>')
    text(x0 + 180, y0 - 12, name, 15, weight='bold')
    cx = x0 + 22                                          # concat
    box(cx, y0 + 24, 30, 250, COL['cat'], [f'concat {cat}'], size=10, vertical=True)
    for y in ins:
        line([(x0, y), (cx, y)])
    line([(cx + 30, cy), (x0 + 72, cy)])
    box(x0 + 72, cy - 70, 24, 140, COL['lin'], ['ctx_cat 1×1'], size=10, vertical=True)
    xx = x0 + 112
    line([(x0 + 96, cy), (xx, cy)])
    for k in range(8):
        box(xx, cy - 55, 13, 110, COL['cnn'], rx=2)
        if k < 7:
            line([(xx + 13, cy), (xx + 19, cy)], arrow=False)
        xx += 19
    text(x0 + 187, cy - 64, '8 × conv 3×3+BN+ReLU', 10.5)
    line([(xx - 6, cy), (x0 + 276, cy)])
    box(x0 + 276, cy - 70, 24, 140, COL['lin'], ['linout 3×3'], size=10, vertical=True)
    bx = x0 + 326                                         # output tap
    line([(x0 + 300, cy), (x0 + 360, cy)], arrow=False)
    dot(bx, cy)
    ry = y0 + 300                                         # the two registers
    f1, f2 = x0 + 110, x0 + 210
    dot(bx, ry - 10)
    line([(bx, cy), (bx, ry + 23), (f2 + 66, ry + 23)])
    line([(bx, ry - 10), (f1 + 82, ry - 10), (f1 + 82, ry + 23), (f1 + 66, ry + 23)])
    flop(f1, ry, 'DFF_1', size='')
    flop(f2, ry, 'DFF_2', size='')
    text(f1 + 32, ry + 62, f'EMA {ema}', 10, fill=COL['soft'])
    text(f2 + 32, ry + 62, 'copy', 10, fill=COL['soft'])
    line([(f1, ry + 16), (cx + 10, ry + 16), (cx + 10, y0 + 276)], dash=True, color='#757575')
    line([(f2, ry + 16), (f2 - 14, ry + 16), (f2 - 14, ry + 72), (cx + 20, ry + 72), (cx + 20, y0 + 276)],
         dash=True, color='#757575')
    return x0 + 360, cy


def draw_v505():
    """1920 x 2160: pane A (top, 16:9) the whole tick; pane B (bottom, 16:9) one recurrent layer."""
    W5, H5 = 1920, 2160
    out.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W5}" height="{H5}" viewBox="0 0 {W5} {H5}" '
               f'font-family="Helvetica, Arial, sans-serif">')
    out.append(DEFS)
    out.append(f'<rect width="{W5}" height="{H5}" fill="#ffffff"/>')

    # ── pane A: the whole tick ──────────────────────────────────────────────
    text(30, 38, f'VLA {a.model} — one clock tick (40 ms): two recurrent CNN layers in series', 22, anchor='start',
         weight='bold')
    text(30, 62, 'A · the whole tick.  n_hidden 512 · c_context 384 · 7×7 grid · depth 8 per layer · 3 token '
         'streams · 25 Hz · each layer: EMA + copy (' + (f'EMA {EMA1}' if EMA1 == EMA2 else
         f'EMA {EMA1} in layer 1, {EMA2} in layer 2') + '), RMSnorm reads · reset at each example · 33.2M trainable · '
         'state 4 × 512×7×7 = 100,352 values', 13, anchor='start', fill='#424242')
    ys = (300, 350, 400)
    for y, nm in zip(ys, ('text', 'voice', 'image')):
        mux(40, y)
        line([(74, y), (128, y)])
        text(100, y - 6, nm, 10, fill=COL['soft'])
    box(130, 275, 150, 150, COL['frozen'], ['tok_embed (frozen)', 'pythia-31m 50304×256', 'shared by 3 streams'],
        hatch=True)
    for y in ys:
        line([(280, y), (318, y)])
    box(320, 275, 40, 150, COL['rep'], ['RMS · replicate 1×1→7×7'], size=11, vertical=True)
    text(440, ys[0] - 8, 'token grids 3 × 256×7×7', 10, fill=COL['soft'])
    box(40, 478, 90, 44, COL['media'], ['audio', '16 kHz'])
    line([(130, 500), (158, 500)])
    box(160, 478, 150, 44, COL['mel'], ['log-mel (fixed)', '64 mels · 10 ms hop'])
    line([(310, 500), (328, 500)])
    box(330, 483, 36, 34, COL['norm'], ['RMS'], size=10)
    text(440, 492, 'audio grid 256×7×7', 10, fill=COL['soft'])
    box(40, 560, 90, 44, COL['media'], ['frame', '2 fps'], dash=True)
    line([(130, 582), (158, 582)], dash=True, color='#9e9e9e')
    box(160, 560, 150, 44, COL['frozen'], ['image encoder', '(future)'], hatch=True, dash=True)
    for y in ys:
        line([(360, y), (520, y)], arrow=False)
    line([(366, 500), (520, 500)], arrow=False)

    CY = 430
    o1 = layer_block(520, 250, 'LAYER 1', '3×256 + 256 + 2×512 = 2048', list(ys) + [500], CY, EMA1)
    BX = o1[0] + 40                                       # the o_1 tap
    line([o1, (BX, CY)], arrow=False)
    dot(BX, CY)
    text(BX - 4, CY - 10, 'o₁', 13, anchor='end', weight='bold')
    L2 = 1000
    line([(BX, CY), (L2, CY)], arrow=False)
    o2 = layer_block(L2, 250, 'LAYER 2', '512 + 2×512 = 1536', [CY], CY, EMA2)
    AX = o2[0] + 56                                       # the adder
    line([o2, (AX - 18, CY)])
    text(o2[0] + 22, CY - 10, 'd₂', 13, anchor='start', weight='bold')
    out.append(f'<circle cx="{AX}" cy="{CY}" r="17" fill="#ffffff" stroke="{COL["ink"]}" stroke-width="1.3"/>')
    text(AX, CY + 7, '+', 22, weight='bold')
    line([(BX, CY), (BX, 710), (AX, 710), (AX, CY + 19)])       # o_1 around layer 2
    text((BX + AX) / 2, 728, 'o₁: residual path around layer 2', 11, fill=COL['soft'])
    zx0, zy0, zx1, zy1 = L2 - 16, 222, L2 + 376, 668     # zoom marker
    out.append(f'<rect x="{zx0}" y="{zy0}" width="{zx1 - zx0}" height="{zy1 - zy0}" rx="14" fill="none" '
               f'stroke="#e65100" stroke-width="2" stroke-dasharray="8,5"/>')
    text(zx0 + 8, zy1 + 20, 'one layer, zoomed in: pane B ▼', 12, anchor='start', fill='#e65100', weight='bold')

    OX = AX + 17                                          # decoders, lmhead, sampling
    TX = OX + 40
    text(OX + 6, CY - 10, 'o', 13, anchor='start', weight='bold')
    rows = ((300, 'text_dec', 'THINK'), (CY, 'voc_dec', 'HEAR'), (560, 'img_dec', 'SEE'))
    line([(OX, CY), (TX, CY)], arrow=False)
    dot(TX, CY)
    line([(TX, rows[0][0]), (TX, rows[2][0])], arrow=False)
    DX = TX + 30
    HX = DX + 160
    for y, nm, kind in rows:
        line([(TX, y), (DX, y)])
        text(DX + 62, y - 40, nm, 11, weight='bold')
        xx = DX
        for lab in ('7→5', '5→3', '3→1'):
            box(xx, y - 30, 30, 60, COL['dec'], [lab], size=10, vertical=True)
            if xx < DX + 90:
                line([(xx + 30, y), (xx + 46, y)])
            xx += 46
        line([(xx - 16, y), (HX, y)])
    box(HX, 250, 40, 360, COL['frozen'], ['lmhead 256→50304 (frozen, shared)'], hatch=True, vertical=True)
    SX = HX + 66
    for y, nm, kind in rows:
        line([(HX + 40, y), (SX, y)])
        box(SX, y - 28, 96, 56, COL['smp'], ['softmax', f'sample · {kind}'], size=11)
    for i, (y, nm, kind) in enumerate(rows):            # nested feedback, no crossings
        top = 160 - 16 * i
        xr = SX + 96 + 12 + 12 * i
        xl = 30 - 8 * i
        line([(SX + 96, y), (xr, y), (xr, top), (xl, top), (xl, ys[i]), (40, ys[i])])
    text(1150, 104, 'each stream\'s sample → its next input (training: the dataset\'s)', 11, fill=COL['soft'])

    legend(30, 738, [(COL['frozen'], True, 'frozen: embedding / lmhead (pythia-31m)'),
                     (COL['rep'], False, 'RMS norm (per sample, per position) · replicate'),
                     (COL['cat'], False, 'channel concatenation'),
                     (COL['lin'], False, 'conv 1×1 / 3×3 (linear): ctx_cat, linout'),
                     (COL['cnn'], False, 'conv 3×3 + BatchNorm + ReLU'),
                     (COL['dec'], False, 'decoder convs 3×3, 7→5→3→1 (linear)'),
                     (COL['smp'], False, 'softmax + sample (+ <NUL> logit)')],
           '(every layer\'s, reset to 0 at each example)', w=470)
    for i, s in enumerate(('Only layer 1 sees the inputs: text, voice and image tokens and sound reach layer 2',
                           'only through o₁. Layer 2 adds d₂ to o₁, and the decoders read the sum o.',
                           'Layer 2 started as the identity (linout zero-initialized): it was added at step',
                           '1,127,936 to a trained one-layer model, which it began by computing exactly.')):
        text(560, 820 + 20 * i + (10 if i > 1 else 0), s, 12.5, anchor='start', fill='#424242')

    out.append('<line x1="0" y1="1080" x2="1920" y2="1080" stroke="#9e9e9e" stroke-width="2"/>')

    # ── pane B: one layer ──────────────────────────────────────────────────
    out.append('<g transform="translate(0,1080)">')
    text(30, 46, 'B · one recurrent layer (layers 1 and 2 have the same structure; only their inputs differ)', 22,
         anchor='start', weight='bold')
    text(30, 70, 'its own weights · its own two registers (an EMA over ' + (f'{EMA1} ticks' if EMA1 == EMA2 else
         f'W = {EMA1} ticks in layer 1, {EMA2} in layer 2') + ', then the residual copy) · old '
         'register values read through per-sample RMSnorm · registers reset to 0 at each example', 13,
         anchor='start', fill='#424242')
    CYb, CXb = 400, 560
    box(60, 140, 400, 210, '#f5f9ff', [], rx=8)
    text(80, 166, 'layer 1 inputs', 14, anchor='start', weight='bold')
    for i, s in enumerate(('token grids (text, voice, image): 3 × 256×7×7, RMS',
                           'audio grid (log-mel): 256×7×7, RMS',
                           'image grid (encoder): future')):
        text(80, 194 + 24 * i, s, 12, anchor='start', fill='#9e9e9e' if 'future' in s else COL['ink'])
    text(80, 290, 'concat: 3×256 + 256 + 2×512 = 2048', 12, anchor='start', weight='bold')
    text(80, 312, 'ctx_cat 1×1: 2048 → 384', 12, anchor='start')
    box(60, 390, 400, 130, '#f5f9ff', [], rx=8)
    text(80, 416, 'layer 2 input', 14, anchor='start', weight='bold')
    text(80, 442, 'o₁ (layer 1 output): 512×7×7, RMS', 12, anchor='start')
    text(80, 466, 'concat: 512 + 2×512 = 1536', 12, anchor='start', weight='bold')
    text(80, 488, 'ctx_cat 1×1: 1536 → 384', 12, anchor='start')
    line([(460, 245), (CXb, 245)])
    line([(460, 455), (CXb, 455)])
    box(CXb, 120, 50, 780, COL['cat'], ['concat: the layer\'s inputs + its 2 registers (RMS)'], size=12,
        vertical=True)
    line([(CXb + 50, CYb), (660, CYb)])
    box(660, CYb - 150, 44, 300, COL['lin'], ['ctx_cat 1×1 → 384'], size=12, vertical=True)
    x = 750
    line([(704, CYb), (x, CYb)])
    for k in range(8):
        box(x, CYb - 100, 40, 200, COL['cnn'], [f'{k + 1}'], size=11)
        if k < 7:
            line([(x + 40, CYb), (x + 62, CYb)])
        x += 62
    text(750 + (62 * 8 - 22) / 2, CYb - 116, 'ContextCNN: 8 × (conv 3×3 + BN + ReLU), 384→384', 14, weight='bold')
    text(750 + (62 * 8 - 22) / 2, CYb + 124, '384×7×7 throughout', 11, fill=COL['soft'])
    LX = x
    line([(x - 22, CYb), (LX, CYb)])
    box(LX, CYb - 150, 44, 300, COL['lin'], ['linout 3×3 384→512'], size=12, vertical=True)
    BXb = LX + 200
    line([(LX + 44, CYb), (BXb, CYb)], arrow=False)
    dot(BXb, CYb)
    text(BXb - 8, CYb - 10, 'x = 512×7×7', 11, anchor='end', fill=COL['soft'])
    line([(BXb, CYb), (1880, CYb)])
    box(1560, CYb - 160, 320, 120, '#ffffff', [], rx=8)
    text(1576, CYb - 132, 'the layer\'s output x', 13, anchor='start', weight='bold')
    text(1576, CYb - 108, 'layer 1: o₁, to layer 2 and the adder', 12, anchor='start')
    text(1576, CYb - 86, 'layer 2: d₂, added to o₁ to give o', 12, anchor='start')
    text(1576, CYb - 64, 'o: to the three decoders', 12, anchor='start')

    y0, fx, ex = 600, 1120, 1330                         # the register cascade
    out.append(f'<rect x="800" y="{y0}" width="660" height="270" rx="6" fill="#fffde7" stroke="#9e9e9e" '
               f'stroke-dasharray="6,4"/>')
    text(816, y0 + 22, 'residual cascade (Laplacian pyramid) · 2 × 512×7×7', 13, anchor='start', weight='bold')
    text(816, y0 + 92, 'DFF_1: r ← r + (x − r)/' + (f'{EMA1}' if EMA1 == EMA2 else 'W'), 12, anchor='start')
    if EMA1 == EMA2:
        text(816, y0 + 110, f'EMA, window {EMA1} ticks ({EMA1 / 25:g} s)', 11, anchor='start', fill='#424242')
    else:
        text(816, y0 + 110, f'EMA, W = {EMA1} ticks ({EMA1 / 25:g} s) in layer 1,', 11, anchor='start', fill='#424242')
        text(816, y0 + 126, f'{EMA2} ticks ({EMA2 / 25:g} s) in layer 2', 11, anchor='start', fill='#424242')
    text(816, y0 + 218, 'DFF_2: r ← x − S_1', 12, anchor='start')
    text(816, y0 + 236, 'residual copy (window 1)', 11, anchor='start', fill='#424242')
    f1, f2 = y0 + 44, y0 + 172
    c1y, s2y = f1 + 23, f2 + 23
    out.append(f'<circle cx="{ex}" cy="{c1y}" r="26" fill="{COL["lmu"]}" stroke="{COL["ink"]}" stroke-width="1.2"/>')
    text(ex, c1y - 2, 'EMA', 11, weight='bold')
    text(ex, c1y + 12, f'/{EMA1}' if EMA1 == EMA2 else '/W', 10)
    line([(BXb, CYb), (BXb, s2y)], arrow=False)
    dot(BXb, c1y)
    line([(BXb, c1y), (ex + 28, c1y)])
    line([(ex - 26, c1y), (fx + 66, c1y)])
    flop(fx, f1, 'DFF_1', size='')
    line([(1100, f1 + 16), (1100, f1 + 76), (ex, f1 + 76), (ex, c1y + 28)], dash=True, color='#757575')
    out.append(f'<circle cx="{ex}" cy="{s2y}" r="16" fill="#ffffff" stroke="{COL["ink"]}" stroke-width="1.2"/>')
    text(ex, s2y + 6, '−', 18, weight='bold')
    line([(BXb, s2y), (ex + 18, s2y)])
    dot(1280, c1y)
    line([(1280, c1y), (1280, s2y - 44), (ex, s2y - 44), (ex, s2y - 18)])
    text(1286, s2y - 50, 'S_1', 11, anchor='start', fill=COL['soft'])
    line([(ex - 16, s2y), (fx + 66, s2y)])
    flop(fx, f2, 'DFF_2', size='')
    for qy, d in ((f1 + 16, 1100), (f2 + 16, None)):      # Q -> RMS -> concat
        line([(fx, qy), (702, qy)])
        if d:
            dot(d, qy)
        box(664, qy - 13, 36, 26, COL['rep'], ['RMS'], size=9.5)
        line([(664, qy), (CXb + 52, qy)])
    text(700, f1 - 2, 'old registers (t−1)', 10.5, fill=COL['soft'])

    legend(30, 600, [(COL['rep'], False, 'RMS norm (per sample, per position)'),
                     (COL['cat'], False, 'channel concatenation'),
                     (COL['lin'], False, 'conv 1×1 / 3×3 (linear)'),
                     (COL['cnn'], False, 'conv 3×3 + BatchNorm + ReLU'),
                     (COL['lmu'], False, f'EMA r ← r + (x − r)/W, W = {EMA1} ticks' if EMA1 == EMA2 else
                      f'EMA r ← r + (x − r)/W, W = {EMA1} (layer 1) / {EMA2} (layer 2)'),
                     ('#ffffff', False, '(−) subtractor: x minus the EMA as just written')],
           '(reset to 0 at each example)', w=470)
    out.append('</g>')
    out.append('</svg>')
    open(a.out or f'docs/figures/vla_{NAME}.svg', 'w').write('\n'.join(out))


def draw_v531():
    """1920 x 1080: one recurrent layer, its EMA register written at a learned rate (the write gate)."""
    out.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
               f'font-family="Helvetica, Arial, sans-serif">')
    out.append(DEFS)
    out.append(f'<rect width="{W}" height="{H}" fill="#ffffff"/>')
    text(30, 38, f'VLA {a.model} — one clock tick (40 ms): one recurrent CNN layer, its EMA register written through a '
         'learned gate', 22, anchor='start', weight='bold')
    text(30, 62, 'n_hidden 512 · c_context 384 · 7×7 grid · depth 8 · 3 token streams · 25 Hz · EMA (16 ticks to '
         'start) + copy, RMSnorm reads · reset at each example · 20.5M trainable · state 2 × 512×7×7 = 50,176 values',
         13, anchor='start', fill='#424242')
    CY = 330
    ys = (215, 265, 315)                                  # inputs
    for y, nm in zip(ys, ('text', 'voice', 'image')):
        mux(40, y)
        line([(74, y), (128, y)])
        text(100, y - 6, nm, 10, fill=COL['soft'])
    box(130, 190, 150, 150, COL['frozen'], ['tok_embed (frozen)', 'pythia-31m 50304×256', 'shared by 3 streams'],
        hatch=True)
    for y in ys:
        line([(280, y), (318, y)])
    box(320, 190, 40, 150, COL['rep'], ['RMS · replicate 1×1→7×7'], size=11, vertical=True)
    text(430, ys[0] - 8, 'token grids 3 × 256×7×7', 10, fill=COL['soft'])
    box(40, 400, 90, 44, COL['media'], ['audio', '16 kHz'])
    line([(130, 422), (158, 422)])
    box(160, 400, 150, 44, COL['mel'], ['log-mel (fixed)', '64 mels · 10 ms hop'])
    line([(310, 422), (328, 422)])
    box(330, 405, 36, 34, COL['norm'], ['RMS'], size=10)
    text(430, 414, 'audio grid 256×7×7', 10, fill=COL['soft'])
    box(40, 480, 90, 44, COL['media'], ['frame', '2 fps'], dash=True)
    line([(130, 502), (158, 502)], dash=True, color='#9e9e9e')
    box(160, 480, 150, 44, COL['frozen'], ['image encoder', '(future)'], hatch=True, dash=True)

    CX, CW = 500, 48                                      # concat, ctx_cat, ContextCNN, linout
    box(CX, 150, CW, 740, COL['cat'], ['concat  3×256 + 256 + 2×512 = 2048'], size=12, vertical=True)
    for y in ys:
        line([(360, y), (CX, y)])
    line([(366, 422), (CX, 422)])
    line([(CX + CW, CY), (578, CY)])
    box(580, CY - 120, 40, 240, COL['lin'], ['ctx_cat 1×1 2048→384'], vertical=True)
    x = 660
    line([(620, CY), (x, CY)])
    for k in range(8):
        box(x, CY - 90, 36, 180, COL['cnn'])
        if k < 7:
            line([(x + 36, CY), (x + 58, CY)])
        x += 58
    text(660 + (58 * 8 - 22) / 2, CY - 104, 'ContextCNN: 8 × (conv 3×3 + BN + ReLU), 384→384', 13, weight='bold')
    text(660 + (58 * 8 - 22) / 2, CY + 112, '384×7×7 throughout', 11, fill=COL['soft'])
    HT = x + 4                                            # the working state h, tapped for the gate
    LX = HT + 40
    line([(x - 22, CY), (LX, CY)])
    dot(HT, CY)
    text(HT, CY - 10, 'h', 13, weight='bold')
    box(LX, CY - 120, 40, 240, COL['lin'], ['linout 3×3 384→512'], vertical=True)
    BX = LX + 110                                         # the output bus
    line([(LX + 40, CY), (BX, CY)], arrow=False)
    dot(BX, CY)
    text(BX - 8, CY - 8, 'x = 512×7×7', 10, anchor='end', fill=COL['soft'])

    DX = BX + 70                                          # decoders, lmhead, sampling
    rows = ((200, 'text_dec', 'THINK'), (CY, 'voc_dec', 'HEAR'), (460, 'img_dec', 'SEE'))
    line([(BX, rows[0][0]), (BX, rows[2][0])], arrow=False)
    HX = DX + 220
    for y, nm, kind in rows:
        line([(BX, y), (DX, y)])
        text(DX + 80, y - 42, nm, 12, weight='bold')
        xx = DX
        for lab in ('3×3 7→5', '3×3 5→3', '3×3 3→1'):
            box(xx, y - 32, 34, 64, COL['dec'], [lab], size=10, vertical=True)
            if xx < DX + 120:
                line([(xx + 34, y), (xx + 60, y)])
            xx += 60
        line([(xx - 26, y), (HX, y)])
    box(HX, 150, 44, 360, COL['frozen'], ['lmhead 256→50304 (frozen, shared)'], hatch=True, vertical=True)
    SX = HX + 90
    for y, nm, kind in rows:
        line([(HX + 44, y), (SX, y)])
        box(SX, y - 28, 104, 56, COL['smp'], ['softmax', f'sample · {kind}'])
    for i, (y, nm, kind) in enumerate(rows):            # each stream's sample is its next input
        top = 120 - 13 * i
        xr = SX + 104 + 18 + 16 * i
        xl = 34 - 7 * i
        line([(SX + 104, y), (xr, y), (xr, top), (xl, top), (xl, ys[i]), (40, ys[i])])
    text(SX - 300, 88, 'each stream\'s sample → its next input (training: the dataset\'s)', 11, fill=COL['soft'])

    y0 = 620                                              # the register cascade, written through the gate
    out.append(f'<rect x="640" y="{y0}" width="{BX + 40 - 640}" height="270" rx="6" fill="#fffde7" '
               f'stroke="#9e9e9e" stroke-dasharray="6,4"/>')
    text(656, y0 + 22, 'residual cascade (Laplacian pyramid) · 2 × 512×7×7', 13, anchor='start', weight='bold')
    text(656, y0 + 92, 'DFF_1: r ← r + a ⊙ (x − r)', 12, anchor='start')
    text(656, y0 + 110, 'an EMA at a learned rate a', 11, anchor='start', fill='#424242')
    text(656, y0 + 126, 'per channel and position', 11, anchor='start', fill='#424242')
    text(656, y0 + 218, 'DFF_2: r ← x − S_1', 12, anchor='start')
    text(656, y0 + 236, 'residual copy (window 1)', 11, anchor='start', fill='#424242')
    fx, ex = 900, HT
    f1, f2 = y0 + 50, y0 + 172
    c1y, s2y = f1 + 23, f2 + 23
    gy = 470                                              # the write gate: a = sigmoid(wgate(h))
    line([(HT, CY), (HT, gy)])
    box(HT - 62, gy, 124, 58, COL['gate'], ['write gate', 'wgate 1×1 384→512', 'σ'], size=11)
    line([(HT, gy + 58), (HT, c1y - 28)])
    text(HT + 8, gy + 84, 'a = 512×7×7 rate', 10.5, anchor='start', fill=COL['soft'])
    text(HT + 8, gy + 98, '(starts at 1/16)', 10.5, anchor='start', fill=COL['soft'])
    out.append(f'<circle cx="{ex}" cy="{c1y}" r="26" fill="{COL["lmu"]}" stroke="{COL["ink"]}" stroke-width="1.2"/>')
    text(ex, c1y - 2, 'EMA', 11, weight='bold')
    text(ex, c1y + 12, '× a', 10)
    line([(BX, CY), (BX, s2y)], arrow=False)
    dot(BX, c1y)
    line([(BX, c1y), (ex + 28, c1y)])
    line([(ex - 26, c1y), (fx + 66, c1y)])
    flop(fx, f1, 'DFF_1', size='')
    line([(880, f1 + 16), (880, f1 + 76), (ex, f1 + 76), (ex, c1y + 28)], dash=True, color='#757575')
    out.append(f'<circle cx="{ex}" cy="{s2y}" r="16" fill="#ffffff" stroke="{COL["ink"]}" stroke-width="1.2"/>')
    text(ex, s2y + 6, '−', 18, weight='bold')
    line([(BX, s2y), (ex + 18, s2y)])
    sx = (fx + 66 + ex - 26) / 2
    dot(sx, c1y)
    line([(sx, c1y), (sx, s2y - 40), (ex, s2y - 40), (ex, s2y - 18)])
    text(sx + 6, s2y - 46, 'S_1', 11, anchor='start', fill=COL['soft'])
    line([(ex - 16, s2y), (fx + 66, s2y)])
    flop(fx, f2, 'DFF_2', size='')
    for qy, d in ((f1 + 16, 880), (f2 + 16, None)):      # Q -> RMS -> concat
        line([(fx, qy), (628, qy)])
        if d:
            dot(d, qy)
        box(590, qy - 13, 36, 26, COL['rep'], ['RMS'], size=9.5)
        line([(590, qy), (CX + CW + 2, qy)])
    text(780, f1 - 4, 'old registers (t−1)', 10.5, fill=COL['soft'])

    nx, ny = BX + 70, 620                                 # notes
    out.append(f'<rect x="{nx}" y="{ny}" width="{1890 - nx}" height="270" rx="8" fill="#fafafa" stroke="#bdbdbd"/>')
    text(nx + 18, ny + 28, 'the write gate', 14, anchor='start', weight='bold')
    for i, s in enumerate(('A 1×1 conv on the working state h sets DFF_1\'s write rate for each of',
                           'its 512 channels at each of the 49 positions, every tick. It starts at',
                           'the fixed rate 1/16 (weights 0, bias −log 15): the model it was added to.',
                           'The copy register needs no rate; it holds whatever the EMA did not.',
                           '',
                           {'v531': 'Trained: SGD, lr 0.01, momentum 0.5 · BPTT 64 ticks · the gate at 100× lr.',
                            'v533': 'Trained: SGD, lr 0.001, Nesterov momentum 0.95 · BPTT 64 ticks · gate at 100× lr.'
                            }[a.model],
                           'One layer: v522\'s second layer dropped (it never used its registers).')):
        text(nx + 18, ny + 56 + 22 * i, s, 12, anchor='start', fill='#424242')

    legend(30, 590, [(COL['frozen'], True, 'frozen: embedding / lmhead (pythia-31m)'),
                     (COL['rep'], False, 'RMS norm (per sample, per position) · replicate'),
                     (COL['cat'], False, 'channel concatenation'),
                     (COL['lin'], False, 'conv 1×1 / 3×3 (linear): ctx_cat, linout'),
                     (COL['cnn'], False, 'conv 3×3 + BatchNorm + ReLU'),
                     (COL['gate'], False, 'write gate: conv 1×1 + sigmoid → rate a'),
                     (COL['lmu'], False, 'EMA r ← r + a ⊙ (x − r)'),
                     ('#ffffff', False, '(−) subtractor: x minus the EMA as just written'),
                     (COL['dec'], False, 'decoder convs 3×3, 7→5→3→1 (linear)'),
                     (COL['smp'], False, 'softmax + sample (+ <NUL> logit)')],
           '(reset to 0 at each example)', w=440)
    out.append('</svg>')
    open(a.out or f'docs/figures/vla_{NAME}.svg', 'w').write('\n'.join(out))


if a.model in ('v505', 'v511'):
    draw_v505()
    raise SystemExit(0)
def draw_v536():
    """1920 x 2160: pane A (top) the whole model, pane B (bottom) one block."""
    W5, H5 = 1920, 2160
    out.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W5}" height="{H5}" viewBox="0 0 {W5} {H5}" '
               f'font-family="Helvetica, Arial, sans-serif">')
    out.append(DEFS)
    out.append(f'<rect width="{W5}" height="{H5}" fill="#ffffff"/>')

    # ── pane A: the whole model ─────────────────────────────────────────────
    V8 = a.model in ('v538', 'v540', 'v552')   # --grid_hist 8 (learned ring input)
    NC = 3 if a.model in ('v540', 'v552') else 2   # --cd_convs: conv 3x3 + BN + ReLU layers per block
    NF = a.model == 'v552'                # no FIFO, beta in (0, 2), banded windows, every document reset
    DF = a.model == 'v569'                # the memory first, then the convs; 7 blocks at 256 channels
    R9 = a.model in ('v579', 'v583')      # rings input, no ctx_cat / G, P / linout, the only add around the memory
    MO = a.model == 'v583'                # a 1x1 conv after the convs, windows 16 … 16,384, never reset
    V2 = a.model == 'v592'                # the replicated token through ctx_cat, 3 convs + 1x1 with a skip, never reset
    NT = a.model in ('v564', 'v569', 'v579', 'v583', 'v592')   # no time conv at all, blocks of 7 convs, every document reset
    if NT:
        NC = (5 if V646 else 3) if V2 else 7
    if V761:
        NC = 9 if V765 else 7
    NB = (4 if V765 else 5) if V761 else 7 if DF or R9 or V2 else 3 if NT else 6   # --convdelta: blocks
    if V791:
        NB, NC = (7, 7) if V813 else (4, 9)
    CC = 256 if DF or R9 or V2 else 384   # --c_context
    text(30, 38, f'VLA {NAME} — one clock tick (40 ms): a ConvDelta language model, {NB} blocks of per-tick convs, '
         'each followed by a gated delta-rule memory per grid position' if R9 else
         f'VLA {NAME} — one clock tick (40 ms): a ConvDelta language model, {NB} blocks of residual per-tick convs, '
         'each followed by a gated delta-rule memory per grid position' if V2 else
         f'VLA {NAME} — one clock tick (40 ms): a ConvDelta language model, {NB} residual blocks of '
         'per-tick convs, each with a gated delta-rule memory per grid position', 22, anchor='start', weight='bold')
    text(30, 62, f'A · the whole model.  --lm: text only · C {CC} · 7×7 grid · {NB} blocks · H 6 heads × d 32 per position '
         '· 25 Hz · ' + ('25.09M trainable · fixed state 4,463,424 values · input: this token, copied to every grid position '
                         '· trained 256 ticks at a time, the state never reset · AdamW, no weight decay' if V646 else
                         '16.09M trainable · fixed state 2,107,392 values · input: this token, copied to every grid position '
                         '· trained 256 ticks at a time, the state never reset' if V2 else
                         '32.55M trainable · fixed state 2,107,441 values · input: the last 4 tokens on fixed rings '
                         '· trained 256 ticks at a time, the state never reset' if MO else
                         '32.09M trainable · fixed state 2,107,441 values · input: the last 4 tokens on fixed rings '
                         '· trained 256 ticks at a time, every document reset' if R9 else
                         '33.95M trainable · fixed state 2,107,392 values · input: this token, copied to every grid position '
                         '· trained 256 ticks at a time, every document reset' if DF else
                         '33.05M trainable · fixed state 903,168 values · input: this token, copied to every grid position '
                         '· trained 256 ticks at a time, every document reset' if NT else
                         '29.98M trainable · fixed state 1,806,385 values · input: the last 8 tokens on a learned map '
                         '· trained 256 ticks at a time, every document reset' if NF else
                         ('29.97M' if NC == 3 else '22.01M') + ' trainable · fixed state 2,145,073 values · input: the last 8 tokens on a learned map '
                         '· trained 256 ticks at a time, half the documents unreset' if V8 else
                         '21.97M trainable · fixed state 2,145,024 values · trained a 256-tick window at a time'), 13,
         anchor='start', fill='#424242')
    CY = 400
    mux(40, CY)
    if V8:                                # the last 8 tokens, each embedded, mixed onto the grid by a[j, p]
        line([(74, CY), (82, CY), (82, CY - 84), (92, CY - 84)])     # the new token enters at t
        text(57, CY - 20, 'text', 10, fill=COL['soft'])
        for j in range(8):
            yy = CY - 96 + 24 * j
            out.append(f'<rect x="92" y="{yy}" width="44" height="24" fill="#ffffff" stroke="{COL["ink"]}" '
                       f'stroke-width="1.1"/>')
            text(114, yy + 16, 't' if j == 0 else f't−{j}', 10.5)
        text(114, CY - 104, 'last 8 tokens', 10, fill=COL['soft'])
        text(114, CY + 112, 'shift down a slot', 9.5, fill=COL['soft'])
        text(114, CY + 124, 'each tick (in the state)', 9.5, fill=COL['soft'])
        line([(136, CY), (150, CY)])
        box(150, CY - 75, 92, 150, COL['frozen'], ['tok_embed', '(frozen)', 'each token'], size=11, hatch=True)
        line([(242, CY), (254, CY)])
        box(254, CY - 60, 26, 120, COL['rep'], ['RMS'], size=10, vertical=True)
        line([(280, CY), (292, CY)])
        box(292, CY - 75, 34, 150, COL['lin'], ['ctx_cat 1×1 256→384'], size=10, vertical=True)
        line([(326, CY), (344, CY)])
        text(309, CY + 90, '8 × 384', 9.5, fill=COL['soft'])
        cs, gx, gy = 14, 346, CY - 49                     # the map's starting rings, as a 7x7 icon
        shade = ['#1a237e', '#3949ab', '#7986cb', '#c5cae9']
        for r_ in range(7):
            for c_ in range(7):
                k = 3 - max(abs(r_ - 3), abs(c_ - 3))
                out.append(f'<rect x="{gx + c_ * cs}" y="{gy + r_ * cs}" width="{cs}" height="{cs}" '
                           f'fill="{shade[k]}" stroke="#ffffff" stroke-width="0.6"/>')
        text(gx + 49, gy - 26, 'learned map a[j, p]', 11, weight='bold')
        text(gx + 49, gy - 12, '8 × 7×7, mixes the tokens', 9.5, fill=COL['soft'])
        text(gx + 49, gy + 114, 'start: rings, outer t', 9.5, fill=COL['soft'])
        text(gx + 49, gy + 127, '… centre t−3', 9.5, fill=COL['soft'])
        line([(gx + 98, CY), (480, CY)])
    elif R9:                              # the last 4 tokens, each embedded, on fixed concentric rings
        line([(74, CY), (82, CY), (82, CY - 36), (92, CY - 36)])     # the new token enters at t
        text(57, CY - 20, 'text', 10, fill=COL['soft'])
        for j in range(4):
            yy = CY - 48 + 24 * j
            out.append(f'<rect x="92" y="{yy}" width="44" height="24" fill="#ffffff" stroke="{COL["ink"]}" '
                       f'stroke-width="1.1"/>')
            text(114, yy + 16, 't' if j == 0 else f't−{j}', 10.5)
        text(114, CY - 56, 'last 4 tokens', 10, fill=COL['soft'])
        text(114, CY + 92, 'shift down a slot', 9.5, fill=COL['soft'])
        text(114, CY + 104, 'each tick (in the state)', 9.5, fill=COL['soft'])
        line([(136, CY), (150, CY)])
        box(150, CY - 75, 92, 150, COL['frozen'], ['tok_embed', '(frozen)', 'each token'], size=11, hatch=True)
        line([(242, CY), (254, CY)])
        box(254, CY - 60, 26, 120, COL['rep'], ['RMS'], size=10, vertical=True)
        line([(280, CY), (300, CY)])
        text(267, CY + 90, '4 × 256', 9.5, fill=COL['soft'])
        cs, gx, gy = 14, 302, CY - 49                     # the fixed rings, as a 7x7 icon
        shade = ['#1a237e', '#3949ab', '#7986cb', '#c5cae9']
        for r_ in range(7):
            for c_ in range(7):
                k = 3 - max(abs(r_ - 3), abs(c_ - 3))
                out.append(f'<rect x="{gx + c_ * cs}" y="{gy + r_ * cs}" width="{cs}" height="{cs}" '
                           f'fill="{shade[k]}" stroke="#ffffff" stroke-width="0.6"/>')
        text(gx + 49, gy - 26, 'fixed rings', 11, weight='bold')
        text(gx + 49, gy - 12, 'one token per ring', 9.5, fill=COL['soft'])
        text(gx + 49, gy + 114, 'outer ring t, then t−1,', 9.5, fill=COL['soft'])
        text(gx + 49, gy + 127, 't−2 · centre t−3', 9.5, fill=COL['soft'])
        text(gx + 49, gy + 146, '256×7×7', 10, fill=COL['soft'])
    else:
        line([(74, CY), (128, CY)])
        text(100, CY - 6, 'text', 10, fill=COL['soft'])
        box(130, CY - 75, 150, 150, COL['frozen'], ['tok_embed (frozen)', 'pythia-31m 50304×256'], hatch=True)
        line([(280, CY), (318, CY)])
        if V761:                          # --cd_vec: the token vector straight to block 1
            box(320, CY - 75, 40, 150, COL['rep'], ['RMS'], size=11, vertical=True)
            text(380, CY - 8, '256', 10, fill=COL['soft'])
            line([(360, CY), (400, CY)])
        else:
            box(320, CY - 75, 40, 150, COL['rep'], ['RMS · replicate 1×1→7×7'], size=11, vertical=True)
            text(385, CY + 18, '256×7×7', 10, fill=COL['soft'])
        PX = 410
        if not V761:
            line([(360, CY), (PX, CY)])
            box(PX, CY - 120, 40, 240, COL['lin'], [f'ctx_cat 1×1 256 → {CC}'], size=11, vertical=True)
            line([(PX + 40, CY), (470 if V2 else 480, CY)])
    if R9:
        x0 = 440
        line([(400, CY), (x0, CY)])
    elif V2:                              # no G, P: ctx_cat straight into the blocks
        x0 = 400 if V761 else 470
    else:
        box(480, CY - 120, 44, 240, COL['gate'], ['per position: × G + P'], size=11, vertical=True)
        x0 = 560
        line([(524, CY), (x0, CY)])
    BW, GAP = (96, 8) if DF else (196 + 11 * (NC - 7), 24) if V761 else (134 + ((11 * (NC - 5) + 12) if V2 and NC > 5 else 0), 12) if R9 or V2 else (220, 20) if NT else (100, 20)
    for i in range(NB):                                   # the blocks
        bx = x0 + i * (BW + GAP)
        if V761:                                          # copy, 7 convs + 1x1 with a skip, memory, grid mean
            out.append(f'<rect x="{bx}" y="{CY - 140}" width="{BW}" height="280" rx="8" fill="#f5f9ff" '
                       f'stroke="{COL["ink"]}" stroke-width="1.4"/>')
            text(bx + BW / 2, CY - 150, f'block {i + 1}', 12, weight='bold')
            box(bx + 6, CY - 50, 12, 100, COL['rep'], rx=1)            # the vector copied over the grid
            text(bx + 12, CY - 58, 'copy', 9, fill=COL['soft'])
            line([(bx + 18, CY), (bx + 30, CY)], arrow=False)
            dot(bx + 26, CY)
            for j in range(NC):
                box(bx + 30 + 11 * j, CY - 50, 8, 100, COL['cnn'], rx=1)
            d = 11 * (NC - 7)                             # the extra convs push the rest right
            box(bx + 30 + 11 * NC, CY - 50, 7, 100, COL['lin'], rx=1)
            line([(bx + 37 + 11 * NC, CY), (bx + d + 120, CY)])
            out.append(f'<circle cx="{bx + d + 128}" cy="{CY}" r="8" fill="#ffffff" stroke="{COL["ink"]}" '
                       f'stroke-width="1.2"/>')
            text(bx + d + 128, CY + 4, '+', 12, weight='bold')
            line([(bx + 26, CY), (bx + 26, CY - 68), (bx + d + 128, CY - 68), (bx + d + 128, CY - 10)])
            line([(bx + d + 136, CY), (bx + d + 146, CY)])
            out.append(f'<circle cx="{bx + d + 157}" cy="{CY}" r="11" fill="{COL["lmu"]}" stroke="{COL["ink"]}" '
                       f'stroke-width="1.2"/>')
            text(bx + d + 157, CY + 4, 'Δ', 11, weight='bold')
            out.append(f'<rect x="{bx + d + 142}" y="{CY + 62}" width="30" height="26" fill="#ffffff" '
                       f'stroke="{COL["ink"]}" stroke-width="1.2"/>')
            text(bx + d + 157, CY + 80, 'S', 11, weight='bold')
            line([(bx + d + 154, CY + 11), (bx + d + 154, CY + 62)])
            line([(bx + d + 161, CY + 62), (bx + d + 161, CY + 13)], dash=True, color='#757575')
            line([(bx + d + 168, CY), (bx + d + 176, CY)])
            box(bx + d + 176, CY - 50, 12, 100, COL['dec'], rx=1)          # the grid mean back to a vector
            text(bx + d + 182, CY - 58, 'mean', 9, fill=COL['soft'])
            line([(bx + d + 188, CY), (bx + BW + GAP, CY)])
            if i < NB - 1:
                text(bx + BW + GAP / 2, CY + 16, '256', 9, fill=COL['soft'])
            text(bx + 70 + d // 2, CY + 72, f'{NC} × conv, 1×1', 9.5, fill=COL['soft'])
            text(bx + BW / 2, CY + 118, '49×12×24×24', 9, fill=COL['soft'])
            continue
        if V2:                                            # 3 convs and a 1x1 with a skip, then the memory and its add
            out.append(f'<rect x="{bx}" y="{CY - 140}" width="{BW}" height="280" rx="8" fill="#f5f9ff" '
                       f'stroke="{COL["ink"]}" stroke-width="1.4"/>')
            text(bx + BW / 2, CY - 150, f'block {i + 1}', 12, weight='bold')
            line([(bx, CY), (bx + 12, CY)], arrow=False)
            dot(bx + 8, CY)
            sp_, cw_ = (11, 8) if NC > 3 else (14, 10)
            d = sp_ * (NC - 5) + 12 if NC > 5 else 0      # more than 5 convs push the add, Δ and S right (with a gap after the 1x1)
            for j in range(NC):
                box(bx + 12 + sp_ * j, CY - 50, cw_, 100, COL['cnn'], rx=1)
            box(bx + 12 + sp_ * NC, CY - 50, 7 if NC > 3 else 8, 100, COL['lin'], rx=1)
            if bx + 20 + sp_ * NC < bx + d + 74:
                line([(bx + 20 + sp_ * NC, CY), (bx + d + 74, CY)])
            out.append(f'<circle cx="{bx + d + 82}" cy="{CY}" r="8" fill="#ffffff" stroke="{COL["ink"]}" '
                       f'stroke-width="1.2"/>')
            text(bx + d + 82, CY + 4, '+', 12, weight='bold')
            line([(bx + 8, CY), (bx + 8, CY - 68), (bx + d + 82, CY - 68), (bx + d + 82, CY - 10)])
            line([(bx + d + 90, CY), (bx + d + 100, CY)])
            out.append(f'<circle cx="{bx + d + 111}" cy="{CY}" r="11" fill="{COL["lmu"]}" stroke="{COL["ink"]}" '
                       f'stroke-width="1.2"/>')
            text(bx + d + 111, CY + 4, 'Δ', 11, weight='bold')
            line([(bx + d + 122, CY), (bx + BW + GAP, CY)])
            out.append(f'<rect x="{bx + d + 96}" y="{CY + 62}" width="30" height="26" fill="#ffffff" '
                       f'stroke="{COL["ink"]}" stroke-width="1.2"/>')
            text(bx + d + 111, CY + 80, 'S', 11, weight='bold')
            line([(bx + d + 108, CY + 11), (bx + d + 108, CY + 62)])
            line([(bx + d + 115, CY + 62), (bx + d + 115, CY + 13)], dash=True, color='#757575')
            if NC > 5:                                    # spell it out: NC conv 3x3 + ReLU, then the one 1x1
                cxm = bx + 12 + (sp_ * NC + 7) / 2
                text(cxm, CY + 68, f'{NC} × (conv 3×3 + ReLU)', 9.5, fill=COL['soft'])
                text(cxm, CY + 81, 'then 1 × conv 1×1', 9.5, fill=COL['soft'])
            else:
                text(bx + 40 + d // 2, CY + 72, f'{NC} × conv, 1×1', 9.5, fill=COL['soft'])
            text(bx + BW / 2, CY + 118, '49×6×32×32', 9, fill=COL['soft'])
            continue
        if R9:                                            # 7 convs, then the memory and its add
            out.append(f'<rect x="{bx}" y="{CY - 140}" width="{BW}" height="280" rx="8" fill="#f5f9ff" '
                       f'stroke="{COL["ink"]}" stroke-width="1.4"/>')
            text(bx + BW / 2, CY - 150, f'block {i + 1}', 12, weight='bold')
            line([(bx, CY), (bx + 8, CY)], arrow=False)
            st_ = 10 if MO else 11
            for j in range(NC):
                box(bx + 8 + st_ * j, CY - 50, 7, 100, COL['cnn'], rx=1)
            if MO:                                        # the 1x1 after the convs
                box(bx + 8 + st_ * NC + 2, CY - 50, 7, 100, COL['lin'], rx=1)
            line([(bx + 8 + st_ * NC + (6 if MO else -4), CY), (bx + 100, CY)])
            out.append(f'<circle cx="{bx + 111}" cy="{CY}" r="11" fill="{COL["lmu"]}" stroke="{COL["ink"]}" '
                       f'stroke-width="1.2"/>')
            text(bx + 111, CY + 4, 'Δ', 11, weight='bold')
            line([(bx + 122, CY), (bx + BW + GAP, CY)])
            out.append(f'<rect x="{bx + 96}" y="{CY + 62}" width="30" height="26" fill="#ffffff" '
                       f'stroke="{COL["ink"]}" stroke-width="1.2"/>')
            text(bx + 111, CY + 80, 'S', 11, weight='bold')
            line([(bx + 108, CY + 11), (bx + 108, CY + 62)])
            line([(bx + 115, CY + 62), (bx + 115, CY + 13)], dash=True, color='#757575')
            text(bx + 46, CY + 72, f'{NC} × conv, 1×1' if MO else f'{NC} × conv', 9.5, fill=COL['soft'])
            text(bx + BW / 2, CY + 118, '49×6×32×32', 9, fill=COL['soft'])
            continue
        if DF:                                            # the memory, then 7 convs
            out.append(f'<rect x="{bx}" y="{CY - 140}" width="{BW}" height="280" rx="8" fill="#f5f9ff" '
                       f'stroke="{COL["ink"]}" stroke-width="1.4"/>')
            text(bx + BW / 2, CY - 150, f'block {i + 1}', 12, weight='bold')
            line([(bx, CY), (bx + 9, CY)])
            out.append(f'<circle cx="{bx + 20}" cy="{CY}" r="11" fill="{COL["lmu"]}" stroke="{COL["ink"]}" '
                       f'stroke-width="1.2"/>')
            text(bx + 20, CY + 4, 'Δ', 11, weight='bold')
            out.append(f'<rect x="{bx + 5}" y="{CY + 62}" width="30" height="26" fill="#ffffff" '
                       f'stroke="{COL["ink"]}" stroke-width="1.2"/>')
            text(bx + 20, CY + 80, 'S', 11, weight='bold')
            line([(bx + 17, CY + 11), (bx + 17, CY + 62)])
            line([(bx + 24, CY + 62), (bx + 24, CY + 13)], dash=True, color='#757575')
            line([(bx + 31, CY), (bx + 40, CY)], arrow=False)
            for j in range(NC):
                cx_ = bx + 40 + 8 * j
                box(cx_, CY - 50, 6, 100, COL['cnn'], rx=1)
            line([(bx + 40 + 8 * NC - 2, CY), (bx + BW + GAP, CY)])
            text(bx + 66, CY + 72, f'{NC} × conv', 9.5, fill=COL['soft'])
            text(bx + BW / 2, CY + 118, '49×6×32×32', 9, fill=COL['soft'])
            continue
        if NT:                                            # 7 convs, then the memory; no time conv
            out.append(f'<rect x="{bx}" y="{CY - 140}" width="{BW}" height="280" rx="8" fill="#f5f9ff" '
                       f'stroke="{COL["ink"]}" stroke-width="1.4"/>')
            text(bx + BW / 2, CY - 150, f'block {i + 1}', 12, weight='bold')
            for j in range(NC):
                cx_ = bx + 10 + 20 * j
                line([(bx if not j else cx_ - 8, CY), (cx_, CY)], arrow=False)
                box(cx_, CY - 50, 12, 100, COL['cnn'], rx=2)
            line([(bx + 10 + 20 * NC - 8, CY), (bx + BW - 56, CY)])
            DXc = bx + BW - 42
            out.append(f'<circle cx="{DXc}" cy="{CY}" r="13" fill="{COL["lmu"]}" stroke="{COL["ink"]}" '
                       f'stroke-width="1.2"/>')
            text(DXc, CY + 4, 'Δ', 12, weight='bold')
            line([(DXc + 13, CY), (bx + BW + GAP, CY)])
            out.append(f'<rect x="{DXc - 20}" y="{CY + 62}" width="40" height="30" fill="#ffffff" '
                       f'stroke="{COL["ink"]}" stroke-width="1.2"/>')
            text(DXc, CY + 82, 'S', 12, weight='bold')
            line([(DXc - 4, CY + 13), (DXc - 4, CY + 62)])
            line([(DXc + 6, CY + 62), (DXc + 6, CY + 15)], dash=True, color='#757575')
            text(bx + 80, CY + 72, f'{NC} × conv 3×3', 10, fill=COL['soft'])
            text(DXc, CY + 118, '49×6×32×32', 9.5, fill=COL['soft'])
            continue
        out.append(f'<rect x="{bx}" y="{CY - 140}" width="{BW}" height="280" rx="8" fill="#f5f9ff" '
                   f'stroke="{COL["ink"]}" stroke-width="1.4"/>')
        text(bx + BW / 2, CY - 150, f'block {i + 1}', 12, weight='bold')
        line([(bx, CY), (bx + 8, CY)], arrow=False)
        box(bx + 8, CY - 40, 14, 80, COL['tconv'], rx=2)
        line([(bx + 22, CY), (bx + 30, CY)], arrow=False)
        cw = 12 if NC == 2 else 8                         # the convs, side by side in x 30 .. 58
        for j in range(NC):
            cx_ = bx + 30 + j * (28 - cw) // (NC - 1) if NC > 1 else bx + 30
            if j:
                line([(cx_ - (28 - cw) // (NC - 1) + cw, CY), (cx_, CY)], arrow=False)
            box(cx_, CY - 50, cw, 100, COL['cnn'], rx=2)
        line([(bx + 58, CY), (bx + 64, CY)])
        out.append(f'<circle cx="{bx + 78}" cy="{CY}" r="13" fill="{COL["lmu"]}" stroke="{COL["ink"]}" '
                   f'stroke-width="1.2"/>')
        text(bx + 78, CY + 4, 'Δ', 12, weight='bold')
        line([(bx + 91, CY), (bx + BW + GAP, CY)])
        out.append(f'<rect x="{bx + 58}" y="{CY + 62}" width="40" height="30" fill="#ffffff" stroke="{COL["ink"]}" '
                   f'stroke-width="1.2"/>')
        text(bx + 78, CY + 82, 'S', 12, weight='bold')
        line([(bx + 74, CY + 13), (bx + 74, CY + 62)])
        line([(bx + 84, CY + 62), (bx + 84, CY + 15)], dash=True, color='#757575')
        text(bx + BW / 2, CY + 118, '49×6×32×32', 9.5, fill=COL['soft'])
    text(x0 + NB * (BW + GAP) / 2 - GAP / 2, CY + 172, ('each block: delta-rule memory Δ with its state S → '
         f'{NC} × (conv 3×3 + BN + ReLU)' if DF else f'each block: {NC} × (conv 3×3 + BN + ReLU) → '
         '1×1 conv → u, then x′ = u + (delta-rule memory Δ read)' if MO else
         f'each block: x = its input vector v copied to every grid position, u = x + 1×1({NC} × (conv 3×3 + BN + ReLU)), '
         'x′ = u + (delta-rule memory Δ read), v′ = mean of x′ over the grid' if V761 else
         f'each block: u = x + 1×1({NC} × (conv 3×3 + BN + ReLU)), then x′ = u + (delta-rule memory Δ read)' if V2 else f'each block: {NC} × (conv 3×3 + BN + ReLU) → u, '
         'then x′ = u + (delta-rule memory Δ read)' if R9 else '') or (('each block:' if NT else 'each block: scaled RMS(x) added →' if NF else
         'each block: causal time conv (4 ticks) →') + f' {NC} × (conv 3×3 + BN + '
         'ReLU) → delta-rule memory Δ with its state S'), 12, fill='#424242')
    zx = x0 + (3 if DF else 1 if NT else 2) * (BW + GAP) - 8   # zoom marker on the middle block
    out.append(f'<rect x="{zx}" y="{CY - 172}" width="{BW + 16}" height="320" rx="12" fill="none" '
               f'stroke="#e65100" stroke-width="2" stroke-dasharray="8,5"/>')
    text(zx + 8, CY + 198, 'one block, zoomed in: pane B ▼', 12, anchor='start', fill='#e65100', weight='bold')
    LX = x0 + NB * (BW + GAP)                              # linout, then the decoder
    if R9 or V2:                                           # no linout: the last block goes to the decoder
        BX = LX + 10
        line([(LX - GAP, CY), (BX, CY)], arrow=False)
    else:
        box(LX, CY - 120, 40, 240, COL['lin'], [f'linout 3×3 {CC} → 512'], size=11, vertical=True)
        BX = LX + 70
        line([(LX + 40, CY), (BX, CY)], arrow=False)
    dot(BX, CY)
    text(BX + 4, CY - 10, 'o', 13, anchor='start', weight='bold')
    DX = BX + 30
    line([(BX, CY), (DX, CY)])
    if not V761:                                           # (--cd_vec: no decoder stage)
        text(DX + (74 if V646 else 62), CY - (60 if V646 else 42), 'text_dec', 12, weight='bold')
    xx = DX
    labs = ('3×3 9→7 · ReLU', '3×3 7→5 · ReLU', '3×3 5→3 · ReLU', '3×3 3→1') if V646 else ('3×3 7→5', '3×3 5→3', '3×3 3→1')
    dst, bw_ = (38, 28) if V646 else (50, 32)
    if V752:                                               # --dec_pool: one weightless average, same footprint
        labs, dst, bw_ = ('mean over 9×9 → 256 (no weights)',), 152, 134
    if V761:                                               # --cd_vec: the last block's vector goes to lmhead
        labs, xx = (), DX + 18
    for j, lab in enumerate(labs):
        box(xx, CY - 50 if V646 else CY - 34, bw_, 100 if V646 else 68, COL['dec'],
            ['mean over 9×9 → 256', 'no weights'] if V752 else [lab], size=10 if not V752 else 11, vertical=not V752)
        if j < len(labs) - 1:
            line([(xx + bw_, CY), (xx + dst, CY)])
        xx += dst
    HX = xx + 10
    line([(xx - 18, CY), (HX, CY)])
    box(HX, CY - 120, 44, 240, COL['frozen'], ['lmhead 256 → 50304 (frozen)'], hatch=True, vertical=True)
    SX = HX + (70 if V646 else 80)
    line([(HX + 44, CY), (SX, CY)])
    box(SX, CY - 30, 110, 60, COL['smp'], ['softmax', 'sample (+ <NUL>)'], size=11)
    line([(SX + 110, CY), (SX + 132, CY), (SX + 132, 140), (30, 140), (30, CY), (40, CY)])
    text(1100, 132, 'the sampled token → the next tick\'s input (training: the dataset\'s)', 11, fill=COL['soft'])

    legend(30, 640, [(COL['frozen'], True, 'frozen: embedding / lmhead (pythia-31m)'),
                     (COL['rep'], False, 'RMS norm (per token)' if R9 else 'RMS norm' if V8 else
                      'RMS norm · replicate 1×1 → 7×7')] +
           ([('#3949ab', False, 'learned input map a[j, p]: tokens t … t−7 onto the grid')] if V8 else
            [('#3949ab', False, 'fixed rings: tokens t … t−3 onto the grid, one ring each')] if R9 else []) +
           ([(COL['lin'], False, 'conv 1×1 (linear) after each block\'s convs')] if MO else
            [(COL['lin'], False, 'conv 1×1 (linear): ctx_cat, and after each block\'s convs'),
             ('#ffffff', False, '(+) residual add')] if V2 else [] if R9 else [
                     (COL['lin'], False, 'conv 1×1 / 3×3 (linear): ctx_cat, linout'),
                     (COL['gate'], False, 'per-position gain G and bias P (learned)')]) +
           ([] if NT else [(COL['tconv'], False, 'per-channel scale of RMS(x), this tick only (no FIFO)' if NF else
                            'causal depthwise conv over the last 4 ticks')]) + [
                     (COL['cnn'], False, 'conv 3×3 + BatchNorm + ReLU'),
                     (COL['lmu'], False, 'Δ: gated delta-rule memory update and read'),
                     (COL['dec'], False, 'decoder convs 3×3, 9→7→5→3→1, ReLU after all but the last' if V646 else
                      'decoder convs 3×3, 7→5→3→1 (linear)'),
                     (COL['smp'], False, 'softmax + sample (+ <NUL> logit)')],
           '(training: reset at half the document starts)' if V8 and not NF else
           '(S: never reset; it carries across documents)' if MO or V2 else
           '(S: reset to 0 at each document start)', w=560)
    if NC == 2:                           # (v540: no revision notes)
        nx = 650
        out.append(f'<rect x="{nx}" y="640" width="{1890 - nx}" height="380" rx="8" fill="#fafafa" stroke="#bdbdbd"/>')
        text(nx + 18, 668, 'how it differs from v536' if V8 else
             'how it differs from v533', 14, anchor='start', weight='bold')
        for i, s_ in enumerate((
                'The input grid shows the last 8 tokens, not one token copied to every cell: cell p holds Σⱼ a[j, p] · ctx_cat(token t−j)',
                'with a learned 8 × 7×7 map a, which starts as concentric rings (t on the outer ring, t−1, t−2 inward, t−3 at the',
                'centre; t−4 … t−7 at 0, free to be recruited). Neighbouring cells now hold neighbouring moments, so the 3×3 convs',
                'see tokens side by side and can form n-gram features in one layer. The 7 past token ids ride in the state.',
                '',
                'Stress test for perception discontinuities (--reset_prob 0.5): in training, half of the document starts reset',
                'the state and half do not, so the previous, unrelated document\'s memories carry straight on, marked only by',
                'the separator token, as when a robot\'s continuous perception jumps to a new scene, task or speaker. The model',
                'must learn to let go of stale context itself (the decay α and write strength β see the input). Evals still',
                'reset per document; EVALW measures the unreset case.',
                '',
                'Otherwise as v536: --lm, 6 ConvDelta blocks, AdamW (β 0.9, 0.95), lr warmed to 0.001, 32 × 256 tokens per update.',
        ) if V8 else (
                'No conv reads the state. The convs see only this tick\'s input to their block, so in training they run on all',
                '256 ticks of a window at once ([32·256, 384, 7, 7], in bf16), and the memories S, the only state carried',
                'from tick to tick, are trained over the whole window by a chunked parallel scan (their update is linear in',
                'S). The state carries on between windows. On the chip it runs one tick at a time, as v533 does.',
                '',
                'The state is an associative memory, not an average: each of the 49 positions holds 6 heads of 32×32',
                'key→value matrices per block, written by the delta rule and read by a query. The heads\' base decay windows',
                'start log-spaced from 4 to 4,096 ticks. The time conv carries the last 4 ticks (the copy register\'s job).',
                'G and P let the 49 columns differ, since every position gets the same token. A document start zeroes S.',
                '',
                '--lm: text only (no audio, image, voice or image streams; one decoder). AdamW (β 0.9, 0.95, no weight decay),',
                'lr warmed up to 0.001 over 1,000 updates of 32 × 256 tokens. State: 2,145,024 values, fixed for any context.')):
            text(nx + 18, 696 + 24 * i, s_, 12.5, anchor='start', fill='#424242')

    out.append('<line x1="0" y1="1080" x2="1920" y2="1080" stroke="#9e9e9e" stroke-width="2"/>')

    # ── pane B: one block ──────────────────────────────────────────────────
    out.append('<g transform="translate(0,1080)">')
    text(30, 46, f'B · one block (all {NB} have this structure, each with its own weights and memory)', 22,
         anchor='start', weight='bold')
    text(30, 70, f'x: {CC}×7×7 per tick · H = 6 heads of d = 32 at each of the 49 positions · every operation is per '
         'position except the 3×3 convs' + (' · fixed base windows w, log-spaced over the heads: 4 … 4,096 ticks '
                                            '(blocks 1–4), 64 … 16,384 (blocks 5–6)' if NF else
                                            ' · base windows exp(−λ), learned, starting log-spaced over the heads: '
                                            '16 … 16,384 ticks' if MO else
                                            ' · base windows exp(−λ), learned, starting log-spaced over the heads: '
                                            '2 … 16,384 ticks' if V2 else ''),
         13, anchor='start', fill='#424242')
    CYb = 330
    if V761:                              # --cd_vec: the vector in, copied over the grid
        text(30, CYb - 10, 'v', 14, anchor='start', weight='bold')
        text(30, CYb + 20, '256', 10, anchor='start', fill=COL['soft'])
        line([(44, CYb), (62, CYb)])
        box(62, CYb - 60, 30, 120, COL['rep'], ['copy → 7×7'], size=10, vertical=True)
        text(30, CYb - 72, 'x = v at every position', 10, anchor='start', fill=COL['soft'])
        line([(92, CYb), (110, CYb)], arrow=False)
    else:
        text(40, CYb - 10, 'x', 14, anchor='start', weight='bold')
        text(40, CYb + 20, 'from below', 10, anchor='start', fill=COL['soft'])
        line([(60, CYb), (110, CYb)], arrow=False)
    dot(110, CYb)
    if DF:                                # the memory first: x goes straight to the projections
        pass
    elif NT:                              # no time conv: x goes straight to the convs
        cx_, st_ = (140, 66) if MO else (132, 48) if V765 or V791 else (132, 58) if V761 else (150, 72)
        for j in range(NC):
            line([(110 if not j else cx_ - st_ + 40, CYb), (cx_, CYb)])
            box(cx_, CYb - 80, 40, 160, COL['cnn'], ['conv 3×3 · BN · ReLU'], size=11, vertical=True)
            cx_ += st_
        if MO:                            # then the 1x1, straight on to u
            line([(cx_ - st_ + 40, CYb), (cx_, CYb)])
            box(cx_, CYb - 80, 40, 160, COL['lin'], ['1×1 conv (linear)'], size=11, vertical=True)
            line([(cx_ + 40, CYb), (740, CYb)], arrow=False)
        elif R9:                          # no skip around the convs: straight on to u
            line([(cx_ - 32, CYb), (740, CYb)], arrow=False)
        else:
            if V2:                        # then the 1x1, inside the skip
                line([(cx_ - (st_ - 40), CYb), (cx_, CYb)])
                box(cx_, CYb - 80, 40, 160, COL['lin'], ['1×1 conv (linear)'], size=11, vertical=True)
                cx_ += st_
            line([(cx_ - (st_ - 40), CYb), (663, CYb)])
            line([(110, CYb), (110, CYb + 110), (680, CYb + 110), (680, CYb + 18)])
    else:
        line([(110, CYb), (140, CYb)])
        box(140, CYb - 17, 36, 34, COL['rep'], ['RMS'], size=10)
        line([(176, CYb), (230, CYb)])
    if NT:
        pass
    elif NF:                                # no FIFO: a per-channel scale of this tick's RMS(x)
        box(230, CYb - 50, 130, 100, COL['tconv'], ['per-channel scale', 'of RMS(x)', 'this tick only'], size=11)
    else:
        for j, fx in enumerate((350, 250, 150)):         # the time conv's FIFO of past inputs (in at the right)
            flop(fx, 130, f't−{j + 1}', size='')
        line([(196, CYb), (196, 190), (450, 190), (450, 153), (416, 153)])
        line([(350, 146), (330, 146), (330, 160), (316, 160)])
        line([(250, 146), (230, 146), (230, 160), (216, 160)])
        text(282, 118, 'last 3 ticks\' inputs (384×7×7 each)', 10.5, fill=COL['soft'])
        box(230, CYb - 50, 130, 100, COL['tconv'], ['causal time conv', 'depthwise, 4 taps', 'this tick + last 3'],
            size=11)
        for qx in (182, 282, 382):
            line([(qx - 32 + 32, 176), (qx - 32 + 32, CYb - 52)], dash=True, color='#757575')
    if not NT:
        line([(360, CYb), (393, CYb)])
        out.append(f'<circle cx="410" cy="{CYb}" r="16" fill="#ffffff" stroke="{COL["ink"]}" stroke-width="1.3"/>')
        text(410, CYb + 7, '+', 20, weight='bold')
        line([(110, CYb), (110, CYb + 90), (410, CYb + 90), (410, CYb + 18)])
        line([(426, CYb), (470, CYb)], arrow=False)
        dot(470, CYb)
        cx_ = 500 if NC == 2 else 484                         # the convs: 2 at 500, 580; 3 at 484, 544, 604
        for j in range(NC):
            line([(470 if not j else cx_ - (80 if NC == 2 else 60) + (44 if NC == 2 else 40), CYb), (cx_, CYb)])
            box(cx_, CYb - 80, 44 if NC == 2 else 40, 160, COL['cnn'], ['conv 3×3 · BN · ReLU'], size=11, vertical=True)
            cx_ += 80 if NC == 2 else 60
        line([(cx_ - (80 if NC == 2 else 60) + (44 if NC == 2 else 40), CYb), (663, CYb)])
    OX = -630 if DF else 0                                # --cd_delta_first: the memory section moves left
    if R9:
        text(400, CYb + 128, 'spatial mixing, per tick (no skip)', 10.5, fill=COL['soft'])
    if not DF and not R9:
        out.append(f'<circle cx="680" cy="{CYb}" r="16" fill="#ffffff" stroke="{COL["ink"]}" stroke-width="1.3"/>')
        text(680, CYb + 7, '+', 20, weight='bold')
        if not NT:
            line([(470, CYb), (470, CYb + 110), (680, CYb + 110), (680, CYb + 18)])
        text(562, CYb + 128, 'spatial mixing, per tick', 10.5, fill=COL['soft'])
    UX = 740 + OX
    if not DF:
        if not R9:
            line([(696, CYb), (UX, CYb)], arrow=False)
        dot(UX, CYb)
        text(UX, CYb - 12, 'u', 14, weight='bold')
    AX = 1720 + OX                                        # the residual add after the read
    line([(UX, CYb), (AX - 18, CYb)])
    out.append(f'<circle cx="{AX}" cy="{CYb}" r="16" fill="#ffffff" stroke="{COL["ink"]}" stroke-width="1.3"/>')
    text(AX, CYb + 7, '+', 20, weight='bold')
    if DF:                                # then the convs, with their residual add
        line([(AX + 16, CYb), (AX + 50, CYb)], arrow=False)
        dot(AX + 50, CYb)
        text(AX + 50, CYb - 12, 'u', 14, weight='bold')
        cx_ = AX + 90
        for j in range(NC):
            line([(AX + 50 if not j else cx_ - 32, CYb), (cx_, CYb)])
            box(cx_, CYb - 80, 40, 160, COL['cnn'], ['conv 3×3 · BN · ReLU'], size=11, vertical=True)
            cx_ += 72
        line([(cx_ - 32, CYb), (1702, CYb)])
        out.append(f'<circle cx="1720" cy="{CYb}" r="16" fill="#ffffff" stroke="{COL["ink"]}" stroke-width="1.3"/>')
        text(1720, CYb + 7, '+', 20, weight='bold')
        line([(AX + 50, CYb), (AX + 50, CYb + 110), (1720, CYb + 110), (1720, CYb + 18)])
        text((AX + 1720) / 2 + 25, CYb + 128, 'spatial mixing, per tick', 10.5, fill=COL['soft'])
        line([(1736, CYb), (1880, CYb)])
    elif V761:                            # --cd_vec: the grid mean, the vector to the next block
        line([(AX + 16, CYb), (1756, CYb)])
        box(1756, CYb - 60, 34, 120, COL['dec'], ['mean 7×7'], size=10, vertical=True)
        line([(1790, CYb), (1880, CYb)])
    else:
        line([(AX + 16, CYb), (1880, CYb)])
    text(1880, CYb - 72 if V761 else CYb - 12, 'v′ (256) to the next block' if V761 else 'x′ to the next block', 12,
         anchor='end', weight='bold')

    pr = (('q', 'query', 490, True), ('k', 'key', 550, True), ('v', 'value', 610, False),
          ('β', 'σ(·) (1 + tanh(·)): 0 … 2' if NF else 'write strength σ(·)', 670, False),
          ('α', 'window w · 2^(−tanh(·))' if NF else 'decay exp(−2 exp(λ) σ(·))', 730, False))
    line([(UX, CYb), (UX, 730)], arrow=False)
    for nm, desc, y, l2 in pr:
        line([(UX, y), (800 + OX, y)])
        if QC and nm in 'qkv':          # the 1x1, then the causal depthwise conv over this tick and the last 3
            box(800 + OX, y - 18, 110, 36, COL['lin'], [f'1×1 conv → {nm}', desc], size=11)
            line([(910 + OX, y), (926 + OX, y)])
        else:
            box(800 + OX, y - 18, 190, 36, COL['lin'] if nm in 'qkv' else COL['gate'], [f'1×1 conv → {nm}', desc], size=11)
        if l2:
            line([(990 + OX, y), (1010 + OX, y)])
            box(1010 + OX, y - 13, 40, 26, COL['norm'], ['L2'], size=10)
    text(895 + OX, 452, 'per position: 6 heads × 32', 10.5, fill=COL['soft'])
    if QC:                                # --cd_qkv_conv 3x3x4: Conv3d 4x3x3, groups 576, residual
        box(926 + OX, 468, 64, 164, COL['tconv'], ['dw conv 3×3', '× 4 ticks', '(causal)', '+ residual'], size=10)
    DX0, DY0, DW, DH = 1110 + OX, 520, 300, 240               # the delta-rule update
    box(DX0, DY0, DW, DH, COL['lmu'], [], rx=8)
    text(DX0 + DW / 2, DY0 + 30, 'gated delta rule', 14, weight='bold')
    text(DX0 + DW / 2, DY0 + 64, 'S ← α · S (I − β k kᵀ) + β v kᵀ', 14)
    text(DX0 + DW / 2, DY0 + 96, 'erase what k pointed at, write v there,', 11, fill='#424242')
    text(DX0 + DW / 2, DY0 + 114, 'decay the rest by α', 11, fill='#424242')
    if NF:
        text(DX0 + DW / 2, DY0 + 130, 'β > 1 reflects along k (tracks state)', 11, fill='#424242')
    text(DX0 + DW / 2, DY0 + 146, 'per position, per head: d×d = 32×32', 11, fill='#424242')
    text(DX0 + DW / 2, DY0 + 164, 'about 3d² MACs each per tick', 11, fill='#424242')
    text(DX0 + DW / 2, DY0 + 198, 'no weights of its own: S is state (fast weights),', 11, weight='bold')
    text(DX0 + DW / 2, DY0 + 216, 'learned only through the 1×1 convs feeding it', 11, weight='bold')
    for nm, desc, y, l2 in pr[1:]:
        line([(1050 + OX if l2 else 990 + OX, y), (DX0, y)])
    MX, MY = 1180 + OX, 820                                    # the memory register
    flop(MX, MY, 'S', size='49 × 6 × 32×32 = 301,056')
    line([(DX0 + DW - 60, DY0 + DH), (DX0 + DW - 60, MY + 23), (MX + 66, MY + 23)])
    line([(MX, MY + 16), (DX0 + 30, MY + 16), (DX0 + 30, DY0 + DH + 2)], dash=True, color='#757575')
    text(DX0 + 34, MY + 40, 'S (t−1)', 10.5, anchor='start', fill=COL['soft'])
    RX = 1440 + OX                                             # the read
    box(RX, 470, 110, 40, COL['lmu'], ['read  S q'], size=12)
    line([(1050 + OX, 490), (1080 + OX, 490), (1080 + OX, 440), (RX + 55, 440), (RX + 55, 468)])
    line([(DX0 + DW, 640), (RX + 55, 640), (RX + 55, 512)])
    text(DX0 + DW + 8, 632, 'S (t)', 10.5, anchor='start', fill=COL['soft'])
    box(RX + 140, 470, 80, 40, COL['lin'], ['1×1 out'], size=11)
    line([(RX + 110, 490), (RX + 140, 490)])
    line([(RX + 220, 490), (AX, 490), (AX, CYb + 18)])
    text(AX + 6, 420, 'y', 13, anchor='start', weight='bold')
    if V657 or V736 or (not MO and not V2):   # (v583, v592: never reset)
        box(800 + OX, 790, 190, 50, '#ffffff', ['document start', 'S zeroed' if NF or NT else 'S and the FIFO zeroed'],
            size=11, dash=True)
        line([(895 + OX, 790), (895 + OX, 750)], dash=True, color='#757575')

    out.append(f'<rect x="1530" y="600" width="360" height="420" rx="8" fill="#fafafa" stroke="#bdbdbd"/>')
    text(1548, 628, 'training vs inference', 14, anchor='start', weight='bold')
    for i, s_ in enumerate((
            *(('Training: the projections and the convs run',
               'on all 256 ticks of a window (32 rows) at once.') if DF else
              ('Training: everything before Δ runs on all',
               '256 ticks of a window (32 rows) at once.')),
            'q, k, v, β, α for the window go to a',
            'chunked scan (the WY form of the delta',
            'rule, Yang et al. 2024), giving every S q',
            'exactly. The state carries on between',
            'windows; the gradient stops at a window\'s start.',
            '',
            'Inference: one tick at a time. Per block it',
            'holds S and the 3-tick q, k, v FIFO, and does' if QC else 'holds S, and does' if V820 else
            'holds S, and does' if NF or NT else 'holds S and the 3-tick FIFO, and does',
            'the convs, five 1×1 projections and',
            '49 × 6 small 32×32 updates and reads.',
            'Same results as training, by construction.')):
        text(1548, 656 + 25 * i, s_, 12, anchor='start', fill='#424242')

    legend(1010 if DF else 30, 560, ([] if NT else [(COL['rep'], False, 'RMS norm (per position, over channels)')]) + [
                     (COL['norm'], False, 'L2: q, k scaled to unit length per head (keeps S bounded)'),
                     ] + ([] if NT else [(COL['tconv'], False, 'per-channel scale of RMS(x) (no FIFO)' if NF else
                                          'causal depthwise conv over time, 4 taps')]) + [
                     (COL['cnn'], False, 'conv 3×3 + BatchNorm + ReLU'),
                     (COL['lin'], False, 'conv 1×1 (linear): q, k, v, out'),
                     ] + ([(COL['tconv'], False, 'q, k, v: causal depthwise conv 3×3 × 4 ticks, residual (FIFO: 3 past ticks)')]
                          if QC else []) + [
                     (COL['gate'], False, 'gates: β = σ(·)(1 + tanh(·)); α: window w · 2^(−tanh(·)), w fixed per head' if NF else
                      'gates: β = σ(·), α = exp(−2 exp(λ) σ(·)), λ per head'),
                     (COL['lmu'], False, 'delta-rule update / read (linear in S)'),
                     ('#ffffff', False, '(+) residual add')],
           '(S: never reset; it carries across documents)' if MO or V2 else
           '(S: reset at each document start)' if NF or NT else
           '(S and the FIFO; training: reset at half the document starts)' if V8 else
           '(S, and the FIFO: reset at each document start)', w=500 if DF else 640)
    out.append('</g>')
    out.append('</svg>')
    if NOBN:                              # the convs carry no BatchNorm
        out[:] = [o.replace('conv 3×3 + BatchNorm + ReLU', 'conv 3×3 + ReLU (no BatchNorm)')
               .replace(' + BN + ', ' + ').replace(' · BN · ', ' · ') for o in out]
    if NAME == 'v626':                    # trained 64 rows at a time
        out[:] = [o.replace('(32 rows)', '(64 rows)') for o in out]
    if V650:                              # BatchNorm before the decoder ReLUs, base windows from 1 … 256
        out[:] = [re.sub(r'(\d→\d) · ReLU<', r'\1 · BN · ReLU<', o).replace('ReLU after all but the last', 'BatchNorm + ReLU after all but the last')
                  .replace('2 … 16,384 ticks', '1 … 256 ticks') for o in out]
    if V657:                              # fixed base windows in a x/÷4 band, every document reset, FineWeb-Edu
        out[:] = [o.replace('base windows exp(−λ), learned, starting log-spaced over the heads: 1 … 256 ticks',
                            'fixed base windows w: 1 … 1,024 ticks, log-spaced over all 7 × 6 heads, the gate moving each within ×/÷4')
                  .replace('decay exp(−2 exp(λ) σ(·))', 'window w · 4^(−tanh(·))')
                  .replace('the state never reset · AdamW, no weight decay', 'every document reset · AdamW, weight decay 0.01')
                  .replace('(S: never reset; it carries across documents)', '(S and the FIFO: reset at each document start)')
                  .replace('α = exp(−2 exp(λ) σ(·)), λ per head', 'α = exp(−4^tanh(·) / w), w fixed per head')
                  .replace('>S zeroed<', '>S and the FIFO zeroed<')
                  for o in out]
        if V739:
            out[:] = [o.replace('SGD, Nesterov momentum 0.9, lr steered by the sharpness',
                                'SGD, lr ramped then steered by the sharpness') for o in out]
    if NAME == 'v662':                    # AdamW, then plain SGD
        out[:] = [o.replace('AdamW, weight decay 0.01', 'AdamW (weight decay 0.01), then plain SGD') for o in out]
    if V646:                              # a 9x9 grid, 16 rows
        out[:] = [o.replace('(32 rows)', '(16 rows)').replace('7×7', '9×9').replace('49×6×32×32', '81×6×32×32')
                  .replace('49 × 6 × 32×32 = 301,056', '81 × 6 × 32×32 = 497,664')
                  .replace('each of the 49 positions', 'each of the 81 positions')
                  .replace('49 × 6 small', '81 × 6 small') for o in out]
    if V736:                              # 12 heads x 24, windows 1 … 64 learned + tau_pl, reset, SGD Nesterov
        out[:] = [o.replace('H 6 heads × d 32', 'H 12 heads × d 24')
                  .replace('25.09M trainable · fixed state 4,463,424 values', '25.88M trainable · fixed state 5,388,768 values')
                  .replace('the state never reset · AdamW, no weight decay',
                           'every document reset · SGD, Nesterov momentum 0.9, lr steered by the sharpness')
                  .replace('81×6×32×32', '81×12×24×24').replace('81 × 6 × 32×32 = 497,664', '81 × 12 × 24×24 = 559,872')
                  .replace('81 × 6 small 32×32', '81 × 12 small 24×24').replace('per position: 6 heads × 32', 'per position: 12 heads × 24')
                  .replace('d×d = 32×32', 'd×d = 24×24').replace('H = 6 heads of d = 32', 'H = 12 heads of d = 24')
                  .replace('learned, starting log-spaced over the heads: 2 … 16,384 ticks',
                           'learned, starting log-spaced over the heads: 1 … 64 ticks, pulled toward a power-law spread')
                  .replace('(S: never reset; it carries across documents)', '(S and the FIFO: reset at each document start)')
                  .replace('>S zeroed<', '>S and the FIFO zeroed<')
                  for o in out]
        if V739:
            out[:] = [o.replace('SGD, Nesterov momentum 0.9, lr steered by the sharpness',
                                'SGD, lr ramped then steered by the sharpness') for o in out]
    if V752:                              # no decoder weights, <NUL> masked, the ramp peak from the sharpness
        out[:] = [o.replace('SGD, lr ramped then steered by the sharpness',
                            'SGD, lr ramped to 2/λ₀ then steered by the sharpness')
                  .replace('25.88M trainable', '23.52M trainable')
                  .replace('decoder convs 3×3, 9→7→5→3→1, ReLU after all but the last',
                           'text decoder: the mean over the 9×9 grid, no weights')
                  .replace('sample (+ &lt;NUL&gt;)', 'sample').replace('sample (+ <NUL>)', 'sample')
                  .replace('softmax + sample (+ &lt;NUL&gt; logit)', 'softmax + sample')
                  .replace('softmax + sample (+ <NUL> logit)', 'softmax + sample') for o in out]
        if V760:                          # the ramp peak 1 / lam0, then the lr held
            out[:] = [o.replace('SGD, lr ramped to 2/λ₀ then steered by the sharpness',
                                'SGD, lr ramped to 1/λ₀ then held') for o in out]
    if V761:                              # 7x7 grid, 5 blocks, one vector between them
        out[:] = [o.replace('9×9', '7×7').replace('81×12×24×24', '49×12×24×24')
                  .replace('81 × 12 × 24×24 = 559,872', '49 × 12 × 24×24 = 338,688')
                  .replace('each of the 81 positions', 'each of the 49 positions').replace('81 × 12 small', '49 × 12 small')
                  .replace('23.52M trainable · fixed state 5,388,768 values', '22.65M trainable · fixed state 2,328,480 values')
                  .replace('input: this token, copied to every grid position', 'input: this token, one 256-vector between blocks')
                  .replace('x: 256×7×7 per tick', "x: the block's input vector copied to 256×7×7 per tick")
                  .replace('text decoder: the mean over the 7×7 grid, no weights',
                           "mean over the 7×7 grid → a 256-vector (each block's output; the last one to lmhead)")
                  .replace('RMS norm · replicate 1×1 → 7×7', "RMS norm (the token) · copy of a block's input vector to 7×7")
                  .replace("conv 1×1 (linear): ctx_cat, and after each block's convs", "conv 1×1 (linear): after each block's convs")
                  .replace('a ConvDelta language model, 5 blocks of residual per-tick convs, each followed by a gated '
                           'delta-rule memory per grid position',
                           'a ConvDelta language model, 5 blocks passing one token vector (copy to 7×7 → convs → Δ → mean)')
                  for o in out]
    if V765:                              # back to the 9x9 grid, 4 blocks of 9 convs
        out[:] = [o.replace('7×7', '9×9').replace('49×12×24×24', '81×12×24×24')
                  .replace('49 × 12 × 24×24 = 338,688', '81 × 12 × 24×24 = 559,872')
                  .replace('each of the 49 positions', 'each of the 81 positions').replace('49 × 12 small', '81 × 12 small')
                  .replace('22.65M trainable · fixed state 2,328,480 values', '22.84M trainable · fixed state 3,079,296 values')
                  .replace('4 blocks of residual per-tick convs, each followed by a gated delta-rule memory per grid position',
                           '4 blocks passing one token vector (copy to 9×9 → convs → Δ → mean)')
                  for o in out]
    if V778:                              # bytes: one-hot embedding, identity lm_head, FineWeb, lr 0.2 held
        out[:] = [o.replace('>tok_embed (frozen)<', '>tok_embed: one-hot (fixed)<')
                  .replace('pythia-31m 50304×256', 'bytes 256×256 = I')
                  .replace('lmhead 256 → 50304 (frozen)', 'lmhead 256 → 256 = I (fixed)')
                  .replace('frozen: embedding / lmhead (pythia-31m)',
                           'fixed, no weights: one-hot byte embedding / identity lmhead (the 256 features are the byte logits)')
                  .replace('input: this token, copied', 'input: this byte, one-hot, copied')
                  .replace('SGD, lr ramped to 1/λ₀ then held', 'SGD, lr ramped to 0.2 then held')
                  .replace('>the sampled token → the next tick', '>the sampled byte → the next tick')
                  .replace('a ConvDelta language model,', 'a byte-level ConvDelta language model,')
                  for o in out]
    if V791:                              # 4 blocks of 9 convs, 21 heads, windows from 1, He init, lr 0 -> 1.0
        out[:] = [o.replace('81×12×24×24', '81×21×24×24').replace('H 12 heads', 'H 21 heads')
                  .replace('H = 12 heads', 'H = 21 heads').replace('per position: 12 heads × 24', 'per position: 21 heads × 24')
                  .replace('81 × 12 × 24×24 = 559,872', '81 × 21 × 24×24 = 979,776')
                  .replace('81 × 12 small', '81 × 21 small').replace('all 7 have this structure', 'all 7 have this structure' if V813 else 'all 4 have this structure')
                  .replace('23.52M trainable', '23.91M trainable')
                  .replace('SGD, lr ramped to 0.2 then held', 'SGD, lr ramped 0 → 1.0 over 1M steps, then held')
                  .replace('starting log-spaced over the heads: 1 … 64 ticks, pulled toward a power-law spread',
                           'all starting at 1 tick, free (no penalty)')
                  .replace('conv 3×3 + ReLU (no BatchNorm)', 'conv 3×3 + ReLU (no BatchNorm; He init, bias 0)')
                  for o in out]
    if V802:                              # v791 continued: windows pulled toward a ladder, a smooth ceiling
        out[:] = [o.replace('all starting at 1 tick, free (no penalty)',
                            'all starting at 1 tick; from step 31.55M pulled toward a ladder 1 … 8,192 ticks')
                  .replace('decay exp(−2 exp(λ) σ(·))', 'decay exp(−2 exp(λ) σ(·))' if V803 else
                           'decay exp(−2 exp(λ) σ(·) − 2⁻¹⁶)')
                  for o in out]
    if V813:                              # 7x7, 7 blocks x 7 convs, 16 heads, fixed ladder, sigmoid forget gate; pane C
        v813_patch(pane_c=not V820)
    if V820:                              # no q/k/v conv: no FIFO, a smaller state
        out[:] = [o.replace('32.56M trainable · fixed state 4,346,496 values',
                            '32.26M trainable · state 3,161,088 (no q/k/v conv)')
                  .replace('(S and the FIFO: reset at each document start)', '(S: reset at each document start)')
                  .replace('(S, and the FIFO: reset at each document start)', '(S: reset at each document start)')
                  .replace('>S and the FIFO zeroed<', '>S zeroed<')
                  .replace('keep a = σ(g + c_w) · pane C', 'keep a = σ(g + c_w)')
                  for o in out]
        v820_pane_b()
    open(a.out or f'docs/figures/vla_{NAME}.svg', 'w').write('\n'.join(out))


def sizes_inset(x, y):
    """v820 pane B: where 16 heads and 24x24 come from: the grid, one position's 1x1 output split into heads, one head's
    memory, and the counts up to the whole state. 580 x 420 at (x, y)."""
    def rect(x_, y_, w, h, fill, sw=1.0):
        out.append(f'<rect x="{x_}" y="{y_}" width="{w}" height="{h}" fill="{fill}" stroke="{COL["ink"]}" '
                   f'stroke-width="{sw}"/>')
    out.append(f'<rect x="{x}" y="{y}" width="580" height="420" rx="8" fill="#fafafa" stroke="#bdbdbd"/>')
    text(x + 18, y + 26, 'where the sizes come from (one block)', 14, anchor='start', weight='bold')
    hl, hd = '#ffb74d', '#1565c0'
    gx, gy, c = x + 18, y + 56, 16                      # the 7x7 grid, one position picked out
    for r in range(7):
        for q in range(7):
            rect(gx + q * c, gy + r * c, c, c, hl if (r, q) == (3, 4) else '#ffffff', 0.7)
    text(gx + 56, gy + 130, '7×7 grid: 49 positions', 10.5, fill=COL['soft'])
    text(gx + 56, gy + 144, 'each gets its own cell', 10.5, fill=COL['soft'])
    bx, by, bw, bh = x + 180, y + 74, 110, 26           # one position's 1,184 numbers
    line([(gx + 4 * c + c, gy + 3 * c + c / 2), (bx - 6, by + bh / 2)])
    text(bx, by - 10, "this position's 1×1 conv output: 1,184 numbers", 11, anchor='start')
    for j, nm in enumerate('qkv'):
        x0 = bx + j * (bw + 4)
        rect(x0, by, bw, bh, '#bbdefb')
        for t in range(1, 16):
            out.append(f'<line x1="{x0 + t * bw / 16:.1f}" y1="{by}" x2="{x0 + t * bw / 16:.1f}" y2="{by + bh}" '
                       f'stroke="#90a4ae" stroke-width="0.5"/>')
        rect(x0, by, bw / 16, bh, hd)
        text(x0 + bw / 2, by + bh + 15, f'{nm}: 16 heads × 24', 10.5)
    for j, nm in enumerate('βα'):
        x0 = bx + 3 * (bw + 4) + j * 22
        rect(x0, by, 18, bh, COL['gate'])
        text(x0 + 9, by + bh + 15, nm, 10.5)
    text(bx, by + bh + 32, '= 384 + 384 + 384 + 16 + 16; the dark slices are head 1', 10.5, anchor='start',
         fill=COL['soft'])
    # head 1: its slices -> its 24x24 memory
    hy = y + 190
    for j, nm in enumerate(('k₁', 'v₁', 'q₁')):
        rect(bx + 34 * j, hy, 10, 96, hd)
        text(bx + 5 + 34 * j, hy + 112, nm, 11)
    text(bx, hy - 8, 'head 1: 24 numbers each', 10.5, anchor='start', fill=COL['soft'])
    line([(bx + 100, hy + 48), (bx + 140, hy + 48)])
    rect(bx + 146, hy, 96, 96, COL['lmu'], 1.2)
    for t in range(1, 24):                         # the 24x24 grid of the memory, faint
        out.append(f'<line x1="{bx + 146 + 4 * t}" y1="{hy}" x2="{bx + 146 + 4 * t}" y2="{hy + 96}" stroke="#e0c84a" '
                   'stroke-width="0.4"/>')
        out.append(f'<line x1="{bx + 146}" y1="{hy + 4 * t}" x2="{bx + 242}" y2="{hy + 4 * t}" stroke="#e0c84a" '
                   'stroke-width="0.4"/>')
    text(bx + 194, hy + 112, 'S₁: 24 × 24', 11, weight='bold')
    text(bx + 194, hy - 8, 'columns: key · rows: value', 10.5, fill=COL['soft'])
    text(bx + 254, hy + 20, 'a 24-number key in,', 10.5, anchor='start', fill='#424242')
    text(bx + 254, hy + 36, 'a 24-number value out:', 10.5, anchor='start', fill='#424242')
    text(bx + 254, hy + 52, 'S₁ stores v₁ under k₁,', 10.5, anchor='start', fill='#424242')
    text(bx + 254, hy + 68, 'S₁ q₁ reads 24 back', 10.5, anchor='start', fill='#424242')
    # the 16 heads and the counts
    ty = y + 340
    for h in range(16):
        rect(x + 18 + h * 13, ty, 10, 10, COL['lmu'], 0.7)
    text(x + 236, ty + 9, '16 heads per position: each its own S, fed its own slices', 10.5,
         anchor='start', fill='#424242')
    text(x + 18, ty + 32, '16 × 576 = 9,216 numbers per position · × 49 positions = 451,584 per block · '
         '× 7 blocks = 3,161,088', 10.5, anchor='start')
    text(x + 18, ty + 50, "the whole state. The 16 heads' reads (24 each) join into 384, the 1×1 out's input.", 10.5,
         anchor='start', fill='#424242')


def v820_pane_b():
    """v820: pane B redrawn. Everything after the convs is per position (1x1 convs and the memories), so the block is
    drawn as the convs, then one memory cell, the same at each of the 49 positions: one 1x1 conv in (q, k, v and the
    two gates, one matrix), the update and read as four plain steps, one 1x1 conv out."""
    g0 = out.index('<g transform="translate(0,1080)">')
    del out[g0:]
    out.append('<g transform="translate(0,1080)">')
    text(30, 46, 'B · one block (all 7 have this structure, each with its own weights and memory)', 22,
         anchor='start', weight='bold')
    text(30, 70, 'x: 256×7×7 per tick · the 3×3 convs are the only step that mixes grid positions; after them, everything '
         'happens at each of the 49 positions on its own, with the same weights everywhere', 13, anchor='start',
         fill='#424242')
    CY = 190
    text(40, CY - 14, 'x', 14, anchor='start', weight='bold')
    text(40, CY + 22, 'from below', 10, anchor='start', fill=COL['soft'])
    line([(40, CY), (100, CY)])
    dot(70, CY)
    xx = 100
    for k in range(7):                    # the convs
        box(xx, CY - 70, 36, 140, COL['cnn'], ['conv 3×3 · ReLU'], size=10, vertical=True)
        line([(xx + 36, CY), (xx + 48, CY)])
        xx += 48
    box(xx, CY - 70, 36, 140, COL['lin'], ['1×1 conv'], size=10, vertical=True)
    line([(xx + 36, CY), (548, CY)])
    text(300, CY + 96, 'mixing across the grid: each conv reaches one position further, 7 reach all 49', 11,
         fill=COL['soft'])
    line([(70, CY), (70, CY + 110), (560, CY + 110), (560, CY + 12)])
    out.append(f'<circle cx="560" cy="{CY}" r="12" fill="#ffffff" stroke="{COL["ink"]}" stroke-width="1.3"/>')
    text(560, CY + 5, '+', 15, weight='bold')
    line([(572, CY), (1788, CY)])
    text(604, CY - 12, 'u', 14, weight='bold')
    out.append(f'<circle cx="1800" cy="{CY}" r="12" fill="#ffffff" stroke="{COL["ink"]}" stroke-width="1.3"/>')
    text(1800, CY + 5, '+', 15, weight='bold')
    line([(1812, CY), (1890, CY)])
    text(1776, CY - 16, "x' to the next block", 12, anchor='end', weight='bold')
    dot(604, CY)

    # the memory cell, one per position
    X0, Y0, X1, Y1 = 640, 300, 1860, 930
    out.append(f'<rect x="{X0}" y="{Y0}" width="{X1 - X0}" height="{Y1 - Y0}" rx="14" fill="#f5f9ff" '
               f'stroke="{COL["ink"]}" stroke-width="1.5" stroke-dasharray="7,4"/>')
    text(X0 + 20, Y0 + 30, 'the memory cell: one at each of the 49 grid positions, all with the same weights, '
         'no connections between them', 15, anchor='start', weight='bold')
    text(X0 + 20, Y0 + 52, 'it sees only its own position\'s 256 numbers of u, and keeps 16 small memories (one per head)',
         12, anchor='start', fill='#424242')
    line([(604, CY), (604, 560), (690, 560)])
    text(610, 552, '256', 11, anchor='start', fill=COL['soft'])
    box(690, 420, 64, 290, COL['lin'], ['1×1 conv 256 → 1,184', 'one matrix'], size=11, vertical=True)
    sig = (('q', 445, 'query 16×24', 'L2'), ('k', 505, 'key 16×24', 'L2'), ('v', 565, 'value 16×24', None),
           ('β', 625, 'write strength 16', 'σ'), ('α', 685, 'keep 16', 'σ(· + c_w)'))
    for nm, y, desc, op in sig:
        line([(754, y), (840, y)], arrow=op is None)
        text(797, y - 7, desc, 10, fill=COL['soft'])
        if op is None:
            line([(840, y), (1000, y)])
        else:
            w_ = 44 if len(op) < 4 else 96
            box(840, y - 15, w_, 30, COL['norm'] if op == 'L2' else COL['gate'], [op], size=11)
            line([(840 + w_, y), (1000, y)])
        text(990, y - 6, nm, 13, anchor='end', weight='bold')
    text(842, 718, 'c_w: base window per head', 10.5, anchor='start', fill=COL['soft'])

    MX, MY, MW, MH = 1000, 400, 500, 330   # the update and the read
    box(MX, MY, MW, MH, COL['lmu'], [], rx=10)
    text(MX + MW / 2, MY + 30, 'each head h: its own 24×24 memory S, every tick', 15, weight='bold')
    text(MX + MW / 2, MY + 48, 'q, k, v here: head h\'s 24 numbers of each; α, β: its one number of each', 11,
         fill='#424242')
    MY += 10
    steps = (('1  fade', 'S ← α · S', 'keep the share α, let the rest fade'),
             ('2  look up', 'r = S k', 'what the memory now returns for key k'),
             ('3  correct', 'S ← S + β (v − r) kᵀ', 'move that answer toward v, by β'),
             ('4  read', 'y = S q', 'what the memory returns for query q'))
    for i, (a_, b_, c_) in enumerate(steps):
        yy = MY + 72 + 62 * i
        text(MX + 24, yy, a_, 14, anchor='start', weight='bold')
        text(MX + 150, yy, b_, 15, anchor='start')
        text(MX + 150, yy + 20, c_, 11.5, anchor='start', fill='#424242')
    MY -= 10
    flop(MX + 218, MY + MH + 56, 'S', '16 × 24×24 = 9,216 per position')
    line([(MX + 330, MY + MH), (MX + 330, MY + MH + 79), (MX + 284, MY + MH + 79)])
    text(MX + 338, MY + MH + 40, 'S (t)', 10.5, anchor='start', fill=COL['soft'])
    line([(MX + 218, MY + MH + 79), (MX + 170, MY + MH + 79), (MX + 170, MY + MH + 4)], dash=True, color='#757575')
    text(MX + 162, MY + MH + 40, 'S (t−1)', 10.5, anchor='end', fill=COL['soft'])
    box(MX - 250, MY + MH + 60, 190, 44, '#ffffff', ['document start', 'S zeroed'], size=11, dash=True)
    line([(MX - 60, MY + MH + 82), (MX + 30, MY + MH + 82), (MX + 30, MY + MH + 120), (MX + 250, MY + MH + 120),
          (MX + 250, MY + MH + 104)], dash=True, color='#757575')

    line([(MX + MW, 565), (1560, 565)])
    text(1530, 557, '16 × 24', 10.5, fill=COL['soft'])
    box(1560, 490, 64, 150, COL['lin'], ['1×1 conv 384 → 256'], size=11, vertical=True)
    line([(1624, 565), (1800, 565), (1800, CY + 12)])
    text(1636, 555, 'the memory\'s answer', 11, anchor='start', fill=COL['soft'])
    text(1636, 584, '→ added to u', 11, anchor='start', fill=COL['soft'])
    text(X0 + 20, Y1 - 50, 'weights: only the two 1×1 convs (and the convs above). S itself is state, not weights: written every '
         'tick by the cell, learned through the 1×1 convs that feed it.', 12, anchor='start', fill='#424242')
    text(X0 + 20, Y1 - 30, 'training runs a window\'s 256 ticks at once (a chunked scan, exact); the chip runs one tick at a '
         'time and gets the same result.', 12, anchor='start', fill='#424242')

    sizes_inset(30, 650)
    legend(30, 322, [(COL['cnn'], False, 'conv 3×3 + ReLU (no BatchNorm)'),
                     (COL['lin'], False, 'conv 1×1 (a matrix applied at each position)'),
                     (COL['norm'], False, 'L2: scaled to length 1 per head'),
                     (COL['gate'], False, 'σ: sigmoid, a dial 0 … 1 · c_w: fixed per head, its base window (1 … 8,192 ticks)'),
                     (COL['lmu'], False, 'memory update and read (linear in S)'),
                     ('#ffffff', False, '(+) add')],
           '(S: reset at each document start)', w=560)
    out.append('</g>')
    out.append('</svg>')


def v813_patch(pane_c=True):
    """v813: v791's text patched to 7x7 / 7 x 7 convs / 16 heads / fixed ladder / sigmoid forget gate, and pane C
    (the gate in detail) appended below panes A and B: 1920 x 3240. pane_c False (v820): the text and pane A's
    shrink only, 1920 x 2160."""
    import math
    rep = [('9×9', '7×7'), ('81×21×24×24', '49×16×24×24'), ('H 21 heads', 'H 16 heads'),
           ('H = 21 heads', 'H = 16 heads'), ('per position: 21 heads × 24', 'per position: 16 heads × 24'),
           ('81 × 21 × 24×24 = 979,776', '49 × 16 × 24×24 = 451,584'), ('81 × 21 small', '49 × 16 small'),
           ('each of the 81 positions', 'each of the 49 positions'),
           ('23.91M trainable · fixed state 5,388,768 values', '32.56M trainable · fixed state 4,346,496 values'),
           ('base windows exp(−λ), learned, all starting at 1 tick, free (no penalty)',
            'base windows w fixed per head: a log-spaced ladder 1 … 8,192 ticks over each block\'s 16 heads'),
           ('decay exp(−2 exp(λ) σ(·))', 'keep a = σ(g + c_w) · pane C'),
           ('gates: β = σ(·), α = exp(−2 exp(λ) σ(·)), λ per head',
            'gates: β = σ(g_β); keep α = σ(g_α + c_w), c_w = logit(e^(−1/w)), w fixed per head'),
           ('trained 256 ticks at a time', 'trained 256 ticks at a time, 16 rows')]
    for i, o in enumerate(out):
        for x, y in rep:
            o = o.replace(x, y)
        out[i] = o
    if pane_c:
        out[0] = out[0].replace('height="2160" viewBox="0 0 1920 2160"', 'height="3240" viewBox="0 0 1920 3240"')
        out[2] = out[2].replace('height="2160"', 'height="3240"')
    assert out[-1] == '</svg>'
    out.pop()
    sep = out.index('<line x1="0" y1="1080" x2="1920" y2="1080" stroke="#9e9e9e" stroke-width="2"/>')
    out.insert(sep, '</g>')               # pane A: 7 blocks are wider than the canvas; shrink it (not its title lines)
    out.insert(5, '<g transform="translate(30,96) scale(0.86) translate(-30,-96)">')
    if not pane_c:
        out.append('</svg>')
        return
    # ── pane C: the forget gate ──────────────────────────────────────────────
    out.append('<line x1="0" y1="2160" x2="1920" y2="2160" stroke="#9e9e9e" stroke-width="2"/>')
    out.append('<g transform="translate(0,2160)">')
    text(30, 46, 'C · the forget gate (--cd_gate_sig): the keep fraction α as a plain sigmoid, the same shape as the write gate β',
         22, anchor='start', weight='bold')
    text(30, 70, 'per tick, per grid position, per head: S ← α · S (I − β k kᵀ) + β v kᵀ · α = the share of the memory kept '
         'this tick, β = how strongly this tick is written · the memory window τ = −1 / ln α ticks (what is left after τ ticks: 1/e)',
         13, anchor='start', fill='#424242')
    gcol, wcols = COL['gate'], ('#0288d1', '#f9a825', '#c2185b')
    # dataflow, one head at one position
    Y1, Y2 = 230, 330
    text(40, Y1 - 30, 'u', 14, weight='bold', anchor='start')
    text(40, Y1 - 14, "256×7×7 (the block's", 10, anchor='start', fill=COL['soft'])
    text(40, Y1 - 2, 'convs, after the skip)', 10, anchor='start', fill=COL['soft'])
    line([(40, Y1 + 20), (100, Y1 + 20)], arrow=False)
    dot(100, Y1 + 20)
    line([(100, Y1 + 20), (100, Y2 + 20), (140, Y2 + 20)])
    line([(100, Y1 + 20), (140, Y1 + 20)])
    box(140, Y1 - 6, 150, 52, gcol, ['1×1 conv 256 → 16', 'g_α: one per head'], size=11)
    line([(290, Y1 + 20), (382, Y1 + 20)])
    text(336, Y1 + 12, 'g_α', 11, fill=COL['soft'])
    out.append(f'<circle cx="392" cy="{Y1 + 20}" r="10" fill="#ffffff" stroke="{COL["ink"]}" stroke-width="1.2"/>')
    text(392, Y1 + 25, '+', 13, weight='bold')
    box(312, Y1 - 112, 160, 58, COL['frozen'], ['c_w = logit(e^(−1/w))', 'fixed per head, no weights'], size=11)
    text(392, Y1 - 124, 'w: base window of the head (ladder 1 … 8,192)', 10, fill=COL['soft'])
    line([(392, Y1 - 54), (392, Y1 + 8)])
    line([(402, Y1 + 20), (470, Y1 + 20)])
    box(470, Y1 - 6, 110, 52, gcol, ['σ', 'sigmoid'], size=13)
    line([(580, Y1 + 20), (660, Y1 + 20)])
    text(620, Y1 + 12, 'α ∈ (0, 1)', 11, fill=COL['soft'])
    box(140, Y2 - 6, 150, 52, gcol, ['1×1 conv 256 → 16', 'g_β: one per head'], size=11)
    line([(290, Y2 + 20), (470, Y2 + 20)])
    text(380, Y2 + 12, 'g_β', 11, fill=COL['soft'])
    box(470, Y2 - 6, 110, 52, gcol, ['σ', 'sigmoid'], size=13)
    line([(580, Y2 + 20), (660, Y2 + 20)])
    text(620, Y2 + 12, 'β ∈ (0, 1)', 11, fill=COL['soft'])
    box(660, Y1 - 30, 250, Y2 - Y1 + 100, COL['lmu'], ['gated delta rule', 'S ← α · S (I − β k kᵀ) + β v kᵀ', '',
                                                       'α: keep (forget the rest)', 'β: write strength'], size=12)
    text(140, Y2 + 82, 'the two gates now have one form: a 1×1 conv, then a sigmoid. c_w only slides the forget gate\'s curve so that',
         11.5, anchor='start', fill='#424242')
    text(140, Y2 + 100, 'g_α = 0 puts the head exactly at its base window w (α = e^(−1/w), τ = w), the same starting point as before.',
         11.5, anchor='start', fill='#424242')
    # the old gate, for comparison
    OY = Y2 + 124
    out.append(f'<rect x="30" y="{OY}" width="900" height="130" rx="6" fill="#fafafa" stroke="#9e9e9e" '
               'stroke-width="1.2" stroke-dasharray="5,3"/>')
    text(46, OY + 24, 'before (the default gate, v804 … v812):  ln α = −(2/w) · σ(g_α)  →  τ = w / (2 σ(g_α))', 13,
         anchor='start', weight='bold', fill='#616161')
    for i, s_ in enumerate((
            '• the window can grow without limit (σ → 0) but can never get shorter than w/2 (σ → 1): a floor.',
            '• at the floor σ is flat, so the gate gets no gradient: in v811 at 4.85M, 35 of 112 heads sat there on nearly every tick.',
            '• --cd_gate_z (v812) multiplied in e^z to lift the floor; --cd_gate_sig replaces the formula: no floor, no ceiling,',
            '  τ from a fraction of a tick (α → 0, forget all) to unbounded (α → 1, keep all), and for long windows τ ≈ w · e^(g_α).')):
        text(46, OY + 48 + 19 * i, s_, 12, anchor='start', fill='#616161')

    def plot_frame(x, y, w, h, title, xl, yl, xt, yt):
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="#ffffff" stroke="{COL["ink"]}" stroke-width="1"/>')
        text(x + w / 2, y - 12, title, 13, weight='bold')
        text(x + w / 2, y + h + 38, xl, 11.5, fill='#424242')
        text(x - 48, y + h / 2, yl, 11.5, fill='#424242', rotate=-90)
        for v, px, lab in xt:
            out.append(f'<line x1="{px}" y1="{y + h}" x2="{px}" y2="{y + h + 5}" stroke="{COL["ink"]}"/>')
            text(px, y + h + 19, lab, 10.5)
        for v, py, lab in yt:
            out.append(f'<line x1="{x}" y1="{py}" x2="{x + w}" y2="{py}" stroke="#eeeeee"/>')
            out.append(f'<line x1="{x - 5}" y1="{py}" x2="{x}" y2="{py}" stroke="{COL["ink"]}"/>')
            text(x - 8, py + 4, lab, 10.5, anchor='end')

    def poly(pts, color, width=2.2, dash=None):
        d = ' '.join(f'{"M" if i == 0 else "L"} {px:.1f},{py:.1f}' for i, (px, py) in enumerate(pts))
        st = f' stroke-dasharray="{dash}"' if dash else ''
        out.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}"{st}/>')

    sig = lambda z: 1 / (1 + math.exp(-z))
    cw = lambda w: math.log(math.exp(-1 / w) / -math.expm1(-1 / w))
    WS = (1, 64, 8192)
    # plot 1: the keep fraction vs g, next to beta
    PX, PY, PW, PH = 1030, 130, 620, 380
    G0, G1 = -14, 6
    gx = lambda g: PX + (g - G0) / (G1 - G0) * PW
    ay = lambda v: PY + PH - v * PH
    plot_frame(PX, PY, PW, PH, 'the gates\' outputs: one S-curve, the forget gate\'s slid left by c_w per head',
               'gate input g (the 1×1 conv\'s output for that head)', 'gate output, 0 … 1',
               [(g, gx(g), f'{g:+d}' if g else '0') for g in range(G0, G1 + 1, 2)],
               [(v, ay(v), f'{v:.2g}') for v in (0, .25, .5, .75, 1)])
    out.append(f'<line x1="{gx(0)}" y1="{PY}" x2="{gx(0)}" y2="{PY + PH}" stroke="#9e9e9e" stroke-dasharray="3,3"/>')
    N = 240
    gs = [G0 + (G1 - G0) * i / N for i in range(N + 1)]
    poly([(gx(g), ay(sig(g))) for g in gs], gcol, 2.6, '7,4')
    for w, c in zip(WS, wcols):
        poly([(gx(g), ay(sig(g + cw(w)))) for g in gs], c)
        out.append(f'<circle cx="{gx(0)}" cy="{ay(math.exp(-1 / w))}" r="4.5" fill="{c}" stroke="{COL["ink"]}"/>')
    lx, ly = PX + PW + 18, PY + 10
    text(lx, ly, 'α = σ(g_α + c_w):', 12, anchor='start', weight='bold')
    for i, (w, c) in enumerate(zip(WS[::-1], wcols[::-1])):
        y_ = ly + 26 + 42 * i
        poly([(lx, y_), (lx + 30, y_)], c)
        text(lx + 38, y_ + 4, f'w = {w:,} tick{"s" if w > 1 else ""}', 11.5, anchor='start')
        text(lx + 38, y_ + 20, f'c_w = {cw(w):+.2f}', 10.5, anchor='start', fill=COL['soft'])
    y_ = ly + 26 + 42 * 3 + 6
    poly([(lx, y_), (lx + 30, y_)], gcol, 2.6, '7,4')
    text(lx + 38, y_ + 4, 'β = σ(g_β)', 11.5, anchor='start')
    text(lx + 38, y_ + 20, 'write strength, no shift', 10.5, anchor='start', fill=COL['soft'])
    for i, s_ in enumerate(('dots: g = 0, each head at', 'its base window,', 'α = e^(−1/w), τ = w', '',
                            'positive g: keep more,', 'longer window;', 'negative g: forget faster.')):
        text(lx, y_ + 56 + 17 * i, s_, 10.5, anchor='start', fill='#424242')
    # plot 2: the memory window vs g, new and old
    QX, QY, QW, QH = 110, 640, 760, 360
    T0, T1 = -1, 6                        # log10 tau
    H0, H1 = -10, 10
    hx = lambda g: QX + (g - H0) / (H1 - H0) * QW
    ty = lambda t: QY + QH - (math.log10(t) - T0) / (T1 - T0) * QH
    plot_frame(QX, QY, QW, QH, 'the memory window τ: new (solid) vs before (dashed)',
               'gate input g_α', 'τ, ticks (log)',
               [(g, hx(g), f'{g:+d}' if g else '0') for g in range(H0, H1 + 1, 2)],
               [(t, ty(10 ** t), {-1: '0.1', 0: '1', 1: '10', 2: '100', 3: '1K', 4: '10K', 5: '100K', 6: '1M'}[t])
                for t in range(T0, T1 + 1)])
    clip = lambda pts: [(px, min(max(py, QY), QY + QH)) for px, py in pts]
    hs = [H0 + (H1 - H0) * i / N for i in range(N + 1)]
    for w, c in zip(WS, wcols):
        new = [(hx(g), ty(-1 / math.log(sig(g + cw(w))))) for g in hs]
        old = [(hx(g), ty(w / (2 * sig(g)))) for g in hs]
        poly(clip(new), c)
        poly(clip(old), c, 1.8, '6,4')
        out.append(f'<line x1="{QX}" y1="{ty(w / 2)}" x2="{QX + QW}" y2="{ty(w / 2)}" stroke="{c}" stroke-width="0.8" '
                   'stroke-dasharray="1,3"/>')
        text(QX + QW - 6, ty(w / 2) + 14, f'old floor w/2 = {w / 2:g}' if w < 8192 else 'old floor w/2 = 4,096', 10, anchor='end', fill=c)
    yS = ty(65536)
    out.append(f'<line x1="{QX}" y1="{yS}" x2="{QX + QW}" y2="{yS}" stroke="#757575" stroke-width="1" stroke-dasharray="8,3"/>')
    text(QX + 8, yS - 5, 'SAT a_hi: τ > 65,536', 10.5, anchor='start', fill='#616161')
    yL = ty(-1 / math.log(0.01))
    out.append(f'<line x1="{QX}" y1="{yL}" x2="{QX + QW}" y2="{yL}" stroke="#757575" stroke-width="1" stroke-dasharray="8,3"/>')
    text(QX + 8, yL - 5, 'SAT a_lo: α < 0.01 (τ < 0.22)', 10.5, anchor='start', fill='#616161')
    text(QX + QW / 2, QY + QH + 58, 'new: g_α > 0 lengthens, < 0 shortens, without limit either way. before: the window only lengthened past w/2.',
         11, fill='#424242')
    # plot 3: measured, step 350K
    RX, RY, RW, RH = 1010, 640, 500, 360
    M813 = (1.022, 1.021, 0.986, 0.925, 0.726, 0.532, 0.281)
    m813 = (1.0, 0.959, 0.72, 0.661, 0.317, 0.099, 0.024)
    n813 = (0, 0, 0, 0, 5, 7, 10)
    M810 = (1.006, 1.007, 1.004, 0.993, 0.951, 0.89, 0.791)
    m810 = (0.9, 0.9, 0.95, 0.893, 0.775, 0.65, 0.567)
    L0, L1 = -2, 0.5
    by = lambda v: RY + RH - (math.log10(v) - L0) / (L1 - L0) * RH
    bx = lambda b: RX + (b + 0.5) / 7 * RW
    plot_frame(RX, RY, RW, RH, 'measured at step 350K: median window / base, per block',
               'block (1 = nearest the input)', 'median τ / w (log)',
               [(b, bx(b), str(b + 1)) for b in range(7)],
               [(v, by(v), f'{v:g}') for v in (0.01, 0.03, 0.1, 0.3, 0.5, 1, 3)])
    out.append(f'<line x1="{RX}" y1="{by(0.5)}" x2="{RX + RW}" y2="{by(0.5)}" stroke="#616161" stroke-width="1.2" stroke-dasharray="6,3"/>')
    text(RX + 6, by(0.5) + 14, 'old floor (w/2)', 10.5, anchor='start', fill='#616161')
    for b in range(7):
        for dx, M, m, c in ((-9, M810, m810, '#9e9e9e'), (9, M813, m813, gcol)):
            x_ = bx(b) + dx
            out.append(f'<line x1="{x_}" y1="{by(M[b])}" x2="{x_}" y2="{by(m[b])}" stroke="{c}" stroke-width="2"/>')
            out.append(f'<line x1="{x_ - 5}" y1="{by(m[b])}" x2="{x_ + 5}" y2="{by(m[b])}" stroke="{c}" stroke-width="2"/>')
            out.append(f'<circle cx="{x_}" cy="{by(M[b])}" r="5" fill="{c}" stroke="{COL["ink"]}"/>')
        if n813[b]:
            text(bx(b) + 9, by(m813[b]) + 17, f'{n813[b]}/16', 10, fill=COL['ink'])
    for i, (c, s_) in enumerate((('#9e9e9e', 'v810 (old gate)'), (gcol, 'v813 (sigmoid gate)'))):
        out.append(f'<circle cx="{RX + 20}" cy="{RY + RH - 44 + 18 * i}" r="5" fill="{c}" stroke="{COL["ink"]}"/>')
        text(RX + 32, RY + RH - 40 + 18 * i, s_, 11, anchor='start')
    text(RX + RW / 2, RY + RH + 58, 'dot: geometric mean over the 16 heads · whisker: the shortest head · n/16: heads below w/2',
         10.5, fill='#424242')
    # notes
    NX, NY = 1560, 620
    out.append(f'<rect x="{NX}" y="{NY}" width="330" height="420" rx="6" fill="#fafafa" stroke="#9e9e9e" stroke-width="1.2"/>')
    text(NX + 16, NY + 28, 'reading it', 14, anchor='start', weight='bold')
    for i, s_ in enumerate((
            'Each head has a fixed base window w;',
            'the ladder 1 … 8,192 ticks spreads a',
            'block\'s 16 heads over short and long',
            'memory. The gate, per tick and per',
            'position, moves the window away from',
            'w: longer to hold on, shorter to clear.',
            '',
            'By 350K the deep blocks (5–7) have',
            'pushed 22 of their 48 heads below w/2,',
            'the shortest to 0.02 w: windows the old',
            'gate could not reach. Blocks 1–2 stay at',
            'their bases.',
            '',
            'SAT line (log): the share of ticks a gate',
            'is pinned in its flat tail, where it',
            'stops learning. At 350K: forget gate',
            '≤ 0.6% (every block); write gate β',
            'saturates open in block 7 (14%).')):
        text(NX + 16, NY + 54 + 19.5 * i, s_, 12, anchor='start', fill='#424242')
    out.append('</g>')
    out.append('</svg>')


if a.model in ('v531', 'v533'):
    draw_v531()
    raise SystemExit(0)
if a.model in ('v536', 'v538', 'v540', 'v552', 'v564', 'v569', 'v579', 'v583', 'v592'):
    draw_v536()
    raise SystemExit(0)

# ── canvas ────────────────────────────────────────────────────────────────────
out.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
           f'font-family="Helvetica, Arial, sans-serif">')
out.append('<defs><marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
           'orient="auto-start-reverse"><path d="M 0,0 L 10,5 L 0,10 z" fill="#212121"/></marker>'
           '<pattern id="hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
           '<line x1="0" y1="0" x2="0" y2="6" stroke="#757575" stroke-width="1.2"/></pattern></defs>')
out.append(f'<rect width="{W}" height="{H}" fill="#ffffff"/>')
if LMU:
    text(30, 38, 'VLA v498 — one clock tick (40 ms): recurrent CNN + Legendre memories + recall attention', 22,
         anchor='start', weight='bold')
    text(30, 62, 'n_hidden 512 · c_context 384 · 7×7 grid · depth 8 · 3 token streams · 25 Hz · state never reset '
         '(continuous) · 21.3M trainable · state 125,440 register + 100,352 ring values · image / audio encoders: '
         'future', 13, anchor='start', fill='#424242')
elif CASC:
    text(30, 38, 'VLA v502 — one clock tick (40 ms): recurrent CNN + residual EMA cascade + recall attention', 22,
         anchor='start', weight='bold')
    text(30, 62, 'n_hidden 512 · c_context 384 · 7×7 grid · depth 8 · 3 token streams · 25 Hz · RMSnorm reads · '
         'reset at each example · 20.7M trainable · state 50,176 register + 100,352 ring values · image / audio '
         'encoders: future', 13, anchor='start', fill='#424242')
else:
    text(30, 38, 'VLA v499 — one clock tick (40 ms): recurrent CNN with recall attention as its only state', 22,
         anchor='start', weight='bold')
    text(30, 62, 'n_hidden 512 · c_context 384 · 7×7 grid · depth 8 · 3 token streams · 25 Hz · no registers · '
         'ring emptied at each example · 20.3M trainable · state 100,352 ring values · image / audio encoders: future',
         13, anchor='start', fill='#424242')

CY = 340                                  # main path centre line
# ── inputs ────────────────────────────────────────────────────────────────────
ys = (205, 255, 305)
for y, nm in zip(ys, ('text', 'voice', 'image')):
    mux(40, y)
    line([(74, y), (128, y)])
    text(100, y - 6, nm, 10, fill=COL['soft'])
box(130, 180, 150, 150, COL['frozen'], ['tok_embed (frozen)', 'pythia-31m 50304×256', 'shared by 3 streams'],
    hatch=True)
for y in ys:
    line([(280, y), (318, y)])
box(320, 180, 40, 150, COL['rep'], ['RMS · replicate 1×1→7×7'], size=11, vertical=True)

box(40, 395, 90, 44, COL['media'], ['audio', '16 kHz'])
line([(130, 417), (158, 417)])
box(160, 395, 150, 44, COL['mel'], ['log-mel (fixed)', '64 mels · 10 ms hop'])
line([(310, 417), (328, 417)])
box(330, 400, 36, 34, COL['norm'], ['RMS'], size=10)

# ── concat, ctx_cat, ContextCNN, linout ───────────────────────────────────────
CX, CW = 500, 48
box(CX, 150, CW, 900 if LMU else 760 if CASC else 510, COL['cat'], [f'concat  {CAT[0]} = {CAT[1]}'],
    size=12, vertical=True)
for y, s in zip(ys, ('256×7×7', '', '')):
    line([(360, y), (CX, y)])
line([(366, 417), (CX, 417)])
text(430, 410, 'audio grid 256×7×7', 10, fill=COL['soft'])
box(40, 470, 90, 44, COL['media'], ['frame', '2 fps · 3×224×224'])
line([(130, 492), (158, 492)])
box(160, 470, 150, 44, COL['frozen'], ['ResNet-50 (frozen)', 'a1_in1k'], hatch=True)
line([(310, 492), (328, 492)])
box(330, 475, 36, 34, COL['norm'], ['RMS'], size=10)
line([(366, 492), (CX, 492)])
text(430, 485, 'image grid 2048×7×7', 10, fill=COL['soft'])
text(430, ys[0] - 6, 'token grids', 10, fill=COL['soft'])

line([(CX + CW, CY), (578, CY)])
box(580, 220, 40, 240, COL['lin'], [f'ctx_cat 1×1 {CAT[1]}→384'], vertical=True)
x = 660
line([(620, CY), (x, CY)])
for k in range(8):
    box(x, 250, 36, 180, COL['cnn'])
    if k < 7:
        line([(x + 36, CY), (x + 58, CY)])
    x += 58
text(660 + (58 * 8 - 22) / 2, 236, 'ContextCNN: 8 × (conv 3×3 + BN + ReLU), 384→384', 13, weight='bold')
text(660 + (58 * 8 - 22) / 2, 452, '384×7×7 throughout', 11, fill=COL['soft'])
LX = x
line([(x - 22, CY), (LX, CY)])
box(LX, 220, 40, 240, COL['lin'], ['linout 3×3 384→512'], vertical=True)
BX = LX + 110                             # the linout output bus
line([(LX + 40, CY), (BX, CY)], arrow=False)
dot(BX, CY)
text(BX - 8, CY - 8, 'x = 512×7×7', 10, anchor='end', fill=COL['soft'])

# ── decoders, lmhead, sampling ────────────────────────────────────────────────
DX = BX + 70
rows = ((200, 'text_dec', 'THINK'), (CY, 'voc_dec', 'HEAR'), (480, 'img_dec', 'SEE'))
line([(BX, rows[0][0]), (BX, rows[2][0])], arrow=False)
HX = DX + 220
for y, nm, kind in rows:
    line([(BX, y), (DX, y)])
    text(DX + 80, y - 42, nm, 12, weight='bold')
    xx = DX
    for lab in ('3×3 7→5', '3×3 5→3', '3×3 3→1'):
        box(xx, y - 32, 34, 64, COL['dec'], [lab], size=10, vertical=True)
        if xx < DX + 120:
            line([(xx + 34, y), (xx + 60, y)])
        xx += 60
    line([(xx - 26, y), (HX, y)])
box(HX, 150, 44, 380, COL['frozen'], ['lmhead 256→50304 (frozen, shared)'], hatch=True, vertical=True)
SX = HX + 90
for y, nm, kind in rows:
    line([(HX + 44, y), (SX, y)])
    box(SX, y - 28, 104, 56, COL['smp'], ['softmax', f'sample · {kind}'])
# feedback: each stream's sample is its next input
for i, (y, nm, kind) in enumerate(rows):
    top = 114 - 13 * i                      # nested: THINK innermost, SEE outermost (no crossings)
    xr = SX + 104 + 18 + 16 * i
    xl = 34 - 7 * i
    line([(SX + 104, y), (xr, y), (xr, top), (xl, top), (xl, ys[i]), (40, ys[i])])
text(SX - 300, 82, 'each stream\'s sample → its next input (training: the dataset\'s)', 11, fill=COL['soft'])

# ── recall attention ──────────────────────────────────────────────────────────
AY = 585
EX = 1120                                 # the entry write, fed from the bus
box(EX, AY, 66, 52, COL['attn'], ['entry', '1×1 768→2'], size=11)
line([(BX, CY), (BX, AY + 26), (EX + 68, AY + 26)])
text(EX + 33, AY + 68, 'token grid + x', 9.5, fill=COL['soft'])
RX, RW = 850, 250                         # the ring
out.append(f'<rect x="{RX}" y="{AY}" width="{RW}" height="52" fill="#fff3e0" stroke="{COL["ink"]}" stroke-width="1.2"/>')
for k in range(1, 16):
    out.append(f'<line x1="{RX + k * RW / 16}" y1="{AY}" x2="{RX + k * RW / 16}" y2="{AY + 52}" stroke="#bdbdbd"/>')
text(RX + RW / 2, AY - 8, 'RING: last 1024 entries of 2×7×7 (fixed size)', 11, weight='bold')
text(RX + 18, AY + 66, 'oldest', 9.5, fill=COL['soft'])
text(RX + RW - 18, AY + 66, 'newest', 9.5, fill=COL['soft'])
line([(EX, AY + 26), (RX + RW + 2, AY + 26)])
box(630, AY - 6, 200, 64, COL['attn'], ['recall attention (MQA)', 'k = K·e (no age) · v = V·e + V′·e_next',
                                        '8 heads × 64 · q: token + newest'], size=11)
line([(RX, AY + 26), (832, AY + 26)])
box(578, AY + 9, 36, 34, COL['rep'], ['RMS'], size=10)
line([(630, AY + 26), (616, AY + 26)])
line([(578, AY + 26), (CX + CW + 2, AY + 26)])
text(596, AY - 2, 'recall grid', 10, fill=COL['soft'])


# ── Legendre memories and the copy ────────────────────────────────────────────
def lmu_group(y0, theta, secs, names):
    out.append(f'<rect x="640" y="{y0}" width="560" height="160" rx="6" fill="#fffde7" stroke="#9e9e9e" '
               f'stroke-dasharray="6,4"/>')
    text(656, y0 + 20, f'Legendre memory · order 2 · window {theta} ticks ({secs})', 12, anchor='start',
         weight='bold')
    text(656, y0 + 37, 'per channel m ← A·m + B·x · A 2×2, B 2×1 fixed · 2 × 512×7×7', 10.5,
         anchor='start', fill='#424242')
    fx, fys = 930, (y0 + 50, y0 + 104)
    cx, cy = 1120, y0 + 96
    out.append(f'<circle cx="{cx}" cy="{cy}" r="25" fill="{COL["lmu"]}" stroke="{COL["ink"]}" stroke-width="1.2"/>')
    text(cx, cy - 2, 'A·m', 11, weight='bold')
    text(cx, cy + 12, '+ B·x', 10)
    line([(BX, cy), (cx + 27, cy)])
    line([(cx - 25, cy), (1030, cy)], arrow=False)
    reads = []
    for i, (nm, fy) in enumerate(zip(names, fys)):
        flop(fx, fy, nm, size='')
        line([(1030, cy), (1030, fy + 23), (fx + 66, fy + 23)])            # A·m + B·x -> D
        bx = 912 - 14 * i                                                   # Q -> the update
        line([(bx, fy + 16), (bx, y0 + 154), (cx, y0 + 154), (cx, cy + 27)], dash=True, color='#757575')
        reads.append((fx, fy + 16, bx))
    return reads


def cascade():
    """v502: DFF_1 an EMA of x over 512 ticks, DFF_2 the residual x - S_1 (S_1: DFF_1 as just written)."""
    y0 = 668
    out.append(f'<rect x="640" y="{y0}" width="560" height="236" rx="6" fill="#fffde7" stroke="#9e9e9e" '
               f'stroke-dasharray="6,4"/>')
    text(656, y0 + 20, 'residual cascade (Laplacian pyramid) · 2 × 512×7×7', 12, anchor='start', weight='bold')
    text(656, y0 + 88, 'DFF_1: r ← r + (x − r)/512', 11, anchor='start')
    text(656, y0 + 104, 'EMA, window 512 ticks (20.5 s)', 10.5, anchor='start', fill='#424242')
    text(656, y0 + 204, 'DFF_2: r ← x − S_1', 11, anchor='start')
    text(656, y0 + 220, 'residual copy (window 1)', 10.5, anchor='start', fill='#424242')
    fx = 930
    f1, f2 = y0 + 40, y0 + 156                     # the two flip-flops' tops
    c1y = f1 + 23                                  # EMA circle, on DFF_1's D line
    out.append(f'<circle cx="1120" cy="{c1y}" r="25" fill="{COL["lmu"]}" stroke="{COL["ink"]}" stroke-width="1.2"/>')
    text(1120, c1y - 2, 'EMA', 11, weight='bold')
    text(1120, c1y + 12, '/512', 10)
    line([(BX, c1y), (1147, c1y)])
    line([(1095, c1y), (fx + 66, c1y)])            # S_1 -> DFF_1's D
    flop(fx, f1, 'DFF_1', size='')
    line([(912, f1 + 16), (912, f1 + 64), (1120, f1 + 64), (1120, c1y + 27)], dash=True, color='#757575')
    s2y = f2 + 23                                  # subtractor, on DFF_2's D line
    out.append(f'<circle cx="1120" cy="{s2y}" r="15" fill="#ffffff" stroke="{COL["ink"]}" stroke-width="1.2"/>')
    text(1120, s2y + 6, '−', 18, weight='bold')
    line([(BX, s2y), (1137, s2y)])
    dot(1050, c1y)
    line([(1050, c1y), (1050, s2y - 40), (1120, s2y - 40), (1120, s2y - 17)])   # S_1 into the subtractor
    text(1056, s2y - 46, 'S_1', 10.5, anchor='start', fill=COL['soft'])
    line([(1105, s2y), (fx + 66, s2y)])
    flop(fx, f2, 'DFF_2', size='')
    line([(BX, AY + 26), (BX, s2y)], arrow=False)
    return [(fx, f1 + 16, 912), (fx, f2 + 16)]


reads = []
if CASC:
    reads += cascade()
if LMU:
    reads += lmu_group(668, 4096, '164 s', ('DFF_1', 'DFF_2'))
    reads += lmu_group(836, 64, '2.6 s', ('DFF_3', 'DFF_4'))
    flop(930, 1012, 'DFF_5', size='')
    text(1012, 1024, 'copy (window 1): r ← x', 11, anchor='start', weight='bold')
    line([(BX, 1035), (996, 1035)])
    reads.append((930, 1028))
    line([(BX, AY + 26), (BX, 1035)], arrow=False)
for k, (qx, qy, *bx) in enumerate(reads):                 # Q -> norm -> concat
    nx = 590
    line([(qx, qy), (nx + 36, qy)])
    if bx:
        dot(bx[0], qy)
    box(nx, qy - 13, 36, 26, COL['rep'] if CASC else COL['norm'], ['RMS' if CASC else 'norm'], size=9.5)
    line([(nx, qy), (CX + CW + 2, qy)])

# ── legend (lower left) ───────────────────────────────────────────────────────
LY = 560
out.append(f'<rect x="30" y="{LY}" width="440" height="{490 if LMU else 504 if CASC else 386}" rx="8" fill="#fafafa" stroke="#bdbdbd"/>')
text(48, LY + 26, 'Legend', 14, anchor='start', weight='bold')
items = [(COL['frozen'], True, 'frozen: embedding / lmhead (pythia-31m), ResNet-50'),
         (COL['rep'], False, 'RMS norm (per sample, per position) · replicate' if CASC else
          'RMS norm · replicate 1×1 → 7×7'),
         (COL['cat'], False, 'channel concatenation'),
         (COL['lin'], False, 'conv 1×1 / 3×3 (linear): ctx_cat, linout'),
         (COL['cnn'], False, 'conv 3×3 + BatchNorm + ReLU'),
         (COL['dec'], False, 'decoder convs 7→5→3→1 (linear)'),
         (COL['smp'], False, 'softmax + sample (+ <NUL> logit)'),
         (COL['attn'], False, 'recall attention: entry write, MQA read'),
         ('#fff3e0', False, 'ring of W = 1024 entries (fixed-size state)' if LMU else
          'ring of W = 1024 entries (fixed size), emptied per example' if CASC else
          'ring of W = 1024 entries: the whole state, emptied per example')]
if CASC:
    items += [(COL['lmu'], False, 'EMA r ← r + (x − r)/W, W = 512 ticks'),
              ('#ffffff', False, '(−) subtractor: x minus the EMA as just written')]
if LMU:
    items += [(COL['lmu'], False, 'Legendre update m ← A·m + B·x (fixed A, B)'),
              (COL['norm'], False, 'read scale 1/σ_k (running RMS)')]
items += [(COL['mel'], False, 'fixed DSP: log-mel'),
          ('#ffffff', False, 'media input: video frame (2 Hz), sound (16 kHz)')]
for i, (c, h, s) in enumerate(items):
    y = LY + 48 + 28 * i
    box(48, y, 26, 18, c, hatch=h, rx=2)
    text(86, y + 13, s, 12, anchor='start')
y = LY + 48 + 28 * len(items)
if REGS:
    flop(48, y + 2, '', size='')
    text(124, y + 22, 'D flip-flop register, clocked every tick', 12, anchor='start')
    text(124, y + 38, '(never reset: --continuous)' if LMU else '(reset to 0 at each example)', 11,
         anchor='start', fill=COL['soft'])
    y += 64
else:
    y += 4
line([(48, y), (80, y)])
text(86, y + 4, 'data / state path', 12, anchor='start')
if REGS:
    line([(250, y), (282, y)], dash=True, color='#757575')
    text(288, y + 4, 'old state into the update', 12, anchor='start')

out.append('</svg>')
open(a.out or f'docs/figures/vla_{NAME}.svg', 'w').write('\n'.join(out))

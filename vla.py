#!/usr/bin/env python3
# vla.py -- Vision-Language-Action recurrent CNN (text-only core)
# Silicon Perception Inc.
#
# Each step the current token is embedded, broadcast over an SxS grid and concatenated with
# the K DFF registers; one 1x1 conv (ctx_cat) reads that concat into a conv chain
# (ContextCNN), a 1x1 (linout; --linout_kernel K: KxK) projects the result back to register
# width, and the registers are written as a Laplacian-pyramid cascade: register k blends
# toward what registers 1..k-1 missed, at its own rate 1/W_k. The text decoder reads the
# layer output to next-token logits through a frozen, borrowed lm_head. No attention, no
# positional encoding.
#
# Images: a frozen ResNet-50 turns a 224x224 crop of the image into a [2048, 7, 7] feature map
# that is concatenated with the token grid. An image-caption example is the caption alone,
# the image being the prompt; the image is present at every token, seen through a fresh
# random 224x224 crop each token:
# a close-up at native resolution (only an image with a side under 224 is scaled up, uniformly,
# to fill the crop) or, for --full_crops of them, a full view of the whole image scaled so its
# shorter side is 224; text-only rows get a zero image map.
#
# Built to be extended: the input side is a LIST of grids concatenated in front of ctx_cat, and
# the text readout is a self-contained decoder module that other decoders (e.g. actions) can
# sit beside.

import argparse
import bisect
import collections
import statistics
import contextlib
import copy
import datetime
import glob
import io
import itertools
import shutil
import textwrap
import traceback
import json
import math
import os
import queue
import random
import re
import subprocess
import signal
import sys
import threading
import time
_T0 = time.time()           # STARTUP: wall clock from here to the first training step
import zlib

import numpy as np
import torch ; print('torch', torch.__version__)
import torch.nn as nn
from torch.nn import functional as F

_DATA = os.environ.get('VLA_DATA', '/data')   # root of the local corpora and features (prep scripts write here)

NUL_TEXT = '<NUL>'          # how _NULL renders where it is named (GEN prompts, sample panel)
DOT_TEXT = '\xb7'           # how any other unprintable character renders
_ESCAPES = {'\n': '\\n', '\t': '\\t', '\r': '\\r'}

_GEN_SAMPLE = 300           # tokens in each periodic GEN sample (--n is for --generate)
_GENI_LEN = 100             # token cap on each GENI caption
_SAMPLE_CELLS = 10          # crop thumbnails in the TRAIN sample window (<NUL> + 9 tokens)
# Every example -- a text document or an image caption -- is <NUL> then its tokens: the first
# step reads _NULL, a "blink": a zero token grid AND a zero image grid for every row, text or
# image, and predicts the first token (so a caption's first token is predicted before its image
# is seen). The state resets there unless --continuous covers the example's kind. There are no START/END tokens, so the
# model never predicts the end of an example and generation is one continuous stream.
_NULL = -1
_PAD = -2                    # --clock_hz: a tick where nothing was said -- no token (a zero token
                             # grid) but, unlike the _NULL blink, the picture and sound stay on
_NUL_ID = None               # --clock_hz: the output id of <NUL> (the tokenizer's first unused
                             # embedding row), bound when the model is built; None = no <NUL> head
_SIL = None                  # --clock_hz: the target of a tick where nothing was said -- _NUL_ID
                             # with a <NUL> head, else -100 (--inner_voice: no loss on that tick)

# Held-out eval protocol constants (tools/score.py and PLAN.txt's reference table use the same
# selection). Pinned, not exposed: changing one makes EVAL lines incomparable with history.
_EVAL_MINLEN = 512          # documents shorter than this (in tokens) are skipped ...
_EVAL_MINLEN_SHORT = {'simplestories': 128}   # ... except on short-document corpora
_EVAL_MAXLEN = 1024         # and each is clipped to this many
_EVAL_BATCH = 50           # rows per eval forward chunk (larger chunks of long documents ran out of GPU memory on a --convdelta model)
_EVAL_THRESH = 20.0         # a document with ANY token above this many nats is "runaway"


def _eval_minlen(corpus):
    if corpus in _IMAGE_DATASETS or corpus in _VIDEO_DATASETS:
        return 1                    # captions are short; every held-out caption counts
    return _EVAL_MINLEN_SHORT.get(corpus, _EVAL_MINLEN)


# Image-caption corpora: a local directory of parquet files (see tools/img_prep.py,
# tools/caption_prep.py) with an encoded 'image', an 'id', a 'class' and the caption column(s).
_IMAGE_DATASETS = {
    'imagenet21k': dict(dir=_DATA + '/imagenet21k_recap', caption='recaption',    # synthetic
                        eval_group0=True),   # its eval set reads only row group 0 per file
    'redcaps':     dict(dir=_DATA + '/redcaps5m', caption='caption'),     # Reddit post titles
    'redcaps25':   dict(dir=_DATA + '/redcaps5m_25', caption='caption'),  # its first 25 shards
    'coco':        dict(dir=_DATA + '/coco_captions', caption='caption'), # 5 human captions/image
    # Wikipedia images: one example = the human caption, a newline, the Gemini description
    'wit':         dict(dir=_DATA + '/wit_1m_recap', caption=('caption', 'gemini_caption')),
    # wit filtered (tools/wit_score.py, tools/wit_filter.py): fineweb-edu classifier >= 2.5 on
    # the example text AND CLIP ViT-L/14 image-vs-human-caption >= 0.25
    'witq':        dict(dir=_DATA + '/witq', caption=('caption', 'gemini_caption')),
}


def _caption_cols(cfg):
    """An image corpus's caption column(s), as a list."""
    c = cfg['caption']
    return [c] if isinstance(c, str) else list(c)


def _caption_of(row, cfg):
    """The example text of a row: its caption columns' non-empty values, one per line."""
    return '\n'.join(t for t in ((row[c] or '').strip() for c in _caption_cols(cfg)) if t)

# --imagine: text-to-image models that invent the pictures of text rows, as
# key -> (hub repo, denoising steps, guidance scale); any other diffusers repo runs 1 step, no CFG
_IMAGINE_MODELS = {
    'sd-turbo':    ('stabilityai/sd-turbo', 1, 0.0),
    'sdxl-turbo':  ('stabilityai/sdxl-turbo', 1, 0.0),
    'sana-sprint': ('Efficient-Large-Model/Sana_Sprint_0.6B_1024px_diffusers', 2, 4.5),
}

# Captioned-video corpora (tools/video_prep.py): local parquet, one row per video, with JPEG
# frames at 'fps' (short side 224), Kyutai Mimi audio codes (12.5 Hz) and the caption timeline
# 'events' = [[start_s, end_s, kind, text]] ('act' scene activity, 'say' speech segment, 'cap'
# clip caption). Phase A (token-clocked): one step per caption token as for text; each token
# is placed in media time inside its event and the step that predicts it sees the frame and
# the last _AUD_WIN Mimi frames of sound at that time. train/eval: file globs; eval None =
# the id-hash held-out 1/_HOLDOUT_MOD of the training files.
_VIDEO_DATASETS = {
    'finevideo': dict(dir=_DATA + '/finevideo_feat', train='train-*.parquet', eval=None),
    'valor':     dict(dir=_DATA + '/valor_feat', train='train-*.parquet', eval='test-*.parquet'),
}                           # valor: deprecated 2026-10-17 (25k short clips, over-repeated)
_VID_EVAL_CLIPS = 64        # held-out videos per video eval corpus (decoded frames stay in RAM) ...
_VID_EVAL_MAXLEN = 512      # ... each its opening window of at most this many tokens
_VID_EVAL_SPAN = 60.0       # ... (--clock_hz: of at most this many seconds; 120 until v448)
_VID_EVAL_MINTOK = 20       # ... with at least this many caption tokens
_VID_MAXTOK = 2048          # a longer video example is a random window of whole events ...
_VID_MAXSPAN = 600.0        # ... that also spans at most this many seconds of media
_AUD_RATE = 12.5            # audio grid cells per second (a Mimi frame, 80 ms)
_AUD_DIM = 512              # Mimi latent width
_AUDIO_ENCODERS = {'mimi': 'kyutai/mimi',      # frozen; codes -> [512, T] latents
                   'quartznet': 'nvidia/stt_en_quartznet15x5',   # frozen; 16 kHz sound -> [1024, T]
                   'logmel': None}               # fixed DSP, no weights; 16 kHz sound -> [256, S, S]
_LM_MELS, _LM_FR = 64, 4    # logmel: 64 mels x 4 frames of 10 ms per grid cell (40 ms; 1.96 s at S=7)
_LM_NFFT, _LM_WIN, _LM_HOP = 512, 400, 160
_AUD_DIMS = {'mimi': _AUD_DIM, 'quartznet': 1024, 'logmel': _LM_MELS * _LM_FR}
_WAV_ENCODERS = ('quartznet', 'logmel')   # read the clean 16 kHz soundtrack (the sound buffers)
# logmel: per-mel mean / std of log power over 4.1M non-silent frames of 200 FineVideo soundtracks
_LM_MU = [
    -5.557, -4.207, -4.062, -3.739, -4.051, -4.060, -4.423, -4.360, -4.623, -4.697, -5.034,
    -5.224, -5.591, -5.875, -6.169, -6.390, -6.590, -6.815, -6.938, -7.172, -7.236, -7.373,
    -7.503, -7.507, -7.650, -7.706, -7.752, -7.803, -7.881, -7.845, -7.936, -7.975, -8.078,
    -8.181, -8.373, -8.464, -8.519, -8.612, -8.580, -8.592, -8.649, -8.758, -8.955, -9.102,
    -9.232, -9.337, -9.437, -9.543, -9.703, -9.925, -10.126, -10.346, -10.533, -10.756, -10.946,
    -11.077, -11.208, -11.324, -11.416, -11.497, -11.598, -11.764, -12.153, -12.838]
_LM_SD = [
    3.774, 3.627, 3.621, 3.570, 3.593, 3.608, 3.646, 3.685, 3.740, 3.777, 3.801, 3.801, 3.811,
    3.825, 3.807, 3.757, 3.726, 3.683, 3.655, 3.640, 3.627, 3.612, 3.613, 3.600, 3.600, 3.608,
    3.622, 3.611, 3.616, 3.593, 3.587, 3.585, 3.579, 3.567, 3.572, 3.557, 3.555, 3.582, 3.599,
    3.624, 3.652, 3.631, 3.600, 3.563, 3.557, 3.587, 3.628, 3.642, 3.652, 3.626, 3.612, 3.617,
    3.633, 3.636, 3.662, 3.667, 3.694, 3.688, 3.690, 3.649, 3.660, 3.673, 3.692, 3.669]
# --audio_encoder quartznet: NVIDIA's QuartzNet 15x5 CTC speech recognizer (NGC, CC-BY-4.0), all
# 1-D separable convs; its 1024-wide C3 features (50 Hz) of the clean soundtrack, which the
# sidecar corpus holds (tools/audio_prep.py) as 16 kHz FLAC joined to the video rows by id
_QN_URL = ('https://api.ngc.nvidia.com/v2/models/nvidia/nemo/stt_en_quartznet15x5/versions/'
           '1.0.0rc1/files/stt_en_quartznet15x5.nemo')
_QN_DIR = _DATA + '/huggingface/quartznet'
_QN_SR = 16000
_QN_HOP = int(_QN_SR / _AUD_RATE)      # samples per audio grid cell (1280)
_QN_WIN = 8 * _QN_SR        # each grid is computed from the last 8 s heard (it looks both ways)
_QN_FRAMES = 4              # quartznet: sound heard is counted in its 20 ms frames, 4 per grid cell
_AUD_SIDECAR = {'finevideo': _DATA + '/finevideo_audio'}
_VCAP_SIDECAR = {'finevideo': _DATA + '/finevideo_vcap'}   # --fifo3: visual captions (tools/vcap_prep.py)
_ALIGN_SIDECAR = {'finevideo': _DATA + '/finevideo_align'}  # --speech_align: word times (tools/align_prep.py)
_VCAP_SAME = 0.6             # --fifo3: a caption whose word overlap (Jaccard) with one of the last 3
                             # kept exceeds this repeats it and is dropped

_IMAGE_ENCODERS = {'resnet50': 'timm/resnet50.a1_in1k'}   # frozen; [3,224,224] -> [2048,7,7]
_IMG_BANK = 1024            # image canvas side; larger images keep their central 1024x1024
_IMG_IN = 224               # crop side = encoder input side
_IMG_MEAN = (0.485, 0.456, 0.406)
_IMG_STD = (0.229, 0.224, 0.225)


# ── tokenizer ─────────────────────────────────────────────────────────────────
# The vocabulary, token embedding and lm_head are borrowed from a pretrained causal LM and
# frozen; the CNN meets them through the ctx_cat read on the way in and the decoder on the
# way out.

_TOKENIZERS = {
    'pythia14m':  'EleutherAI/pythia-14m',       # hidden 128, vocab 50304
    'pythia31m':  'EleutherAI/pythia-31m',       # hidden 256, vocab 50304
    'pythia70m':  'EleutherAI/pythia-70m',       # hidden 512, vocab 50304
    'pythia160m': 'EleutherAI/pythia-160m',      # hidden 768, vocab 50304
    'tiny8m':     'roneneldan/TinyStories-8M',   # hidden 256, vocab 50257 (tied embed/head)
    'byte':       None,                          # UTF-8 bytes: vocab 256, own embed/head (trained)
    'words':      None,                          # --word_vocab words + bytes: own tied embed/head (trained)
}
_BYTE_WIDTH = 256           # --tokenizer byte / words: the embedding / lm_head width


class HFTokenizer:
    """A pretrained BPE tokenizer (its vocabulary, embedding and lm_head are borrowed)."""

    def __init__(self, repo, vocab_size):
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(repo, clean_up_tokenization_spaces=False)   # BPE: never applied
        self.tok.model_max_length = int(1e12)   # recurrent: no context window, never truncate
        self.vocab_size = vocab_size            # the embedding's rows, not len(tokenizer)

    def encode(self, text): return self.tok.encode(text, add_special_tokens=False)
    def decode(self, ids):  return self.tok.decode(ids)


class ByteTokenizer:
    """--tokenizer byte: UTF-8 bytes as the vocabulary (256 ids, no merges, nothing borrowed)."""

    vocab_size = 256

    def __init__(self):
        self.tok = self                         # (len(model.tok.tok): the ids the tokenizer uses)

    def __len__(self): return 256
    def encode(self, text): return list(text.encode('utf-8'))
    def decode(self, ids):  return bytes(int(i) & 255 for i in ids).decode('utf-8', errors='replace')


class WordTokenizer:
    """--tokenizer words: whole words from a list (--word_vocab , tools/word_vocab.py: the words people know by an age,
    from an age-of-acquisition study), every other character as its UTF-8 bytes. Lossless. Ids: 0..255 the bytes, 256
    <cap> (the next word starts with a capital), 257 <nosp> (the next word has no space before it: a word token
    is ' word'), then the clitics ('s 't 're 've 'll 'd 'm n't, with ' and ’, written right after the word before:
    don't = do n't, can't = can 't), then the words. A word is a token when it is in the list, lowercase or
    capitalized (The = <cap> the); otherwise it is spelled in bytes, its space too.

    unk (--word_unk): closed, lossy. Only the words, <cap>, the clitics and the bytes . , ? ! and newline are written;
    every word not in the list and every run of other characters (digits, other punctuation, other scripts) is one
    placeholder, the byte SUB (0x1A, ASCII's substitute character); every word not in the list and every number (or
    run of other-script letters) is a placeholder, a run of them one; other punctuation and symbols (" ( ) - : ;) are
    dropped; spaces are implied (a word is ' word', <nosp> is never written), a run of newlines is one, a clitic
    after a placeholder goes with it. Decoded: _ for SUB.

    lower (--word_lower): the text is lowercased first, so <cap> is never written (ALL CAPS words become words);
    decoded in lower case.

    numbers (--word_numbers): numbers written in digits are spelled out first (9 -> nine, 1,250 -> one thousand two
    hundred fifty, 3.14 -> three point one four, 21st -> twenty first, 1999 -> nineteen ninety nine, 2024 -> twenty
    twenty four, 007 -> zero zero seven); more than 15 digits stays a placeholder. The number words are a fixed
    block of tokens after the clitics (_NUMW, whether or not the list has them: aoa7 lacks twenty), then the list.

    digits (--word_digits, with unk): the digits 0-9 are written as their bytes, not placeholders: a decimal point
    between digits stays, a thousands comma goes (1,250.50 -> 1250.50), an ordinal ending goes (21st -> 21)."""

    CAP, NOSP, SUB = 256, 257, 0x1A
    _ONES = ('zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen '
             'seventeen eighteen nineteen').split()
    _TENS = 'x x twenty thirty forty fifty sixty seventy eighty ninety'.split()
    _BIG = ((10 ** 12, 'trillion'), (10 ** 9, 'billion'), (10 ** 6, 'million'), (1000, 'thousand'))
    _ORD = dict(one='first', two='second', three='third', five='fifth', eight='eighth', nine='ninth', twelve='twelfth')
    _NUMW = (_ONES + _TENS[2:] + ['hundred', 'thousand', 'million', 'billion', 'trillion', 'point', 'oh'] +
             ['first', 'second', 'third', 'fourth', 'fifth', 'sixth', 'seventh', 'eighth', 'ninth', 'tenth',
              'eleventh', 'twelfth'] + [w + 'th' for w in _ONES[13:]] + [w[:-1] + 'ieth' for w in _TENS[2:]] +
             ['hundredth', 'thousandth', 'millionth', 'billionth', 'trillionth'])
    _NUM = re.compile(r'(?<![\d])(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?(?:(st|nd|rd|th|ST|ND|RD|TH)(?![A-Za-z]))?')
    _BASIC = frozenset('.,?!')
    _PAT = re.compile(r"( ?)([A-Za-z]+)|(['’](?:s|t|re|ve|ll|d|m))(?![A-Za-z])|([^A-Za-z'’ ]+|.)", re.S)

    def __init__(self, path, unk=False, lower=False, numbers=False, digits=False):
        self.unk, self.lower, self.numbers, self.digits = bool(unk), bool(lower), bool(numbers), bool(digits)
        if not os.path.isabs(path):
            path = os.path.join(os.path.dirname(os.path.abspath(__file__)), path)
        d = json.load(open(path))
        self.clitics, self.words = list(d['clitics']), list(d['words'])
        self.c0 = 258
        self.numw = list(self._NUMW) if self.numbers else []
        self.n0 = self.c0 + len(self.clitics)
        self.w0 = self.n0 + len(self.numw)
        self.cid = {c: self.c0 + i for i, c in enumerate(self.clitics)}
        self.wid = {w: self.w0 + i for i, w in enumerate(self.words)}
        self.wid.update({w: self.n0 + i for i, w in enumerate(self.numw)})   # (the list's copy goes unused)
        self.vocab_size = self.w0 + len(self.words)
        self.tok = self                         # (len(model.tok.tok): the ids the tokenizer uses)
        self.path = path

    def __len__(self): return self.vocab_size

    def _word(self, sp, w):
        """A word (with its space sp) as ids, None when it is not a token."""
        k = w.lower()
        i = self.wid.get(k)
        if i is None or not (w == k or w == k[0].upper() + k[1:]):
            return None
        return ([] if sp or self.unk else [self.NOSP]) + ([self.CAP] if w != k else []) + [i]

    def _put(self, out, i):
        """unk: append i, a placeholder or newline only when it does not repeat the one before."""
        if not (i in (self.SUB, 10) and out and out[-1] == i):
            out.append(i)

    @classmethod
    def _card(cls, n):
        """n < 10**15 in words."""
        if n < 20:
            return [cls._ONES[n]]
        if n < 100:
            return [cls._TENS[n // 10]] + (cls._card(n % 10) if n % 10 else [])
        if n < 1000:
            return cls._card(n // 100) + ['hundred'] + (cls._card(n % 100) if n % 100 else [])
        for v, w in cls._BIG:
            if n >= v:
                return cls._card(n // v) + [w] + (cls._card(n % v) if n % v else [])

    def _spell(self, m):
        i, frac, ordn = m.group(1), m.group(2), m.group(3)
        d = i.replace(',', '')
        if len(d) > 15:
            return m.group(0)
        n = int(d)
        if len(d) > 1 and d[0] == '0':
            w = [self._ONES[int(c)] for c in d]                        # 007
        elif len(d) == 4 and not frac and not ordn and i == d and (1100 <= n < 2000 or 2010 <= n < 2100):
            hi, lo = divmod(n, 100)                                     # a year: nineteen ninety nine
            w = self._card(hi) + (['hundred'] if lo == 0 else ['oh'] + self._card(lo) if lo < 10 else self._card(lo))
        else:
            w = self._card(n)
        if frac:
            w += ['point'] + [self._ONES[int(c)] for c in frac]
        elif ordn:
            t = w[-1]
            w[-1] = self._ORD.get(t) or (t[:-1] + 'ieth' if t.endswith('y') else t + 'th')
        return ' ' + ' '.join(w) + ' '

    def encode(self, text):
        if self.numbers:
            text = self._NUM.sub(self._spell, text)
        if self.lower:
            text = text.lower()
        if self.unk:
            return self._encode_unk(text)
        out, pos, n = [], 0, len(text)
        while pos < n:
            m = self._PAT.match(text, pos)
            pos = m.end()
            if m.group(2):
                sp, w = m.group(1), m.group(2)
                if w[-1] in 'nN' and len(w) > 1 and text[pos:pos + 2] in ("'t", '’t') and \
                        not text[pos + 2:pos + 3].isalpha():
                    ids = self._word(sp, w[:-1])     # do n't (is n't, ...); can't = can 't
                    if ids is not None and w[-1] == 'n':
                        out += ids + [self.cid['n' + text[pos] + 't']]
                        pos += 2
                        continue
                ids = self._word(sp, w)
                out += ids if ids is not None else list((sp + w).encode('utf-8'))
            elif m.group(3):
                out.append(self.cid[m.group(3)])
            else:
                out += list(m.group(4).encode('utf-8'))
        return out

    def _encode_unk(self, text):
        out, pos, n = [], 0, len(text)
        while pos < n:
            m = self._PAT.match(text, pos)
            pos = m.end()
            if m.group(2):
                sp, w = m.group(1), m.group(2)
                if self.digits and not sp and out and 48 <= out[-1] <= 57 and w.lower() in ('st', 'nd', 'rd', 'th'):
                    continue                                   # 21st -> 21
                if w[-1] == 'n' and len(w) > 1 and text[pos:pos + 2] in ("'t", '’t') and \
                        not text[pos + 2:pos + 3].isalpha():
                    ids = self._word(sp, w[:-1])     # do n't
                    if ids is not None:
                        out += ids + [self.cid['n' + text[pos] + 't']]
                        pos += 2
                        continue
                ids = self._word(sp, w)
                if ids is None:
                    self._put(out, self.SUB)
                else:
                    out += ids
            elif m.group(3):
                if not out or out[-1] != self.SUB:   # Zoë's: one placeholder
                    out.append(self.cid[m.group(3)])
            else:
                g = m.group(4)
                for j, c in enumerate(g):
                    inner = c in '.,' and 0 < j < len(g) - 1 and g[j - 1] in '0123456789' and g[j + 1] in '0123456789'
                    if self.digits and c in '0123456789':
                        k = m.start(4) + j
                        joined = text[k - 1] in '0123456789' or (text[k - 1] in '.,' and text[k - 2:k - 1].isdigit())
                        if not joined and out and (48 <= out[-1] <= 57 or
                                                   (out[-1] == 46 and len(out) > 1 and 48 <= out[-2] <= 57)):
                            out.append(32)                     # two numbers: 10 20, 555-1234, it was 5. 6 more
                        out.append(ord(c))
                    elif c in self._BASIC:
                        if not inner or (self.digits and c == '.'):
                            out.append(ord(c))                 # (not 3.5, 1,000: inside the number; digits: 3.5)
                    elif c == '\n':
                        self._put(out, 10)
                    elif c.isalnum():                          # digits, letters of other scripts
                        self._put(out, self.SUB)
                    # other punctuation, symbols, whitespace: dropped
        return out

    def decode(self, ids):
        if self.unk:
            return self._decode_unk(ids)
        out, cap, nosp = bytearray(), False, False
        for i in ids:
            i = int(i)
            if i < 256:
                out.append(i)
            elif i == self.CAP:
                cap = True
                continue
            elif i == self.NOSP:
                nosp = True
                continue
            elif i < self.n0:
                out += self.clitics[i - self.c0].encode('utf-8')
            elif i < self.vocab_size:
                w = self.numw[i - self.n0] if i < self.w0 else self.words[i - self.w0]
                out += (('' if nosp else ' ') + (w[0].upper() + w[1:] if cap else w)).encode('utf-8')
            cap = nosp = False
        return out.decode('utf-8', errors='replace')

    def _decode_unk(self, ids):
        out, cap = [], False
        for i in ids:
            i = int(i)
            if i == self.CAP:
                cap = True
                continue
            sp = '' if not out or out[-1].endswith('\n') else ' '
            if 48 <= i <= 57 and out and (out[-1][-1:].isdigit() or out[-1] == ' ' or
                                          (out[-1] == '.' and len(out) > 1 and out[-2][-1:].isdigit())):
                sp = ''                                        # 1250, 3.14
            if i == self.SUB:
                out.append(sp + '_')
            elif 48 <= i <= 57:
                out.append(sp + chr(i))
            elif i < 256:
                out.append(chr(i))
            elif i == self.NOSP:
                continue
            elif i < self.n0:
                out.append(self.clitics[i - self.c0])
            elif i < self.vocab_size:
                w = self.numw[i - self.n0] if i < self.w0 else self.words[i - self.w0]
                out.append(sp + (w[0].upper() + w[1:] if cap else w))
            cap = False
        return ''.join(out)


_tokenizer = None           # bound to model.tok once the model is built


def _printable(s):
    """Escape whitespace and mask unprintable characters for one-line display."""
    return ''.join(_ESCAPES.get(c, c if c.isprintable() else DOT_TEXT) for c in s)


def _decode_plain(ids):
    """Token ids -> plain text, _NULL / _PAD / <NUL> dropped (what a judge LM reads)."""
    body = [t for t in ids if t >= 0 and t != _NUL_ID]
    return _tokenizer.decode(body) if body else ''


def _truncate(prob):
    """--top_k: zero every word outside the K most likely; --min_p: zero every word below
    min_p x the most likely word's probability. Sampling is from the rest (torch.multinomial
    renormalizes); with both, a word must pass both."""
    if args.target_softmax:      # --target_vocab: only the scored tokens
        prob = prob * _tv_sets(prob.shape[-1], prob.device)['ok']
    if args.top_k and args.top_k < prob.shape[-1]:
        prob = prob * (prob >= prob.topk(args.top_k, dim=-1).values[..., -1:])
    if args.min_p:
        prob = prob * (prob >= args.min_p * prob.max(dim=-1, keepdim=True).values)
    return prob


def _gen_block(src, how, prompt, out):
    """--generate: the prompt and the continuation as delimited blocks, with their line breaks,
    paragraphs wrapped to the terminal (at most 100 columns); bold / dim in a terminal."""
    import shutil, textwrap
    W = max(40, min(100, shutil.get_terminal_size((100, 24)).columns))
    tty = sys.stdout.isatty()
    b, d, z = ('\033[1m', '\033[2m', '\033[0m') if tty else ('', '', '')

    def body(ids):
        t = ''.join(c if c in '\n\t' or c.isprintable() else DOT_TEXT for c in _decode_plain(ids))
        return '\n'.join(textwrap.fill(l, W, replace_whitespace=False, drop_whitespace=True) if l.strip() else ''
                          for l in t.strip('\n').lstrip(' ').split('\n'))

    def rule(label=''):
        label = f'── {label} ' if label else ''
        return d + label + '─' * max(4, W - len(label)) + z
    p = body(prompt)
    return '\n'.join([rule(src), rule('prompt'), b + p + z if p else d + '(none: the model starts from a reset state)' + z,
                      rule('generated: ' + how), body(out), rule()])


def _render(ids):
    """Token ids -> one-line display text, _NULL dropped."""
    return _printable(_decode_plain(ids))


# ── args ──────────────────────────────────────────────────────────────────────
# Defaults are the v395 baseline.

parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
# architecture (restored from a checkpoint on --load)
parser.add_argument('--context',    default=8,    type=int, help='DFF grid side S (SxS)')
parser.add_argument('--n_hidden',   default=512,  type=int, help='channels per DFF register')
parser.add_argument('--c_context',  default=384,  type=int,
                    help='ContextCNN width: ctx_cat reads the concat down to it and linout '
                         'projects it back up to --n_hidden')
parser.add_argument('--depth',      default=8,    type=int, help='ContextCNN conv layers')
parser.add_argument('--lm', default=None, action=argparse.BooleanOptionalAction,
                    help='language model only: one text stream, no audio or image components (no '
                         'encoders, no voice/image token grids or decoders; --streams 1, '
                         '--audio_encoder none, --image_encoder none, no --fifo3). A media checkpoint '
                         'loaded with --lm is narrowed: its voice/image decoders and the audio, image and '
                         'voice/image token columns of ctx_cat are dropped')
parser.add_argument('--convdelta', default=0, type=int, metavar='N',
                    help='ConvDelta: N residual blocks (causal time conv, 2 x conv 3x3, a gated delta-rule '
                         'memory per grid position) between ctx_cat and linout instead of the ContextCNN '
                         'and registers; trained a whole --bptt window at once (parallel over ticks). '
                         'On --load, N above the checkpoint\'s grows the model: the new blocks go last and '
                         'start as the identity (their 1x1 after the convs and their read-out zero)')
parser.add_argument('--grid_hist', default=0, type=int, metavar='K',
                    help='--convdelta --lm: the input grid mixes the last K tokens, each cell p its own '
                         'learned weights a[j, p] over tokens t-j (start: concentric rings, the current token '
                         'on the outer ring and t-1, t-2, t-3 inward to the centre; older tokens at 0)')
parser.add_argument('--grid_rings', default=False, action=argparse.BooleanOptionalAction,
                    help='--grid_hist K: the concentric-ring map fixed, not learned (t on the outer ring, '
                         't-1, t-2, t-3 inward to the centre). Restored by --load')
parser.add_argument('--grid_spiral', default=False, action=argparse.BooleanOptionalAction,
                    help='--grid_hist K (<= S*S, e.g. 49): no learned map; token t-j sits at cell j of a square '
                         'spiral from the centre (t) outward, so the grid is a serpentine shift register of the '
                         'last K tokens, one token per cell. Restored by --load')
parser.add_argument('--cd_heads', default=6, type=int, help='--convdelta: memory heads per position')
parser.add_argument('--cd_convs', default=2, type=int, help='--convdelta: 3x3 conv + BN + ReLU layers per block')
parser.add_argument('--cd_delta_first', default=False, action=argparse.BooleanOptionalAction,
                    help='--convdelta: each block reads and writes its memories first, then the convs (a DeltaConv block)')
parser.add_argument('--cd_no_cat', default=False, action=argparse.BooleanOptionalAction,
                    help='--convdelta: no ctx_cat; the RMS-normalized token grid goes straight to cd_G, cd_P '
                         '(needs the input width = --c_context)')
parser.add_argument('--cd_vec', default=False, action=argparse.BooleanOptionalAction,
                    help='--convdelta: each block reads and writes one token vector [C] instead of the feature map: '
                         'the vector is replicated over the S x S grid, the block runs on that map (convs, memories), '
                         'and its output is the grid average. The vector is the residual stream; no ctx_cat (the '
                         'RMS-normalized token embedding goes in as it is: needs the embedding width = --c_context, '
                         '--cd_no_gp, --lm text only); the decoder reads the last block\'s vector (--dec_pool)')
parser.add_argument('--cd_no_gp', default=False, action=argparse.BooleanOptionalAction,
                    help='--convdelta: no per-position scale and shift (cd_G, cd_P) on the input grid')
parser.add_argument('--cd_mem_res', default=False, action=argparse.BooleanOptionalAction,
                    help='--cd_no_res: keep the add around the memory, x\' = u + out(S q) (a per-position '
                         'skip; the convs keep none)')
parser.add_argument('--cd_mix_init', default='default', choices=['default', 'he'],
                    help='--convdelta: init of the 3x3 convs in each block. default: PyTorch\'s (weight std '
                         '1/sqrt(3 fan_in), bias uniform +-1/sqrt(fan_in)): each conv + ReLU shrinks the signal ~0.41x, '
                         'so past ~4 convs the bias decides and units with a negative bias never fire (v789: 15%% '
                         'dead, all in convs 5-9 of 9). he: Kaiming normal for ReLU (std sqrt(2/fan_in)), bias zero: '
                         'the signal keeps its size through the stack. Init only (a --load keeps the weights)')
parser.add_argument('--cd_act', default='relu', choices=['relu', 'silu', 'dwgate', 'dwpwgate', 'pwdwgate', 'pwgate'],
                    help='--convdelta: the activation after each 3x3 conv in a block: relu, or silu (x sigmoid(x): '
                         'smooth, its gradient never exactly 0, so a unit cannot die), or dwgate: y sigmoid(dw(y / '
                         'r)), y the conv\'s output, r its RMS over the channels at each position (so the gate '
                         'switches alike at any signal size, as relu does) and dw a depthwise 3x3 conv (each '
                         'channel\'s gate reads its own 3x3 neighbourhood; 9 C + C parameters a layer). dw starts '
                         'as 1.702 at the centre, 0 elsewhere: y sigmoid(1.702 y / r), the sigmoid form of gelu on '
                         'the normalised signal. No corner anywhere, no width change. With --cd_mix_init he the '
                         'convs start at the gain that keeps the signal\'s size through the stack. dwpwgate: dwgate with a 1x1 '
                         'conv after dw (a depthwise-separable gate: each channel\'s gate reads every channel\'s 3x3 '
                         'neighbourhood; C^2 + C more parameters a layer, ~11%% of a 3x3 conv), starting as the '
                         'identity, so it starts as dwgate. pwdwgate: the same two convs the other way round, the 1x1 '
                         'first (each channel\'s gate a learned mix of every channel), then dw (that mix sensed over '
                         'the channel\'s 3x3 neighbourhood); the same start. pwgate: the 1x1 alone, no dw, y sigmoid(pw(y / '
                         'r)) (each channel\'s gate a learned mix of every channel at its own position, as in a gated '
                         'MLP), pw starting as 1.702 x the identity (the same start). Restored by --load')
parser.add_argument('--cd_no_bn', default=False, action=argparse.BooleanOptionalAction,
                    help='--convdelta: no BatchNorm after the 3x3 convs (conv + ReLU only; the residual '
                         'adds carry the gradient). Restored by --load')
parser.add_argument('--cd_mix_ch', default=0, type=int, metavar='M',
                    help='--cd_mix_out: the convs inside each block M channels wide (0: --c_context); the first '
                         'conv C -> M, the 1x1 after them M -> C (starting at zero with the skip, else orthogonal)')
parser.add_argument('--cd_mix_out', default=False, action=argparse.BooleanOptionalAction,
                    help='--convdelta: a 1x1 conv (linear, starts as the identity) after each block\'s convs, '
                         'so their output is signed, not just ReLU\'s >= 0')
parser.add_argument('--cd_no_res', default=False, action=argparse.BooleanOptionalAction,
                    help='--convdelta: no residual adds, x\' = out(S q) with q, k, v, gates from convs(x) '
                         '(--cd_delta_first: x\' = convs(out(S q))); every path runs through the convs and the memory')
parser.add_argument('--grid_conv1d', default=0, type=int,
                    help='--grid_hist S*S: the last S*S tokens in time order (oldest first) as a 1-d '
                         'sequence through N conv1d(3) + BN + ReLU layers, then reshaped to the SxS grid')
parser.add_argument('--cd_recur', default=False, action=argparse.BooleanOptionalAction,
                    help='--convdelta: each block\'s convs read its previous tick\'s u, not x: '
                         'u_t = x_t + convs(u_(t-1)) (u in the state; the memories as before)')
parser.add_argument('--cd_stem', default=0, type=int,
                    help='--convdelta: 3x3 conv + BN + ReLU layers on the input grid before the first block')
parser.add_argument('--cd_neg', default=False, action=argparse.BooleanOptionalAction,
                    help='--convdelta: write strength beta in (0, 2), not (0, 1): beta = sigmoid(g) (1 + tanh(n)), n a '
                         '1x1 conv starting at zero, so it can be added to a trained model. Beyond 1 the delta rule '
                         'reflects along k (eigenvalue 1 - beta < 0), which lets a linear recurrence track state '
                         '(Grazzi et al. 2024, arXiv 2411.12537). Restored by --load')
parser.add_argument('--cd_band', default=0.0, type=float, metavar='F',
                    help='--convdelta: confine each head\'s decay window to [w/F, w F] around its base window w, '
                         'and fix w: log a = -(1/w) F^tanh(g) (0 = off: log a = -(1/w) 2 sigmoid(g), the window '
                         'free to grow without bound, and w learned). A bank of fixed, log-spaced timescales: '
                         'forgetting as a power law, not drift to "never forget". Restored by --load')
parser.add_argument('--cd_ceil', default=False, action=argparse.BooleanOptionalAction,
                    help='--convdelta: the gate scales the window down from a smooth ceiling, not up from a floor: '
                         'tau = 0.05 + 2 w sigmoid(g), log a = -1/tau (default: tau = w / (2 sigmoid(g)), at least '
                         'w/2 and unbounded above). tau in (0.05, 2w + 0.05), w at g = 0; the 0.05-tick offset is '
                         'a smooth floor that keeps |log a| <= 20 (a >= 2e-9) for the scan. w stays learned. Not '
                         'with --cd_band. Restored by --load')
parser.add_argument('--cd_gate_z', default=False, action=argparse.BooleanOptionalAction,
                    help='--convdelta: a floor-free default gate: log a = -(1/w) 2 sigmoid(g) e^z, z a third gate '
                         'channel per head and token (a 1x1 conv, zero-initialised: the model unchanged at the start or '
                         'on --load). The default gate\'s window tau = w / (2 sigmoid(g)) cannot go below w/2, and heads '
                         'that want shorter sit there with sigmoid(g) ~ 1 and no gradient (v811: 35 of 112 heads); with '
                         'e^z the window w e^-z / (2 sigmoid(g)) reaches any length, smoothly (nothing clipped). Not with '
                         '--cd_ceil, --cd_band or --cd_tau. Restored by --load; can be given to a trained model')
parser.add_argument('--cd_mem', default='delta', choices=('delta', 'acc', 'tern'),
                    help='--convdelta: the memory at each grid position. delta: the gated delta-rule memories '
                         '(--cd_heads x --cd_dim). acc: an accumulator: each of --cd_heads heads projects the '
                         'position\'s u (C) with its own 1x1 conv C -> C (no bias) and adds it to its state, s_h += W_h u; '
                         'the block adds the heads\' mean state to u (x\' = u + mean_h s_h, this tick\'s write '
                         'included). No decay, no gates, no read-out conv; a document start zeroes it. The mean is '
                         'all that is read, so the state kept is mean_h s_h (C per position) and the heads act as one '
                         'matrix, mean_h W_h. W_h start at --cd_out_init x the default init. tern: a ternary register per head: '
                         'z_h = w_h . u (C -> 1), t_h = -1 if z_h < 0 else +1 (zero counts as positive), s_h <- t_h s_h '
                         '(s_h +1 at each document start, so s_h is always +-1: a binary register), and the block adds mean_h(v_h s_h), v_h a learned C-vector per head (x\' = u + '
                         'V s / H, this tick\'s s). The sign is exact forward; backward it passes tanh\'(z_h) (a smooth '
                         'surrogate). H = --cd_heads; state H trits per position (stored as 1 - s, so a zeroed state is +1); '
                         'w_h the default init, v_h --cd_out_init x the default init. Restored by --load')
parser.add_argument('--cd_gate_sig', default=False, action=argparse.BooleanOptionalAction,
                    help='--convdelta: the forget gate as a plain sigmoid, like the write gate: a = sigmoid(g + c_h), '
                         'log a = logsigmoid(g + c_h), the keep fraction anywhere in (0, 1): no floor, no ceiling. c_h = '
                         'logit(exp(-1/w_h)) puts head h at its base window w_h (the --cd_windows ladder) when g = 0, as '
                         'the default gate does; far from 0 each step of g scales the window by e (tau ~ w e^g for long '
                         'windows), so long heads keep a full gradient in log tau. Replaces the default gate (log a = '
                         '-(1/w) 2 sigmoid(g), at least w/2); combines with --cd_fixed_windows (w then only places the '
                         'ladder; the gate bias moves each head). Not with --cd_ceil, --cd_band, --cd_tau or '
                         '--cd_gate_z. A new model (restored by --load)')
parser.add_argument('--cd_tau_cap', default=0.0, type=float, metavar='C',
                    help='--convdelta: a smooth ceiling on every decay window: log a - 1/C, so tau = 1/(1/tau_gate '
                         '+ 1/C) < C ticks (affine in log a: the gate\'s gradient unchanged, nothing clipped). Under the '
                         'default gate (unbounded above) rare outlier inputs drove sigmoid(g) to ~1e-21 (tau ~1e21): '
                         '--tau_pl\'s tail term tau/TMAX then gave gradients ~1e10 and NaN when sigmoid underflowed '
                         '(v733). 1e5 is far beyond a document (the state resets at each). 0: off. Restored by '
                         '--load; can be given to a trained model')
parser.add_argument('--tau_l2', default=0.0, type=float, metavar='LAMBDA',
                    help='--convdelta: an L2 penalty on every token\'s decay window tau = -1/log a (after the '
                         'gate; ticks): LAMBDA x the mean of (tau / --tau_l2_ref)^2 over the tokens, grid positions '
                         'and heads of each block, averaged over the blocks, added to the training loss. Its pull '
                         '(2 LAMBDA tau^2 per e-fold) grows with the window, so it reins in runaway windows and '
                         'hardly touches short ones. Without --cd_band the windows are unbounded: start them short '
                         'with --cd_windows (e.g. 1:16). Training only; the MEM lines give each head\'s windows (hm, p50, p90)')
parser.add_argument('--tau_pl', default=0.0, type=float, metavar='LAMBDA',
                    help='--convdelta: pull the distribution of every token\'s decay window tau = -1/log a (after the '
                         'gate) toward a target (--tau_pl_shape): a share P0 below TMIN, of any shape (windows '
                         'wiped within a tick), and the rest a power law with a smooth cutoff, p(tau) ~ tau^-b '
                         'exp(-tau/TMAX), above it. LAMBDA x KL(q || target) per block, averaged over the blocks, '
                         'added to the training loss: KL = pi log(pi/P0) + (1-pi) log((1-pi)/(1-P0)) + (1-pi) '
                         '(E[(b-1) log tau + tau/TMAX] - H + log Z), pi the share below TMIN (a smooth edge), the '
                         'mean over every token above (it pulls runaway windows in, linearly in tau), H the entropy '
                         'of a Gaussian-kernel histogram of log tau on a strided subsample. Every term is smooth; '
                         'applied as a gradient on log a in backward (survives the block checkpoint). MEM lines '
                         'add the KL estimate (PL, nats). Training only')
parser.add_argument('--tau_pl_shape', default='1.35,1,7850,0.6', metavar='B,TMIN,TMAX,P0',
                    help='--tau_pl: the target. Defaults measured: b 1.35 and P0 0.6 from the held-out tau '
                         'distributions of v667 (penalty 1.355, 0.593) and v671 (none, 1.348, 0.605), fitted above '
                         '1 tick; TMIN one token; TMAX 7850, the 99th percentile FineWeb-Edu document length '
                         '(pythia tokens), beyond which, with a reset at each document start, a longer window '
                         'makes no difference')
parser.add_argument('--tau_ladder', default=0.0, type=float, metavar='LAMBDA',
                    help='--convdelta: a weight-decay-like pull of each head\'s window toward a ladder: in every block '
                         'the H heads, ranked by their mean log tau (after the gate and --cd_tau_cap) over the window, '
                         'are pulled toward H targets log-spaced over --tau_ladder_range, the shortest head to the '
                         'lowest; LAMBDA x the mean over heads of (mean log tau - log target)^2 per block, averaged '
                         'over the blocks, added to the training loss as a gradient on log a in backward (no loss '
                         'term: it survives the checkpoint recompute). The per-token gate keeps its spread around '
                         'each head\'s centre. Ramped from 0 over --tau_ladder_ramp steps of this launch. MEM lines '
                         'add LAD (the block\'s mean squared distance in log tau, unscaled). Training only')
parser.add_argument('--tau_ladder_range', default='1:4096', metavar='LO:HI',
                    help='--tau_ladder: the lowest and highest target window (ticks)')
parser.add_argument('--tau_ladder_cap', default=0.0, type=float, metavar='C',
                    help='--tau_ladder: a smooth ceiling on the windows the ladder sees, log a - 1/C in its statistic '
                         'and its gradient only (the memory keeps its own windows, --cd_tau_cap or none). The '
                         'ladder\'s gradient on log a is proportional to the window, so a gate that asks to keep its '
                         'memory forever (tau ~1e20 when sigmoid underflows) gives gradient spikes; this bounds the '
                         'factor at C, so --cd_tau_cap can be 0 or large. 0: the memory\'s windows as they are')
parser.add_argument('--tau_ladder_ramp', default=200000, type=int, metavar='N',
                    help='--tau_ladder: LAMBDA ramps linearly from 0 over the first N steps of this launch')
parser.add_argument('--tau_l2_ref', default=1024.0, type=float, metavar='TICKS',
                    help='--tau_l2: the window that costs LAMBDA (a head held there: LAMBDA / (blocks x heads))')
parser.add_argument('--cd_qkv_conv', default=None, metavar='SxSxT',
                    help='--convdelta: a residual depthwise conv on the memory\'s q, k, v (after the 1x1, before '
                         'q and k are normalized): each channel its own S x S kernel over the grid and T taps '
                         'over this and the last T-1 ticks (causal; a FIFO of the last T-1 ticks\' q, k, v in the '
                         'state). Starts at zero (q, k, v unchanged), so it can be added to a trained model. E.g. 3x3x4')
parser.add_argument('--cd_tau', default=None, metavar='T1,...,TH',
                    help='--convdelta: fixed decay: head h forgets at the constant rate log a = -1/T_h (one '
                         'window per head, in ticks), no data-dependent decay gate and no learned base window '
                         '(beta, the write strength, stays gated). H values for every block, or one set per '
                         'block: blocks separated by ";" (or all --convdelta x H values in one list, block by '
                         'block). An architecture switch: applies to a loaded model and is restored by --load. '
                         'E.g. 2.5,3.5,8.6,43,290,1000. With --cd_band F the gate stays: T_h becomes head h\'s fixed '
                         'base window and its decay window moves within [T_h/F, T_h F] per token')
parser.add_argument('--cd_beta', default=None, metavar='B1,...,BH',
                    help='--convdelta: fixed write strength: head h writes with the constant beta B_h in (0, 2) on '
                         'every token (no beta gate). The same syntax as --cd_tau (H values for every block, or one '
                         'set per block separated by ";"). With --cd_tau as well the gates conv is unused. An '
                         'architecture switch: applies to a loaded model and is restored by --load')
parser.add_argument('--cd_init_tau', default=None, metavar='T1,...,TH',
                    help='--convdelta, a new model only (ignored with --load: the learned values are kept): head '
                         'h\'s initial base window T_h (ticks), lam = -log T_h, still learned; the gate starts at '
                         'zero, so each head starts at tau = T_h. The same syntax as --cd_tau. Overrides --cd_windows')
parser.add_argument('--cd_init_beta', default=None, metavar='B1,...,BH',
                    help='--convdelta, a new model only (ignored with --load): head h\'s initial write strength '
                         'B_h in (0, 1), the beta gate\'s bias = logit(B_h) (its weights start at zero), still '
                         'learned. The same syntax as --cd_tau. Default: 0.5 (bias 0)')
parser.add_argument('--cd_fixed_windows', default=False, action=argparse.BooleanOptionalAction,
                    help='--convdelta: freeze each head\'s base window w (exp(-lam)) at its starting value, '
                         'e.g. a ladder from --cd_windows 1:8192; the gate stays as it is (log a = -(1/w) 2 '
                         'sigmoid(g), the window at least w/2 and free to grow; with --cd_ceil, tau = 0.05 + 2 w sigmoid(g), '
                         'below a fixed ceiling 2w + 0.05), only w is no longer learned. '
                         'Does not combine with --tau_ladder. Restored by --load')
parser.add_argument('--cd_windows', default=None, metavar='LO:HI,...',
                    help='--convdelta: base windows per block, log-spaced from LO to HI over its heads; one '
                         'LO:HI for every block, or one per block (default 4:4096). Given with --load, it '
                         'replaces the loaded base windows, unless the checkpoint was saved with the same '
                         'value (a resume: the learned windows are kept)')
parser.add_argument('--cd_gamma', default=False, action=argparse.BooleanOptionalAction,
                    help='--convdelta: the time conv\'s FIFO becomes a gamma ladder (de Vries & Principe 1992): '
                         'stage k(t+1) = c stage k(t) + (1 - c) stage k-1(t), stage 0 = RMS(x), c = 0.99 tanh(z) '
                         'learned per block and channel. z starts at zero, where the ladder is exactly the FIFO '
                         '(plain copies of the last ticks); c > 0 trades time resolution for reach (stage k '
                         'peaks about k/(1 - c) ticks back). Same state. Restored by --load')
parser.add_argument('--cd_fw_kernel', default=0, type=int, metavar='K',
                    help='--cd_fw: 0 = the memory is a 3x3 kernel, its keys/queries the 3x3 patches of a 1x1 '
                         'projection (d x 9d per head); K >= 1 = a 1x1 kernel, each position\'s own key/query '
                         'from a KxK projection (d x --cd_fw_dk per head; no patches: far less memory)')
parser.add_argument('--cd_fw_dk', default=64, type=int, help='--cd_fw_kernel >= 1: key/query width per head')
parser.add_argument('--cd_fw_chunk', default=2, type=int,
                    help='--cd_fw: scan chunk (ticks); its backward keeps ~T x chunk x P^2 values per head')
parser.add_argument('--cd_fw', default=0, type=int, metavar='F',
                    help='--convdelta: F conv fast-weight heads per block, besides the per-position heads: '
                         'each a single memory [d, 9d] shared by all positions, a 3x3 kernel written by the '
                         'delta rule from every position\'s key patch and read by convolving it over the '
                         'query grid (translation-invariant; its size does not grow with the grid)')
parser.add_argument('--cd_dim', default=32, type=int, help='--convdelta: key/value width per head')
parser.add_argument('--cd_taps', default=4, type=int,
                    help='--convdelta: causal time conv taps (this tick + taps-1 in a FIFO); 0 = no time conv at all '
                         '(no FIFO, no RMS(x) term: the convs read x directly)')
parser.add_argument('--cd_chunk', default=64, type=int, help='--convdelta: scan chunk (ticks)')
parser.add_argument('--write_gate', default=False, action=argparse.BooleanOptionalAction,
                    help='selective write: each windowed register of the first layer is written at a '
                         'rate a = sigmoid(Conv1x1(h) + b) per channel and position, h the state '
                         'update\'s working channels, instead of the fixed 1/W (the plain copy stays '
                         'a copy). Starts at exactly 1/W (weights zero), so it can be added to a '
                         'trained model; saved and restored')
parser.add_argument('--kernel',     default=3,    type=int, help='ContextCNN kernel (odd)')
parser.add_argument('--learn_win', default=False, action=argparse.BooleanOptionalAction,
                    help='learn the register windows (all but plain copies, window 1): W = 1 + '
                         'exp(theta), theta trained by Adam at --win_lr from a forward-mode '
                         'sensitivity trace dr/da carried with the registers, so the gradient sees '
                         'every past tick, not only the --bptt block; restored by --load')
parser.add_argument('--win_lr',     default=3e-4, type=float, metavar='LR',
                    help='--learn_win: Adam learning rate of the log-windows theta')
parser.add_argument('--learn_regs', default='', metavar='K1,K2,...',
                    help='--learn_win: learn only these registers\' windows (1 = the first in the '
                         'cascade); the others stay at their --ctx_ema/--ctx_tau window. Default: '
                         'all but the plain copies. Restored by --load')
parser.add_argument('--lmu', default=False, action=argparse.BooleanOptionalAction,
                    help='the registers with a window over 1 form Legendre Memory Units '
                         '(Voelker et al. 2019), one per distinct window THETA, of order D = the '
                         'number of registers with that window: per channel m <- A m + B o, the '
                         'zero-order-hold discretization of THETA dm/dt = A m + B u, so m holds the '
                         'last THETA tokens of the layer output as D shifted-Legendre coefficients; '
                         'the window-1 registers hold o. Restored by --load')
parser.add_argument('--attn', default=0, type=int, metavar='W',
                    help='recall attention over the last W ticks, held in the recurrent state as a '
                         'shift register of W fixed-size entries (no growth with sequence length, '
                         'training and inference alike): each tick writes one entry (1x1 conv of the '
                         'token grid and the layer output, --attn_ch channels of SxS) and reads with '
                         'one query (from the token and the newest entry) over the W entries, keys '
                         'with a learned age embedding, values from each entry and the one after it '
                         '(what followed); --attn_heads heads of --attn_dim share one key and value '
                         '(MQA); the result is one more ctx_cat input grid, starting at zero. '
                         '0 = off. Restored by --load')
parser.add_argument('--attn_age', default=True, action=argparse.BooleanOptionalAction,
                    help='--attn: add a learned age embedding to every key (--no-attn_age: keys from '
                         'the entry\'s content only, no position signal); restored by --load')
parser.add_argument('--attn_ch', default=2, type=int, metavar='R',
                    help='--attn: channels per entry (an entry is R x S x S values); restored by --load')
parser.add_argument('--attn_heads', default=8, type=int, help='--attn: query heads; restored by --load')
parser.add_argument('--attn_dim', default=64, type=int, help='--attn: key/value/head width; restored by --load')
parser.add_argument('--linout_kernel', default=1, type=int, metavar='K',
                    help='linout kernel (odd): KxK, padded, mixes neighbouring positions on the '
                         'way back into the registers; 0: no linout (needs --n_hidden = --c_context); restored by --load')
parser.add_argument('--tokenizer',  default='pythia31m', choices=sorted(_TOKENIZERS),
                    help='borrowed vocabulary, token embedding and lm_head (frozen); byte: UTF-8 bytes, '
                         'vocab 256, with a trainable embedding and lm_head of width 256 (from scratch); words: '
                         'the --word_vocab words as whole tokens, everything else as bytes, one trainable embedding '
                         'of width 256 tied to the lm_head (from scratch)')
parser.add_argument('--word_vocab', default=None, metavar='FILE',
                    help='--tokenizer words: the word list (tools/word_vocab.py), e.g. tools/vocab/aoa10w.json: '
                         'the 22,910 words with a rated age of acquisition <= 10 (Kuperman et al. 2012), '
                         'vocab 23,184; tools/vocab/aoa8w.json: <= 8, vocab 12,537')
parser.add_argument('--word_unk', action=argparse.BooleanOptionalAction, default=False,
                    help='--tokenizer words, closed: only the words, <cap>, the clitics and . , ? ! newline are '
                         'written; words not in the list and numbers become one placeholder token per run (the '
                         'byte SUB, decoded _), other punctuation is dropped, spaces implied. Lossy; '
                         'restored by --load. With --target_vocab <list>_tvbasic.json --target_softmax the '
                         'placeholder is input only')
parser.add_argument('--word_lower', action=argparse.BooleanOptionalAction, default=False,
                    help='--tokenizer words: lowercase the text first (no <cap> tokens; ALL CAPS words become '
                         'words); decoded in lower case. Restored by --load')
parser.add_argument('--word_numbers', action=argparse.BooleanOptionalAction, default=False,
                    help='--tokenizer words: numbers in digits are spelled out (9 -> nine, 1999 -> nineteen ninety '
                         'nine, 3.5 -> three point five, 21st -> twenty first), the number words a fixed block of '
                         'tokens before the list (all of them, listed or not). Restored by --load')
parser.add_argument('--word_digits', action=argparse.BooleanOptionalAction, default=False,
                    help='--tokenizer words --word_unk: the digits 0-9 are tokens (their bytes), not placeholders; '
                         '1,250.50 -> 1250.50, 21st -> 21. Score them with --target_vocab <list>_tvdigits.json. '
                         'Restored by --load')
parser.add_argument('--byte_onehot', action=argparse.BooleanOptionalAction, default=False,
                    help='--tokenizer byte: the embedding is one-hot (identity) and the lm_head the identity (the 256 '
                         'features are the logits), both fixed: no trainable embedding or head. Restored by --load')
parser.add_argument('--ctx_ema',    default='256,64,16,4,1', metavar='W1,W2,...',
                    help='register windows in tokens, slowest first: register k blends at '
                         'rate 1/W_k toward the layer output minus registers 1..k-1, so with a '
                         'last window of 1 the registers sum exactly to the output')
parser.add_argument('--up_ema', default=None, metavar='W1,W2,...',
                    help='--layers: register windows in tokens of every layer above the first (as many as '
                         '--ctx_ema; default: --ctx_ema\'s). Saved and restored unless given')
parser.add_argument('--layers', default=1, type=int, metavar='L',
                    help='recurrent layers in series, each a full state update (ctx_cat, --depth convs, '
                         'linout) with its own --ctx_ema registers. Layer l > 1 reads only the output of '
                         'the layer below and its own registers (each RMS-normalized per position; no '
                         'input reaches it directly) and adds its output to the one below; the decoders '
                         'read the sum. '
                         'A new layer\'s linout starts at zero, so adding one to a --load checkpoint '
                         'starts from the same function. Restored by --load')
parser.add_argument('--read_rmsnorm', default=False, action=argparse.BooleanOptionalAction,
                    help='read each register through a per-sample RMSnorm over its channels at every grid '
                         'position (as the token, image and recall grids), times --ctx_read_norm, instead '
                         'of the running-RMS read scale (a batch statistic, fixed at inference); restored '
                         'by --load')
parser.add_argument('--ctx_read_norm', default=1.0, type=float, metavar='S',
                    help='read each register scaled to RMS S, using a running RMS per '
                         'register (momentum 0.01, updated in training only); 0 = off')
parser.add_argument('--dec_tree_kernels', default='3,3,3', metavar='K1,K2,...',
                    help='text decoder: unpadded linear convs; all but the last run at '
                         '--dec_width, the last maps to the embedding width; whatever grid is '
                         'left is average-pooled. sum(k-1) <= S-1')
parser.add_argument('--dec_width',  default=256,  type=int, help='text decoder tree width')
parser.add_argument('--dec_relu', default=False, action=argparse.BooleanOptionalAction,
                    help='text decoder: a ReLU after each tree conv (all but the last conv, the projection '
                         'to the embedding width)')
parser.add_argument('--dec_pool', default=False, action=argparse.BooleanOptionalAction,
                    help='text decoder: no tree and no projection, the layer output averaged over the grid goes '
                         'straight to the frozen lm_head (no trainable weights: the <NUL> logit is masked off too; needs --n_hidden = the embedding '
                         'width; --dec_tree_kernels, --dec_width, --dec_relu are then unused)')
parser.add_argument('--dec_bn', default=False, action=argparse.BooleanOptionalAction,
                    help='--dec_relu: a BatchNorm (no affine, --bn_momentum) before each of the decoder\'s ReLUs')
parser.add_argument('--bn_frozen', action='store_true',
                    help='train with BatchNorm in eval mode: its running statistics normalize and '
                         'are not updated (no batch statistics), as a batch-1 continual learner '
                         'would run')
parser.add_argument('--bn_momentum', default=0.1, type=float,
                    help='ContextCNN BatchNorm running-statistics momentum (0 = cumulative)')
parser.add_argument('--cd_out_init', default=0.0, type=float, metavar='F',
                    help='--convdelta with --cd_mem_res: start each block\'s memory read-out (out) at F x '
                         'PyTorch\'s default init instead of zero (bias zero), so q, k, v and the gates get a '
                         'gradient from the first step (a zero read-out is a saddle that plain SGD leaves '
                         'slowly without BatchNorm). 0 (default): zero')
parser.add_argument('--init',       default='zero', choices=['zero', 'gaussian', 'relu'],
                    help='DFF register value at every example start (see --continuous)')
parser.add_argument('--reset_scale', default=0.0, type=float, metavar='F',
                    help='at an example start (<NUL>) multiply a row\'s DFF registers by F instead of '
                         'resetting them to --init (0 = reset): the next example starts with a faint '
                         'trace of the last. Training only: eval rows and generation start from --init')
parser.add_argument('--reset_prob', default=1.0, type=float, metavar='P',
                    help='stress test for perception discontinuities: at each document start in '
                         'training, reset the row\'s state only with probability P (1 = always, the '
                         'default). Otherwise the state of the previous, unrelated document carries '
                         'straight on, marked only by the document-separator token, as when a robot\'s '
                         'continuous perception jumps (new scene, new task, new speaker) without a reset, '
                         'so the model must learn to let go of stale context itself. Eval and generation '
                         'still start each document from a reset state (EVALW measures the unreset case)')
parser.add_argument('--continuous', default='', metavar='KINDS',
                    help='example kinds whose rows run CONTINUOUSLY: the DFF registers flow on into '
                         'the next example instead of resetting to --init at its first (<NUL>) '
                         'step -- the regime of continuous inference and training in an embodied '
                         'agent, which never gets a reset. "text", "image" (captioned images), '
                         '"video" (captioned videos) or a comma list; default none, every example starts fresh. Training only: '
                         'eval rows hold one example each and generation is a single stream')
parser.add_argument('--image_encoder', default=None, choices=['none'] + sorted(_IMAGE_ENCODERS),
                    help='frozen image encoder whose feature map joins the input concat; '
                         'default: resnet50 if --mix or --eval_corpora names an image or video '
                         'corpus, else none')
parser.add_argument('--audio_encoder', default=None, choices=['none'] + sorted(_AUDIO_ENCODERS),
                    help='frozen audio encoder whose latents join the input concat: the last '
                         'S*S Mimi frames (80 ms each; 3.9 s at S=7) laid out row-major over the '
                         'SxS grid; quartznet: the same layout of QuartzNet 15x5 speech features '
                         '(1024 wide, 4 frames averaged per cell) computed over the last 8 s of '
                         'the clean 16 kHz soundtrack (tools/audio_prep.py sidecar); given with '
                         '--load, it replaces the checkpoint\'s encoder (its ctx_cat columns '
                         'start at zero); default: mimi if --mix or --eval_corpora names a video '
                         'corpus, else none')
parser.add_argument('--fifo3', default=None, action=argparse.BooleanOptionalAction,
                    help='--streams 3 with a FIFO per stream and every target from the dataset: '
                         'voice = the speech transcript, image = the visual captions of '
                         'tools/vcap_prep.py (Florence-2, picture only), text = the activity lines '
                         '(on video rows the text stream says <NUL> between them). Each stream '
                         'reads its own last target, never a sample. Video shards without a '
                         'visual-caption sidecar are skipped. Architecture (the text stream gets '
                         'a <NUL> logit); saved and restored like --clock_hz')
parser.add_argument('--streams', default=1, type=int, choices=[1, 3],
                    help='3: three token streams, each with its own input embedding grid and its '
                         'own decoder tree -- text (fineweb words; on video rows the inner voice: '
                         'the model\'s own sampled word, no loss), voice (speech words) and image '
                         '(activity lines). Voice and image target <NUL> where they have nothing '
                         '(every text-row tick, silent video ticks) and are fed back on their own '
                         'at inference. Needs --clock_hz; architecture, saved with the checkpoint. '
                         'A one-stream checkpoint is widened: both new decoders start as copies of '
                         'its decoder and the new token inputs as copies of its token input')
# data
parser.add_argument('--dataset',    default='smolfwedu', help='training corpus (see _TEXT_DATASETS)')
parser.add_argument('--mix',        default=None, metavar='NAME:FRAC,...',
                    help='several corpora, each given an exact share of the --batch slots '
                         '(largest remainder), e.g. smolfwedu:0.5,imagenet21k:0.5. Overrides '
                         '--dataset. Image corpora: see _IMAGE_DATASETS')
parser.add_argument('--full_crops', default=0.5, type=float, metavar='P',
                    help='share of image crops that are full views: the whole image scaled '
                         '(aspect kept) so its shorter side is 224, cropped to 224x224 at a '
                         'random offset along the longer side, no padding; the rest are '
                         'native-resolution close-ups. Resuming a checkpoint from before this '
                         'option keeps 0 unless the flag is given')
parser.add_argument('--imagine',    default=None, metavar='MODEL',
                    help='text rows see pictures invented live by a text-to-image model ('
                         f'{", ".join(_IMAGINE_MODELS)} or a diffusers hub repo), running in a '
                         'thread beside training on --device. Each picture is made from the last '
                         '--imagine_window tokens the row has READ (causal: never from tokens it '
                         'is about to predict) and replaces the row\'s picture when it arrives; a '
                         'row has no picture (zero image grid) from its example\'s start until '
                         'its first one. The generator serves the rows that have read the most '
                         'tokens since their last request, so the picture rate is whatever it '
                         'sustains; the STEP line reports it (img/s, img_tok, live)')
parser.add_argument('--imagine_window', default=32, type=int, metavar='T',
                    help='--imagine: prompt = the last T tokens read')
parser.add_argument('--imagine_min', default=10, type=int, metavar='T',
                    help='--imagine: a row asks for a new picture only after reading T tokens '
                         'since its last request (caps the rate when the generator outpaces it)')
parser.add_argument('--imagine_size', default=256, type=int, metavar='PX',
                    help='--imagine: picture side in pixels (crops are 224)')
parser.add_argument('--imagine_batch', default=16, type=int, help='--imagine: pictures per call')
parser.add_argument('--image',      default=None, metavar='PATH',
                    help='--generate/--vis: condition on this image (caption it)')
parser.add_argument('--shards',     default=None, type=int, help='load only the first N parquet shards')
parser.add_argument('--shard_offset', default=0, type=int, metavar='K',
                    help='a local hub-subset corpus (e.g. fineweb) trains on shards K..K+N-1 '
                         'instead of the first N (fresh text); its eval set stays on the first N, '
                         'so EVAL lines remain comparable')
parser.add_argument('--streaming',  default=False, action='store_true')
parser.add_argument('--shuffle',    default=True, action=argparse.BooleanOptionalAction,
                    help='--no-shuffle reads the corpus in file order; with --seed and '
                         '--workers 1 that makes two runs bit-identical')
parser.add_argument('--full_shuffle', default=False, action=argparse.BooleanOptionalAction,
                    help='a true permutation of a large on-disk corpus each epoch (random access: put its '
                         'arrow cache on an SSD), instead of 64 shards read in turn through a 10,000-'
                         'document buffer')
parser.add_argument('--workers',    default=12,   type=int, help='clip-builder threads')
parser.add_argument('--batch',      default=250,  type=int, help='independent document streams')
# optimization
parser.add_argument('--lr_max',     default=0.01, type=float, help='peak / constant lr')
parser.add_argument('--lr_min',     default=1e-4, type=float, help='coswarm start lr')
parser.add_argument('--lr_period',  default=20000, type=int, help='coswarm rise length in steps')
parser.add_argument('--schedule',   default='coswarm', choices=['const', 'coswarm', 'decay', 'plateau', 'cyclic', 'sharp'],
                    help='const: --lr_max throughout. cyclic: from --lr_min, a half-cosine (--lr_shape '
                         'linear: straight) rise to --lr_max over --lr_period steps, then down to --lr_min '
                         'and back up, --lr_period steps each way, for ever. coswarm: half-cosine rise from --lr_min '
                         'to --lr_max over --lr_period global steps, then hold. decay: coswarm, '
                         'then a half-cosine fall to --lr_final over --decay_steps steps from '
                         '--decay_start, then hold. plateau: coswarm, then x --plateau_factor '
                         'each time the held-out loss (the first --weight_ema average\'s, else the '
                         'live one) has gone --plateau_patience evals without a new best by '
                         '--plateau_delta; never below --lr_final, and with --plateau_end never '
                         'above a log-linear fall from --lr_max (where the schedule began) to '
                         '--lr_final at that step, so it reaches --lr_final by then whatever the '
                         'curve does. sharp: from --lr_max, after each --sharp probe the lr moves to '
                         'lr x (--sharp_target / (lr x lam))^--sharp_gain, geometrically over --sharp_ramp steps, '
                         'so eta x lam is held near the target (an lr that follows the sharpness)')
parser.add_argument('--sharp_target', default=3.0, type=float,
                    help='--schedule sharp: the eta x lam to hold, given for plain SGD (stable below 2 on the '
                         'full-batch Hessian; the one-window lam of --sharp reads higher); with momentum it is '
                         'scaled by the limit / 2 (heavy ball 2 (1 + m), --nesterov 2 (1 + m) / (1 + 2m))')
parser.add_argument('--sharp_gain', default=0.5, type=float,
                    help='--schedule sharp: the share (in log lr) of the way to the target each probe moves')
parser.add_argument('--sharp_median', default=1, type=int, metavar='K',
                    help='--schedule sharp: steer on the median eta*lam of the last K probes (1 = each probe alone); '
                         'a resume takes the earlier readings from the checkpoint\'s log')
parser.add_argument('--sharp_max_move', default=0.0, type=float, metavar='F',
                    help='--schedule sharp: a smooth bound on one probe\'s move, lr x F^tanh(log(move) / log F) '
                         '(at most F x either way; 0 = no bound)')
parser.add_argument('--sharp_ramp', default=20000, type=int,
                    help='--schedule sharp: steps over which the lr moves to its new value (geometric)')
parser.add_argument('--lr_final',   default=1e-3, type=float, help='decay: final lr')
parser.add_argument('--decay_steps', default=200000, type=int, help='decay: fall length in steps')
parser.add_argument('--lr_shape', default='cos', choices=['cos', 'linear'],
                    help='shape of the coswarm rise and the decay curve: half-cosine or a straight line')
parser.add_argument('--decay_start', default=None, type=int, metavar='STEP',
                    help='decay: global step the fall begins (default: this run\'s first step)')
parser.add_argument('--plateau_patience', default=4, type=int, metavar='N',
                    help='plateau: evals without a new best before a cut')
parser.add_argument('--plateau_factor', default=0.5, type=float, help='plateau: lr multiplier per cut')
parser.add_argument('--plateau_delta', default=0.002, type=float, metavar='NATS',
                    help='plateau: how far below the best an eval must be to count as a new best')
parser.add_argument('--plateau_end', default=None, type=int, metavar='STEP',
                    help='plateau: the global step by which the lr reaches --lr_final (e.g. the '
                         'step of the token budget)')
parser.add_argument('--eval_at_start', action='store_true',
                    help='also run the held-out eval at a resumed run\'s first step')
parser.add_argument('--profile', default=0, type=int, metavar='N',
                    help='time each part of the training step (GPU synchronized) over N steps '
                         'after 50 of warm-up, print the table and exit')
parser.add_argument('--bptt', default=1, type=int, metavar='K',
                    help='truncated backpropagation through time: K steps run forward keeping the graph '
                         'through the register writes, then one backward of their mean loss and one '
                         'optimizer step (the gradient horizon grows from 1 token to up to K); 1 = off')
parser.add_argument('--cd_mix_ckpt', default=False, action=argparse.BooleanOptionalAction,
                    help='--convdelta: checkpoint each block\'s conv branch, recomputing it in the backward '
                         '(one more conv forward; exact, BatchNorm statistics held): the window keeps the '
                         'branch\'s input, not every conv\'s and BatchNorm\'s activations')
parser.add_argument('--cd_scan_ckpt', default=True, action=argparse.BooleanOptionalAction,
                    help='--convdelta: checkpoint each --cd_chunk of the delta scan, so a block keeps only '
                         'chunk-boundary states, not the window\'s d^2 products. --no-cd_scan_ckpt under '
                         '--ckpt_ticks (the block already checkpointed): 6%% faster, +3.6 GiB at batch 40 x bptt 256, '
                         'and batch 64 x bptt 256 no longer fits 24 GB')
parser.add_argument('--ckpt_ticks', action='store_true',
                    help='--bptt: keep only each step\'s starting registers and inputs, and recompute the '
                         'step (state update, decoders and loss) during the backward, so memory grows by '
                         'the state alone per step (about 100 MB at batch 250) and --bptt 64 fits; one '
                         'more forward per step')
parser.add_argument('--lr_restart', action='store_true',
                    help='coswarm: rise over --lr_period steps from this run\'s first step '
                         '(a resumed run warms up again) instead of from global step 0')
parser.add_argument('--momentum',   default=0.0,  type=float, help='SGD momentum')
parser.add_argument('--gate_lr_mult', default=1.0, type=float, metavar='M',
                    help='--write_gate: the gate\'s weights train at M times the lr (their own '
                         'optimizer group, on the same schedule): through the sigmoid at 1/W and a '
                         'rate that moves the register by only (o - R) per tick, they learn slowly')
parser.add_argument('--cd_gamma_init', default=None, type=float, metavar='C',
                    help='--cd_gamma: set every ladder c to C (|C| < 0.99), once: a run whose checkpoint was '
                         'saved with the same --cd_gamma_init keeps its learned c (so a relaunch does not reset it)')
parser.add_argument('--gamma_lr_mult', default=1.0, type=float, metavar='M',
                    help='--cd_gamma: the ladder\'s c parameters train at M times the lr (their own optimizer '
                         'group, on the same schedule): their gradients are tiny, so at the network\'s lr c '
                         'barely moves from 0 (the plain FIFO)')
parser.add_argument('--nesterov', default=False, action=argparse.BooleanOptionalAction,
                    help='Nesterov momentum (needs --momentum > 0)')
parser.add_argument('--optimizer', default='sgd', choices=['sgd', 'adamw'],
                    help='sgd (--momentum, --nesterov) or adamw (--betas); --weight_decay applies to both')
parser.add_argument('--betas', default='0.9,0.999', help='adamw: beta1,beta2')
parser.add_argument('--mom_schedule', default='const', choices=['const', 'cos', 'cycle', 'steps', 'linear'],
                    help='sgd momentum schedule (the lr is unaffected): const = --momentum; cos = a half '
                         'cosine from --mom_from to --mom_to over --mom_period steps, then held; cycle = '
                         'from -> to -> from every --mom_period steps. cos and cycle: dampening = momentum, so '
                         'the buffer is an average and the effective step stays at the lr (no --nesterov). '
                         'steps: a staircase of --mom_steps levels from --mom_from to --mom_to, one every '
                         '--mom_period steps, then held; no dampening (the step grows as 1 / (1 - m)), '
                         '--nesterov allowed. linear: a straight ramp from --mom_from to --mom_to over '
                         '--mom_period steps, then held; no dampening, --nesterov allowed')
parser.add_argument('--mem_momentum', default=None, type=float,
                    help='sgd: the momentum of the gated linear memories (cd.N.qkv, qc, gates, lam, out) in a '
                         'group of their own, held at this value; the rest (the context CNN cd.N.mix, the '
                         'decoder, the embeddings) follows --momentum / --mom_schedule. Default: no split')
parser.add_argument('--mom_from', default=0.0, type=float, help='--mom_schedule: starting momentum')
parser.add_argument('--mom_to', default=0.9, type=float, help='--mom_schedule: momentum it moves to')
parser.add_argument('--mom_period', default=20000, type=int, help='--mom_schedule: steps (see there)')
parser.add_argument('--mom_steps', default=9, type=int,
                    help='--mom_schedule steps: the number of levels, --mom_from and --mom_to included')
parser.add_argument('--mom_start', default=None, type=int,
                    help='--mom_schedule: global step where it starts (default: this run\'s first step)')
parser.add_argument('--weight_decay', default=0.0, type=float, help='SGD weight decay')
parser.add_argument('--wd_gates',   default=True, action=argparse.BooleanOptionalAction,
                    help='--no-wd_gates: no --weight_decay on the ConvDelta gate weights (gates.weight: the '
                         'per-token beta and decay); with --no-wd_mem, nothing that sets tau or beta decays')
parser.add_argument('--wd_mem',     default=True, action=argparse.BooleanOptionalAction,
                    help='--no-wd_mem: no --weight_decay on the ConvDelta memory time constants: each '
                         'block\'s base windows lam (decay pulls them to 1 tick) and its gate biases')
parser.add_argument('--run_steps',  default=None, type=int, help='stop after N steps of this run')
parser.add_argument('--seed',       default=None, type=int)
parser.add_argument('--data_seed',  default=None, type=int,
                    help='seed of the training data order (the shuffle; default --seed, or the loaded run\'s). A --load '
                         'goes on in that order past every document the run has read: the checkpoint\'s examples plus '
                         '--data_margin, or further if <save>.data (written at every document drawn) says the run read '
                         'more, as an attempt that ended in a NaN did. So no document is trained on twice and a '
                         'resume after a NaN sees new documents, not the ones that caused it')
parser.add_argument('--data_margin', default=1000, type=int, metavar='N',
                    help='--load: documents skipped beyond the checkpoint\'s examples (those in flight in the batch rows '
                         'and the prefetch queue when it was saved), when <save>.data does not say how many were read')
parser.add_argument('--device',     default=None)
# checkpoint / log
parser.add_argument('--load',       default=None, help='resume from a checkpoint')
parser.add_argument('--save',       default='checkpoint.pt')
parser.add_argument('--checkpoint', default=None, type=int,
                    help='save every N steps (default: --eval_interval, so every EVAL describes '
                         'weights on disk; 4000 without eval)')
parser.add_argument('--ckpt_guard', default=5.0, type=float,
                    help='skip a periodic checkpoint save while the gradient norm is blowing up: the median of the '
                         'last 32 steps above this many times the median of the last 4,096 (0: off). At most 3 saves '
                         'in a row are skipped. Every save first moves the old checkpoint to <save>.prev')
parser.add_argument('--log',        default=None)
parser.add_argument('--monitor',    default=100,  type=int, help='STEP line every N steps')
# periodic generation
parser.add_argument('--gen_interval', default=4000, type=int, help='GEN sample every N steps')
parser.add_argument('--gen_score',  default=None, nargs='?', const='EleutherAI/pythia-70m',
                    metavar='MODEL',
                    help='score GEN samples for fluency with a frozen reference LM (CPU), '
                         'anchored between real corpus text (100%%) and the same text with its '
                         'words shuffled (0%%); read it with rep1, never alone')
parser.add_argument('--prompt',     default='', help='extra GEN prompt; prompt for --generate/--vis')
parser.add_argument('--temperature', default=1.0, type=float, help='sampling temperature')
parser.add_argument('--gen_images', default=8, type=int, metavar='N',
                    help='image models: caption N held-out images at every GEN for the --gen_vis '
                         'panel, a new random set at every GEN; the log gets one GENI/REF pair '
                         'per GEN (the first of the set); 0 = off')
parser.add_argument('--gen_vis', default=True, action=argparse.BooleanOptionalAction,
                    help='image models: a window (top-left quarter of the screen) showing the '
                         'GEN image captions, redrawn at every GEN; also saved as <log>.gen.png')
parser.add_argument('--sample_vis', default=True, action=argparse.BooleanOptionalAction,
                    help='image models: a window (top-right quarter) showing one training '
                         'image example recorded after every GEN -- the image, its caption, '
                         'and the crop seen at each token with that token; also saved as '
                         '<log>.sample.png')
# periodic held-out eval
parser.add_argument('--eval_interval', default=20000, type=int,
                    help='held-out EVAL every N steps (0 = off)')
parser.add_argument('--eval_corpora', default=None, help='comma-separated; default --dataset')
parser.add_argument('--eval_docs',  default=400,  type=int, help='held-out documents per corpus')
parser.add_argument('--eval_bands', default='1024,8192', metavar='R1,R2,...',
                    help='EVALB: held-out loss split by target-token frequency rank ("" = off)')
parser.add_argument('--eval_info',  default=0,    type=int, metavar='N',
                    help='EVALI on N documents: register rms/rank/overlap and read ablations')
parser.add_argument('--eval_gen',   default=0,    type=int, metavar='N',
                    help='EVALG on N prompts: continuations judged by --eval_gen_judge')
parser.add_argument('--eval_gen_judge', default='EleutherAI/pythia-410m', metavar='MODEL')
parser.add_argument('--eval_gen_prompt', default=32, type=int, metavar='P', help='prompt tokens')
parser.add_argument('--eval_gen_len', default=96, type=int, metavar='C', help='continuation tokens')
parser.add_argument('--eval_cloze', default=0,    type=int, metavar='N',
                    help='EVALC on N Story Cloze stories (xstory_cloze en): share where the '
                         'right ending costs fewer nats than the wrong one after the 4-sentence story')
parser.add_argument('--eval_babylm', default=0,   type=int, metavar='K',
                    help='EVALBL at every K-th eval (0 = off): the BabyLM 2026 zero-shot fast eval, scored as the '
                         'official pipeline (babylm/evaluation-pipeline-2025) scores a causal LM: each candidate '
                         'from a zero state (<NUL> first), its summed log probability over the completion tokens, '
                         'the highest wins, accuracy macro-averaged over each task\'s UIDs. BLiMP (67 paradigms, by '
                         'field), the BLiMP supplement (5), EWoK (11 domains: P(target 1 | context 1) against '
                         'P(target 2 | context 1)) and entity tracking (by number of operations), on the first '
                         '--weight_ema average (live weights without one). About 2 min on the GPU. Data: BabyLM-community/BabyLM-2026-Strict-Evals in the HF '
                         'cache; EWoK unzipped (its zip\'s password is in the pipeline README) to '
                         '$VLA_DATA/babylm2026_evals')
parser.add_argument('--eval_bench', default=0,    type=int, metavar='N',
                    help='EVALSB: standard zero-shot multiple-choice benchmarks (HellaSwag, ARC-Easy, '
                         'ARC-Challenge, PIQA, WinoGrande, MMLU), up to N items from each (a fixed random subset; '
                         '-1 = all), on the first --weight_ema average, at every --eval_bench_every-th eval and '
                         'under --eval. Prompts as EleutherAI lm-evaluation-harness writes them; each choice '
                         'scored as --eval_babylm scores a candidate (summed nats of its tokens from a zero '
                         'state). acc picks the lowest summed nats, acc_norm the lowest per character')
parser.add_argument('--eval_bench_every', default=8, type=int, metavar='K',
                    help='--eval_bench: run at every K-th eval')
parser.add_argument('--eval_pairs', default=0,    type=int, metavar='N',
                    help='EVALM (every eval): minimal pairs, each sentence read '
                         'from a zero state; share '
                         'where the acceptable one costs fewer nats. Up to N pairs from each of '
                         'BLiMP (grammar, spread over its 67 paradigms) and ComVE (which '
                         'statement makes sense). Winogrande was tried and dropped: it sits at '
                         'chance up to pythia-160m (Qwen2.5-1.5B 63.7%%)')
parser.add_argument('--eval_warm',  default=0,    type=int, metavar='N',
                    help='EVALW: N held-out documents of the first text corpus, each scored from a zero '
                         'state (cold) and after another held-out document run through the same state '
                         'with no reset, only the <NUL> opening the scored one between them (warm, as '
                         'in --continuous training and in continuous inference); mean loss by position '
                         'after the switch. 0 = off')
parser.add_argument('--eval_hold',  default=0,    type=int, metavar='N',
                    help='EVALH on N samples from <NUL>: does the second half follow the first '
                         '(self), beyond generic priming (cross), and when re-read (own)')
parser.add_argument('--doc_log',    default=0,    type=int, metavar='N',
                    help='from every N-th step on, the next document a text row starts is '
                         'recorded as fed (its first --doc_log_len tokens, with the steps it '
                         'started and ended), for EVALR; every 10th is kept for good in '
                         '--doc_log_file, the rest in memory while under 10K steps old')
parser.add_argument('--doc_log_len', default=384, type=int, metavar='T')
parser.add_argument('--doc_keep',   default=10,   type=int, metavar='K',
                    help='--doc_log: one record in K is kept for good in --doc_log_file (1 = all)')
parser.add_argument('--doc_log_file', default=None, metavar='PATH',
                    help='--doc_log / --eval_recent: the recorded training documents '
                         '(default <--log>.docs)')
parser.add_argument('--eval_recent', default=0, type=int, metavar='K',
                    help='EVALR: up to K recorded training documents per age band (steps since '
                         'the model last read them), and K held-out ones: loss on them, on their '
                         'continuation after --eval_gen_prompt tokens, and EVALG delta from that '
                         'prefix -- does the model know what it read recently better than old?')
parser.add_argument('--sharp', default=0, type=int, metavar='N',
                    help='SHARP line every N steps (--convdelta; at the first --bptt window, then the first after '
                         'each multiple of N): the '
                         'sharpness of Cohen et al. 2021 (arXiv 2103.00065), the top eigenvalue of the training '
                         'loss Hessian on that window, by Lanczos on finite-difference Hessian-vector '
                         'products (--sharp_fd; exact first-order backward, so every custom op works), '
                         'in the coordinates the optimizer steps in (each group scaled by its lr; adamw: also by '
                         "Adam's preconditioner (sqrt(v_hat) + eps)^-1/2, the line says pre, Cohen et al. 2022). lam is it "
                         'in units of the base lr, eta*lam = lr x lam, stable for SGD while eta*lam < '
                         'the limit (2 (1 + m) heavy ball, 2 (1 + m) / (1 + 2m) --nesterov, 2 (1 + b1) / (1 - b1) adamw). The '
                         'weights, buffers and RNG are restored after; costs up to --sharp_iters (+1) forward+backward '
                         'windows (fb on the line), on the GPU')
parser.add_argument('--sharp_iters', default=20, type=int, help='--sharp: the most Lanczos iterations')
parser.add_argument('--sharp_windows', default=1, type=int, metavar='K',
                    help='--sharp: each Hessian-vector product averaged over the last K training windows (K x the '
                         'cost; their start states held on the CPU), the sharpness of K x --batch rows x --bptt '
                         'tokens instead of one window; a probe waits until K windows have run')
parser.add_argument('--sharp_iters0', default=0, type=int,
                    help='--sharp: the most Lanczos iterations for a cold probe (no warm start vector: the first '
                         'probe, the one --sharp_auto sets the lr from); 0 = --sharp_iters')
parser.add_argument('--sharp_min_iters', default=4, type=int, help='--sharp: the fewest Lanczos iterations')
parser.add_argument('--sharp_tol', default=2e-3, type=float,
                    help='--sharp: stop once the top Ritz value moves by less than this share in an iteration')
parser.add_argument('--sharp_warm', default=True, action=argparse.BooleanOptionalAction,
                    help='--sharp: start each probe from the last top eigenvector (plus a quarter of a random one) '
                         'instead of a random vector, so it converges in a few iterations (the line says warm)')
parser.add_argument('--sharp_fd', default='central', choices=['forward', 'central'],
                    help='--sharp: Hessian-vector products by forward differences from one gradient at the '
                         'weights (one forward+backward per iteration) or central (two, the error O(eps^2))')
parser.add_argument('--sharp_warmup', default=0, type=int,
                    help='--schedule sharp: the lr ramps linearly from 0 to --lr_max over this many steps, '
                         'probes reporting without steering; the controller takes over from --lr_max after')
parser.add_argument('--sharp_auto', default=False, action=argparse.BooleanOptionalAction,
                    help='--sharp_warmup: the ramp peak is --sharp_target (x limit / 2) / lam, lam measured by a '
                         'probe on the initial weights (the lr is 0 for the first window, so the probe sees step '
                         '0); --lr_max is then only the base the groups\' lrs are scaled from. With --sharp_hold: the '
                         'lr is held at --lr_max over --sharp_warmup, then the first probe after it sets the lr to '
                         '--sharp_target (x limit / 2) / lam at once (--sharp_gain 0 then holds it there)')
parser.add_argument('--sharp_hold', default=False, action=argparse.BooleanOptionalAction,
                    help='--sharp_warmup: hold the lr constant at --lr_max over those steps instead of the ramp '
                         'from 0 (probes still report without steering)')
parser.add_argument('--sharp_eps', default=1e-3, type=float,
                    help='--sharp: the finite-difference step, relative to the norm of the weights')
parser.add_argument('--actstat', default=0, type=int, metavar='N',
                    help='ACTSTAT line every N steps (--convdelta; at the first --bptt window, then the first after '
                         'each multiple of N; with --sharp N the same windows): cheap proxies for the SHARP sharpness '
                         'from one extra forward+backward of the window. ent / gini: the mean output entropy (nats) '
                         'and 1 - sum p^2 (the trace of the softmax curvature diag p - p p\'). kfac: per Linear/Conv '
                         'layer the K-FAC estimate of its Hessian block\'s top eigenvalue, (M / N) lmax(E[a a\']) '
                         'lmax(E[g g\']) (a: the layer input per channel, every row x position x tick a sample; g: the '
                         'output gradient of a cross-entropy against targets sampled from the model, so the Fisher = '
                         'the Gauss-Newton; M samples, N tokens), in SGD coordinates and base-lr units like lam; max '
                         'and sum over layers (for a PSD Hessian lam >= max). Per top layer: lamA, erank = exp(the '
                         'entropy of E[a a\'] eigenvalues) / channels, mu = |E a|^2 / tr E[a a\'] (the mean '
                         'direction\'s share). Weights, buffers and RNG are restored after')
parser.add_argument('--dead', default=0, type=int, metavar='N',
                    help='DEAD line every N steps: per ConvDelta block, for each activation of its convs, how many '
                         'channels never fired (output > 0 anywhere in the batch and grid) in the training forwards '
                         'of those N steps: a dead ReLU unit gets no gradient (a SiLU one still does, slightly)')
parser.add_argument('--dw', default=0, type=int, metavar='N',
                    help='DW line every N steps: how far the trainable weights move, per group (conv, qkv, '
                         'mout, gate, dec, all): u the mean update (one per optimizer step, every --bptt '
                         'steps) relative to the weights (|dw| / |w|), r the net move over the line\'s K '
                         'updates over its path length (sum of |dw|: 1 is steady drift, 1/sqrt(K) pure '
                         'jitter), e the distance from the first '
                         '--weight_ema average relative to the weights. Exact for any optimizer (a copy '
                         'of the weights is differenced each step); three copies of the weights in host '
                         'memory, one copy off the GPU per optimizer step. 0 (default): off')
parser.add_argument('--weight_ema', default='300', metavar='T1,T2,...',
                    help='keep a running average of the weights (and BatchNorm statistics) with '
                         'each time constant T (optimizer updates), updated every update, saved in the '
                         'checkpoint; at every eval, EVAL lines for each average (corpus '
                         '<name>~emaTK). Training is unchanged: these are slow copies to measure. '
                         'Default 300; "" for none')
parser.add_argument('--use_ema', default=0, type=int, metavar='T',
                    help='after --load, replace the weights by the checkpoint\'s --weight_ema '
                         'average with time constant T (for --eval, --doc_score, --generate...)')
parser.add_argument('--doc_score',  default=None, metavar='OUT',
                    help='load, score every record in --doc_log_file and the first --eval_docs '
                         'held-out documents (cut to --doc_log_len) with this checkpoint, one '
                         'JSON line each to OUT (kind, start / end step, nats per token), exit. '
                         'Two checkpoints\' files, paired by record, give a forgetting curve')
parser.add_argument('--attn_probe', default=0, type=int, metavar='N',
                    help='--attn model: load, read the first N held-out documents of the first eval corpus '
                         'and print, exit: ATTNAGE (each head\'s attention mass by slot age band and on the '
                         'sink, against a uniform read of the written slots), TIMEPROBE (ridge readout of '
                         'the position in the document from the newest ring entry and from the pooled '
                         'layer output: held-out R^2), ATTNORDER (loss with "what followed" paired to a '
                         'random slot, and with the query built from a random written slot, not the newest)')
parser.add_argument('--state_pca',  default=0, type=int, metavar='N',
                    help='load, read the first --eval_docs held-out documents and keep N register '
                         'states (every --state_pca_stride ticks after the first 64, from up to '
                         'N/--eval_docs+1 per document), then print a PCA of each register and of the '
                         'whole state (STATEPCA lines), exit: how much of the state is used')
parser.add_argument('--state_pca_stride', default=16, type=int, metavar='T',
                    help='--state_pca: ticks between kept states of one document')
parser.add_argument('--traj', default=0, type=int, metavar='N',
                    help='load, read the first --eval_docs held-out documents and print, for each '
                         'layer\'s output and addend and every register, the shape of its '
                         'trajectory after the first 64 ticks (TRAJ lines), exit: rms; channel '
                         'and whole-state participation ratio; TwoNN intrinsic dimension of up to N '
                         'states kept every --state_pca_stride ticks (neighbours within 128 ticks of '
                         'the same document excluded); autocorrelation rho(L) = 1 - E|s_t - s_t-L|^2 '
                         '/ 2 var at L = 1, 2, 4 .. 256, and the lag where it falls through 0.5')
parser.add_argument('--doc_ablate', default='', metavar='K1,K2,...',
                    help='--doc_score: registers K (1 = the slowest) read as their mean state over '
                         'the held-out documents, as in EVALI\'s ablations: is what the weights '
                         'remember about a document keyed on the slow context?')
parser.add_argument('--step_tokens', default=0, type=int, metavar='N',
                    help='at every STEP line, a TOK line: row 0\'s last N text-stream input tokens '
                         'and the token sampled at each from its prediction, as GEN samples (--temperature, '
                         '--min_p); observation only, with its own random generator, so training\'s draws '
                         'are unchanged')
parser.add_argument('--doc_tokens', action='store_true',
                    help='--doc_score: also write each document\'s per-token nats (ce), for loss by '
                         'position in the document')
parser.add_argument('--eval_wp',    default=0,    type=int, metavar='N',
                    help='GENW: N fixed WritingPrompts prompts continued at every eval, for reading')
parser.add_argument('--eval_wp_len', default=256, type=int, metavar='C', help='GENW tokens')
parser.add_argument('--eval_qa',    default=0,    type=int, metavar='N',
                    help='EVALQ (every eval): N held-out qaipt pages; nats per ANSWER token, from a zero '
                         'state, open book (the page, then its Q/A pairs) and closed book (the pairs '
                         'alone); gain = closed - open, what reading the page is worth')
parser.add_argument('--eval_rare',  default=10,   type=int, metavar='N',
                    help='run the slow or low-value evals only at every Nth eval: EVALX, EVALI, '
                         'the video "-off" variant and EVALB of video corpora (0 = every eval)')
parser.add_argument('--eval_reach', default=0,    type=int, metavar='N',
                    help='EVALX on N spliced rows: excess loss from losing history older than c')
parser.add_argument('--eval_reach_period', default=256, type=int, metavar='P')
parser.add_argument('--eval_reach_every', default=False, action=argparse.BooleanOptionalAction,
                    help='EVALX at every eval (default: every --eval_rare-th, with the other slow evals)')
# one-shot modes (no training)
parser.add_argument('--generate',   default=False, action='store_true',
                    help='load, generate --n tokens from <NUL>+--prompt, print, exit')
parser.add_argument('--n',          default=200,  type=int, help='--generate length')
parser.add_argument('--gen_len',    default=0,    type=int, metavar='T',
                    help=f'tokens in each periodic GEN sample (0: {_GEN_SAMPLE}; --tokenizer byte: ~5x for the same text)')
parser.add_argument('--txt_len',    default=96,   type=int, metavar='T', help='TXT-SAMPLE: the last T tokens read')
parser.add_argument('--txt_chars',  default=240,  type=int, metavar='C', help='TXT-SAMPLE: at most C characters of them')
parser.add_argument('--free_run',   default=0,    type=int, metavar='N',
                    help='load, free-run --free_rows streams of N tokens each from one zero '
                         'state (<NUL>, never reset, every sample fed back), report each '
                         '--free_window tokens (FREE lines: judge fluency, coherence, rep1, '
                         '<NUL> share, register RMS), exit')
parser.add_argument('--eval_free',  default=0,    type=int, metavar='N',
                    help='EVALL: --free_run in short at every --eval_rare-th eval: --free_rows '
                         'streams of N tokens, never reset; fluency per --free_window, drift')
parser.add_argument('--free_rows',  default=8,    type=int, metavar='R')
parser.add_argument('--free_window', default=2000, type=int, metavar='W')
parser.add_argument('--free_chunk', default=128,  type=int, metavar='C',
                    help='--free_run: the judge reads C-token chunks, each after the one before')
parser.add_argument('--free_save',  default=None, metavar='PATH',
                    help='--free_run: write each stream\'s text to PATH (one section per row)')
parser.add_argument('--prompt_tune', default=0,   type=int, metavar='I',
                    help='load, then for the EVALG prompts compare ways of starting a '
                         'continuation (TUNE lines): cold (zero state, read the prompt), warm '
                         '(free-run --prompt_warm tokens first), and tuned (the initial '
                         'registers optimized for I Adam steps, by BPTT through the prompt, so '
                         'the model predicts it; weights frozen); each scored by its own nats '
                         'on the real continuation and by the judge (EVALG fluency / delta), exit. '
                         'With --generate: tune the start state on --prompt (one per '
                         '--prompt_tune_cap), print each continuation and the cold one, same seed')
parser.add_argument('--prompt_tune_lr', default=0.01, type=float, metavar='LR')
parser.add_argument('--prompt_tune_cap', default='1', metavar='C1,C2,...',
                    help='--prompt_tune: one tuned variant per value: each register\'s RMS is '
                         'held to at most C x its natural level (its mean RMS after reading the '
                         'prompts cold); 0 = no cap')
parser.add_argument('--prompt_tune_batch', default=10, type=int, metavar='B',
                    help='--prompt_tune: prompts tuned together (BPTT memory is about B x the '
                         'prompt length)')
parser.add_argument('--prompt_warm', default=256, type=int, metavar='K')
parser.add_argument('--prompt_tune_save', default=None, metavar='PATH',
                    help='--prompt_tune: write every prompt and each method\'s continuation')
parser.add_argument('--clock_hz',   default=None, type=float, metavar='R',
                    help='video corpora run on a fixed clock: one step per 1/R s tick, the '
                         'target a caption token or <NUL> (0 / unset: one step per caption '
                         'token). Saved with the checkpoint and restored unless given')
parser.add_argument('--ctx_tau',    default=None, metavar='SECONDS',
                    help='--clock_hz: register windows in seconds for all but the last '
                         '(plain-copy) register, e.g. 64,16,4,1 -> --ctx_ema of tau*R...,1; '
                         '"none": no registers at all (needs --attn: the recall ring is the whole '
                         'state); saved and restored like --clock_hz')
parser.add_argument('--vision_hz',  default=None, type=float, metavar='V',
                    help='--clock_hz: the picture refreshes at V Hz and is held in between '
                         '(default: every stored frame; FineVideo frames are stored at 2 fps, so '
                         'training cannot refresh faster than that). Saved and restored')
parser.add_argument('--max_lag',    default=2.0, type=float, metavar='S',
                    help='--clock_hz: caption tokens wait in a FIFO for free ticks; an activity '
                         'line that would start more than S seconds late is dropped (speech is '
                         'never dropped)')
parser.add_argument('--nul_weight', default=None, type=float,
                    help='--clock_hz: loss weight of <NUL> targets (caption tokens weigh 1); below '
                         '1 the model learns P(<NUL>) too low (its odds scaled by the weight). '
                         'Default 0.2. Saved and restored unless given')
parser.add_argument('--clip', default=0.0, type=float, metavar='G',
                    help='scale the gradient down to norm G when it is larger (0 = off); the STEP '
                         'grad column is the norm before clipping')
parser.add_argument('--loss_norm', default=None, choices=('weight', 'words'),
                    help='--clock_hz: divide the summed loss by the summed target weight (weight, '
                         'the default) or by the number of word (non-<NUL>) targets (words: with '
                         '--nul_weight 1 the loss is the true likelihood and P(<NUL>) calibrated, '
                         'while a word gets the same step however many <NUL>s share the batch; '
                         'learned <NUL>s fade by themselves). Saved and restored unless given')
parser.add_argument('--target_vocab', default=None,
                    help='a tools/target_vocab.py file (the words of a limited vocabulary as token-id sets). The '
                         'scored targets are whole known words, punctuation and <NUL> (every piece of a word outside '
                         'the list, and of a known word longer than one token, is left out). Every corpus eval adds '
                         'an EVALTV line: the loss split between the scored targets and the rest (any model; '
                         'training is unchanged unless --target_loss)')
parser.add_argument('--target_loss', default=False, action=argparse.BooleanOptionalAction,
                    help='--target_vocab: the training loss counts only the scored targets (the inputs unchanged)')
parser.add_argument('--target_softmax', default=False, action=argparse.BooleanOptionalAction,
                    help='--target_vocab: the softmax (training loss and sampling) over the scored tokens only, '
                         'a small-vocabulary model reading full-vocabulary text (implies --target_loss)')
parser.add_argument('--inner_voice', default=None, action=argparse.BooleanOptionalAction,
                    help='--clock_hz without <NUL>: a tick with no caption token has no target '
                         '(no loss) and the model\'s own sampled token from it is the next '
                         'input, so the text free-runs between captions as at inference. Saved '
                         'and restored like --clock_hz; --no-inner_voice switches a loaded '
                         'inner-voice model back to a zero-initialized <NUL> target on silent ticks')
parser.add_argument('--min_p',      default=None, type=float, metavar='P',
                    help='sample only words with at least P x the top word\'s probability: in '
                         'generation and for --inner_voice\'s own tokens in training and eval '
                         '(0 = the full distribution). Saved and restored like --clock_hz')
parser.add_argument('--caption_feed', default=None, type=float, metavar='P',
                    help='--inner_voice: on a random P of video caption ticks the next input is the '
                         'word the model sampled there instead of the true caption word (scheduled '
                         'sampling; the loss stays on the true word). Saved and restored like '
                         '--clock_hz')
parser.add_argument('--text_feed', default=None, type=float, metavar='P',
                    help='--inner_voice: on a random P of text-corpus ticks the input is the word '
                         'the model sampled at the previous tick instead of the true word '
                         '(scheduled sampling; the loss stays on the true word). Saved and '
                         'restored like --clock_hz')
parser.add_argument('--top_k',      default=None, type=int, metavar='K',
                    help='sample only from the K most likely words, wherever --min_p applies '
                         '(with --min_p too, a word must pass both; 0 = all words). Saved and '
                         'restored like --clock_hz')
parser.add_argument('--audio_hz',   default=None, type=float, metavar='A',
                    help='--clock_hz: the audio grid refreshes at A Hz (at multiples of 1/A s, as '
                         '--vision_hz does the picture) and is held in between (0 / unset: every '
                         'tick). Saved and restored like --clock_hz')
parser.add_argument('--speech_delay', default=None, type=float, metavar='S',
                    help='--clock_hz: each speech token is due S seconds after its estimated '
                         'end (words are spread evenly over a transcript segment, so the delay '
                         'absorbs timing error and its sound is heard by then). Saved and '
                         'restored like --clock_hz; changes the eval set\'s targets')
parser.add_argument('--speech_align', default=None, action=argparse.BooleanOptionalAction,
                    help='--fifo3: each speech token is due at the aligned end of its word '
                         '(tools/align_prep.py\'s CTC forced alignment, /data/finevideo_align) plus '
                         '--speech_delay, not spread evenly over its transcript segment. A '
                         'video without alignments is skipped, an example holding a segment '
                         'whose alignment failed or scored under --align_min is dropped. Saved '
                         'and restored like --clock_hz; changes the eval set\'s targets')
parser.add_argument('--align_min', default=None, type=float, metavar='P',
                    help='--speech_align: the lowest segment score (mean frame probability of '
                         'its aligned characters; low = not English, or not what was said) an '
                         'example may hold (default 0.5). Saved and restored like --clock_hz')
parser.add_argument('--write_surprise', default=None, metavar='rat,H[,MEAN] | LO,HI[,MEAN]',
                    help='each step, the slow registers (all but the plain copy) write at their '
                         'rate times a gain g from the surprise s = -log p of the text token just '
                         'read (from the state before it), so unexpected tokens are kept longer. '
                         'rat,H: g = H pm / ((H-1) p + pm), pm = exp(-running mean of s): smooth '
                         'and bounded, 1 at the mean surprise, toward H as p -> 0, then divided by '
                         'its running mean so the average write rate is unchanged. LO,HI: g = '
                         's / its running mean, clamped to [LO, HI]. off / 0: plain EMAs. '
                         'MEAN: the running mean to start from when the checkpoint has none '
                         '(default: measured in training; until then gain 1). '
                         'Saved and restored like --clock_hz')
parser.add_argument('--voice_drop', default=None, type=float, metavar='P',
                    help='--inner_voice: on a random P of silent ticks the model\'s own word is '
                         'not fed back (the input stays _PAD, no word) -- in training, eval, '
                         'video generation and the live player, where a dropped word is still '
                         'shown. 1 = silent ticks never see the model\'s own words. Saved and '
                         'restored like --clock_hz')
parser.add_argument('--fluency_target', default=0.0, type=float, metavar='PCT',
                    help='with --gen_score and --min_p: after each GEN sample from <NUL>, move '
                         '--min_p so its GENSCORE fluency averages PCT (above it: the text is '
                         'too predictable, lower --min_p; below: raise it). 0 = fixed --min_p')
parser.add_argument('--fluency_gain', default=0.5, type=float, metavar='G',
                    help='--fluency_target: log(min_p) moves by G x (target - fluency)/100 per '
                         'GEN sample')
parser.add_argument('--video',      default=None, metavar='FILE|eval',
                    help='--generate: play FILE live in a window with its sound while the model '
                         'captions it from <NUL>+--prompt, looping with a <NUL> between plays; '
                         '"eval" plays a random held-out FineVideo video and scrolls its '
                         'reference text beside the caption')
parser.add_argument('--video_rate', default=4.0, type=float, metavar='TOK_PER_S',
                    help='--video FILE: caption tokens per second of media (FineVideo mean 4.1; '
                         'eval uses the reference text\'s own rate)')
parser.add_argument('--video_sound', default='mimi', choices=['mimi', 'original'],
                    help='--video: play what the model hears (the Mimi codes it reads, decoded '
                         'back to sound) or the original soundtrack')
parser.add_argument('--video_seconds', default=0.0, type=float,
                    help='--video: stop after this many seconds (0: until x or the window closes)')
parser.add_argument('--video_save', default=None, metavar='PNG',
                    help='--video: write the window to PNG on exit')
parser.add_argument('--teach',      default=0, type=int, metavar='N',
                    help='active learning: load, run N teaching episodes at batch 1 on held-out qaipt pages, '
                         'report, exit (weights are never saved). Each episode reads a page from a zero '
                         'state, asks a question (--teach_ask), force-feeds the answer and takes SGD steps '
                         'on the answer tokens only (BatchNorm in inference mode, the gradient through '
                         'the register writes over the answer span), then quizzes it closed book')
parser.add_argument('--teach_ask',  default='data', choices=['data', 'model'],
                    help="--teach: 'data' = the page's own first Q/A pair; 'model' = the model writes the "
                         'question after "Q:" and --teach_teacher answers it from the page')
parser.add_argument('--teach_teacher', default='Qwen/Qwen2.5-1.5B-Instruct', metavar='MODEL',
                    help='--teach_ask model: the instruction-tuned LM that answers the questions')
parser.add_argument('--teach_lr',   default=1e-3, type=float, help='--teach: SGD learning rate')
parser.add_argument('--teach_steps', default=1, type=int, help='--teach: SGD steps per answer')
parser.add_argument('--teach_control', default=100, type=int, metavar='N',
                    help='--teach: untaught held-out Q/A pairs scored before and after the session')
parser.add_argument('--teach_skip', default=1000, type=int, metavar='N',
                    help='--teach: skip the first N held-out pages (the EVALQ set)')
parser.add_argument('--teach_para', default=True, action=argparse.BooleanOptionalAction,
                    help='--teach: also quiz a paraphrase of each question, written by --teach_teacher '
                         '(and, with --teach_control, the taught answer after an unrelated question)')
parser.add_argument('--teach_json', default=None, help='--teach: write every episode as JSON')
parser.add_argument('--eval',       default=False, action='store_true',
                    help='load, run the held-out eval protocol (EVAL lines + table), exit')
parser.add_argument('--eval_json',  default=None, help='--eval: also write results as JSON')
parser.add_argument('--eval_dump',  default=None, metavar='FILE',
                    help='--eval: also write each text eval corpus\'s documents as JSON token-id lists '
                         '(the targets, the opening _NULL dropped), to score other models on the same set')
parser.add_argument('--vis',        default=False, action='store_true',
                    help='live generation view: layer output and registers (std across '
                         'channels per grid cell), --write_gate rates (mean across channels) and '
                         'P(next token) with --vis_ptok; space pauses / resumes, x exits')
parser.add_argument('--vis_ptok',   default=False, action=argparse.BooleanOptionalAction,
                    help='--vis: also show the P(next token) map (the whole vocabulary as a grid)')
parser.add_argument('--vis_alt',    default='default', choices=['default', 'alt1'],
                    help='--vis layout: default, a column per --convdelta block with four rows, its input x, '
                         'u after the convs, y the memory read\'s 1x1 out and the output x\' (std across '
                         'channels per cell, see --vis_metric, as in vla_v594.svg), and P(next token) with --vis_ptok; '
                         'alt1, the full view (outputs, registers, ctx_cat grid, memories)')
parser.add_argument('--vis_metric', default='dev', choices=['dev', 'std'],
                    help='--vis_alt default maps per cell: dev, the RMS over channels of the change from '
                         'its running mean (EMA over --vis_ema ticks: what is new this tick); std, the std '
                         'across channels')
parser.add_argument('--vis_ema',    default=16.0, type=float, help='--vis_metric dev: the running mean\'s window, ticks')
parser.add_argument('--delay',      default=0.1,  type=float, help='--vis seconds per frame')
parser.add_argument('--cmap',       default='viridis', help='--vis colormap')
parser.add_argument('--push',       default=False, action='store_true',
                    help='push the --load checkpoint to the hub as --hub_repo, exit')
parser.add_argument('--hub_repo',   default='siliconperception/vla',
                    help="--push target; '-' writes --push_dir only")
parser.add_argument('--private',    default=False, action='store_true', help='--push: private repo')
parser.add_argument('--push_dir',   default=None, help='--push: local folder written first (default ./<repo name>)')
parser.add_argument('--card',       default=None, help='--push: model card (markdown) uploaded as README.md')
parser.add_argument('--hub_tag',    default=None, help='--push: tag the pushed commit (e.g. the run name)')
parser.add_argument('--release_every_h', default=0, type=float, metavar='H',
                    help='training: a weights release (tools/release_weights.py, run detached, nice, on the CPU) at the '
                         'first checkpoint step with EVALBL and EVALSB (--eval_babylm, --eval_bench), then at the first '
                         'such step at least H hours after the last; the checkpoint is copied to '
                         '--release_dir/<run>/<step>/ first. Dry run (the bundle only) unless --release_push')
parser.add_argument('--release_push', default=False, action=argparse.BooleanOptionalAction,
                    help='--release_every_h: upload to Hugging Face (release_weights.py --push: only if the primary '
                         'score beats the published weights, which must be this release\'s version)')
parser.add_argument('--release_src', default='tools/release', help='--release_every_h: release.json and the templates')
parser.add_argument('--release_dir', default='lab/releases', help='--release_every_h: where the bundles are written')
parser.add_argument('--pretrained', default=None, nargs='?', const='siliconperception/vla',
                    metavar='REPO', help='load weights + architecture from a hub repo')
parser.add_argument('--revision',   default=None, help='--pretrained: branch, tag or commit')
parser.add_argument('--verbose',    default=False, action='store_true',
                    help='print the model graph and parameter table in one-shot modes too')
args = parser.parse_args()
args.eval_bands = (args.eval_bands or "").strip("\x27\"")   # a shell-quoted empty value ('') is empty
if args.checkpoint is None:
    args.checkpoint = args.eval_interval or 4000
_continuous = {k.strip() for k in args.continuous.split(',') if k.strip()}   # example kinds
if _continuous - {'text', 'image', 'video'}:
    raise SystemExit(f'--continuous {args.continuous}: kinds are text, image and video')

_ONESHOT = (args.generate or args.eval or args.vis or args.push or args.free_run or
            args.prompt_tune or args.doc_score or args.teach or args.state_pca or args.attn_probe or
            args.traj)

# ── checkpoint ────────────────────────────────────────────────────────────────

_ARCH_ARGS = ('context', 'n_hidden', 'c_context', 'depth', 'kernel', 'tokenizer', 'word_vocab', 'word_unk', 'word_lower', 'word_numbers', 'word_digits', 'byte_onehot', 'ctx_ema',
              'ctx_read_norm', 'dec_tree_kernels', 'dec_width', 'bn_momentum', 'init',
              'image_encoder', 'audio_encoder', 'streams', 'linout_kernel', 'learn_win',
              'learn_regs', 'lmu', 'attn', 'attn_ch', 'attn_heads', 'attn_dim', 'attn_age', 'read_rmsnorm',
              'layers', 'write_gate', 'convdelta', 'cd_heads', 'cd_dim', 'cd_taps', 'lm', 'grid_hist', 'grid_spiral', 'grid_rings',
              'cd_convs', 'cd_fw', 'cd_fw_kernel', 'cd_fw_dk', 'cd_neg', 'cd_band', 'cd_gamma', 'cd_stem', 'cd_delta_first', 'grid_conv1d', 'cd_recur',
              'cd_no_res', 'cd_no_cat', 'cd_no_gp', 'cd_mem_res', 'cd_mix_out', 'cd_mix_ch', 'cd_no_bn', 'cd_tau', 'cd_beta',
              'cd_qkv_conv', 'dec_relu', 'dec_bn', 'cd_ceil', 'cd_act', 'cd_tau_cap', 'dec_pool', 'cd_vec',
              'cd_fixed_windows', 'cd_gate_z', 'cd_gate_sig', 'cd_mem')
# architecture switches that can be loaded onto a trained model: when given on the command line,
# the given value wins over the checkpoint's
_ARCH_SWITCHES = ('word_vocab', 'cd_neg', 'cd_band', 'cd_gamma', 'cd_taps', 'grid_hist', 'grid_spiral', 'convdelta', 'cd_tau',
                  'cd_qkv_conv', 'dec_tree_kernels', 'dec_relu', 'dec_bn', 'cd_tau_cap', 'cd_beta', 'cd_fixed_windows', 'cd_gate_z')


def _parse_mix():
    """[(corpus, slots)] summing to --batch: --mix shares by largest remainder, else --dataset."""
    if not args.mix:
        return [(args.dataset, args.batch)]
    names, w = [], []
    for part in args.mix.split(','):
        n, _, f = part.partition(':')
        names.append(n.strip())
        w.append(float(f) if f else 1.0)
    exact = [x / sum(w) * args.batch for x in w]
    cnt = [int(e) for e in exact]
    for i in sorted(range(len(names)), key=lambda i: exact[i] - cnt[i], reverse=True):
        if sum(cnt) < args.batch:
            cnt[i] += 1
    if 0 in cnt:
        raise SystemExit(f'--mix {args.mix}: {names[cnt.index(0)]} gets 0 of {args.batch} slots')
    return list(zip(names, cnt))


_MIX = _parse_mix()          # batch rows are assigned to corpora in this order
_ROW_CORPUS = [n for n, k in _MIX for _ in range(k)]
_IMAGE_ROWS = [r for r, n in enumerate(_ROW_CORPUS) if n in _IMAGE_DATASETS]
_VIDEO_ROWS = [r for r, n in enumerate(_ROW_CORPUS) if n in _VIDEO_DATASETS]
_MEDIA_DATASETS = set(_IMAGE_DATASETS) | set(_VIDEO_DATASETS)
# --imagine: the text rows, whose pictures are invented from their own text
_SYNTH_ROWS = [r for r, n in enumerate(_ROW_CORPUS) if n not in _MEDIA_DATASETS] if args.imagine else []
_names = [n.strip() for n in [n for n, _ in _MIX] + (args.eval_corpora or '').split(',')]
if args.image_encoder is None:     # on --load the checkpoint's value replaces this
    args.image_encoder = ('resnet50' if args.imagine or any(n in _MEDIA_DATASETS
                                                            for n in _names) else 'none')
if args.audio_encoder is None:
    args.audio_encoder = 'mimi' if any(n in _VIDEO_DATASETS for n in _names) else 'none'

# Checkpoints from before this rewrite carry every option the old script had. Those listed
# here are now fixed behaviour, so a checkpoint is loadable only if it used these values,
# i.e. if it is v395-type (or later, where the key is absent).
_FIXED_ARCH = dict(n_layers=1, linout=True, linin=False, ctx_mix='none',
                   ctx_first='blend', ctx_resid=True, ctx_resid_mode='sum', ctx_chain=False,
                   ctx_cat_in=True, ctx_cat_narrow=True, ctx_cat_kernel=1, ctx_cat_spatial=False,
                   no_text_proj=True, tok_norm=True, tok_gain=1.0, ctx_read_norm_mode='running',
                   ctx_read_gain='none', ctx_read_gate=False, ctx_learn_win=False,
                   ctx_warm=False, ctx_adapt=False, ctx_every=None, dff_write_scale=1.0,
                   dec_tree=True, dec_tree_linear=True, dec_depth=0, head_norm='none',
                   norm='batch', bn_affine=False, bn_track=True, bn_eps=1e-5, dff_norm='none',
                   qproj='none', tap=False, clip_dff=0.0, char_onehot=False)

_loaded_ckpt = None
_cd_grown = []               # --convdelta above a checkpoint's: the indices of the new blocks
_new_names = []              # regexes of parameters new on --load (not in the checkpoint's EMA)
_aud_switch = None           # --load with another --audio_encoder: (old, new)
_start_step = 0
_ckpt_plateau, _ckpt_log = None, ''
_ckpt_sharpctl = None
_start_exs = 0
_start_toks = 0
_start_exs_by = {}            # corpus -> examples trained, for the STEP ex_/ep_ columns
_HUB_ARGS = 'config.json'    # --push: the checkpoint's saved_args, step and examples beside model.safetensors (the
_HUB_ARGS_OLD = 'vla_args.json'  # Hub counts downloads by requests for config.json; the old name is written too)


def _hub_checkpoint(repo, revision=None):
    """--pretrained: a pushed repo (hub id or local folder) as the dict --load reads from a .pt."""
    from safetensors.torch import load_file
    if os.path.isdir(repo):
        get = lambda f: os.path.join(repo, f)
    else:
        from huggingface_hub import hf_hub_download
        get = lambda f: hf_hub_download(repo, f, revision=revision)
    try:
        meta = json.load(open(get(_HUB_ARGS)))
    except Exception:                                    # a repo or revision from before config.json
        meta = json.load(open(get(_HUB_ARGS_OLD)))
    return dict(meta, state_dict=load_file(get('model.safetensors')))


if args.pretrained and args.load:
    print(f'--pretrained overrides --load {args.load}')
    args.load = None
if args.pretrained:
    print(f'loading {args.pretrained} from the hub...')
    _loaded_ckpt = _hub_checkpoint(args.pretrained, args.revision)
elif args.load:
    _loaded_ckpt = torch.load(args.load, map_location='cpu', weights_only=True)
if _loaded_ckpt is not None:
    _saved = _loaded_ckpt['saved_args']
    _bad = {k: _saved[k] for k, v in _FIXED_ARCH.items() if k in _saved and _saved[k] != v}
    if _bad:
        raise SystemExit(f'{args.load or args.pretrained} is not a v395-type checkpoint: {_bad}')
    _aud_given = (args.audio_encoder if any(a == '--audio_encoder' or a.startswith('--audio_encoder=')
                                            for a in sys.argv) else None)
    for k in _ARCH_ARGS:
        if k in _saved:
            if k in _ARCH_SWITCHES and any(re.match(rf'--(no-)?{k}(=|$)', a) for a in sys.argv):
                if _saved[k] != getattr(args, k):
                    print(f'--{k}: {getattr(args, k)} (the checkpoint has {_saved[k]})', flush=True)
                continue             # given: a switch added to a trained model
            setattr(args, k, _saved[k])
    if _aud_given and _aud_given != (_saved.get('audio_encoder') or 'none'):
        _aud_switch = (_saved.get('audio_encoder') or 'none', _aud_given)   # a new audio encoder
        args.audio_encoder = _aud_given
    if 'full_crops' not in _saved and not any(a.startswith('--full_crops') for a in sys.argv):
        args.full_crops = 0.0         # trained before full views existed: keep its crops
    _start_step = int(_loaded_ckpt.get('step', 0))
    _ckpt_sharpctl = _loaded_ckpt.get('sharpctl')    # (--schedule sharp)
    _ckpt_plateau = _loaded_ckpt.get('plateau')      # (--schedule plateau; the checkpoint is
    _ckpt_log = _loaded_ckpt.get('log') or ''        #  released before the schedule is built)
    _start_exs = int(_loaded_ckpt.get('examples', 0))
    # tokens trained (one per row per step); a checkpoint from before the count: step x its batch
    _start_toks = int(_loaded_ckpt.get('tokens', _start_step * int(_saved.get('batch') or args.batch)))
    _start_exs_by = dict(_loaded_ckpt.get('examples_by', {}))
    for k in ('clock_hz', 'ctx_tau', 'vision_hz', 'audio_hz', 'inner_voice', 'min_p', 'top_k', 'voice_drop', 'caption_feed', 'text_feed', 'speech_delay', 'fifo3', 'nul_weight', 'loss_norm', 'speech_align', 'align_min', 'write_surprise', 'up_ema'):     # restored unless given
        if getattr(args, k) is None:
            setattr(args, k, _saved.get(k))
args.clock_hz = float(args.clock_hz or 0)
args.inner_voice = bool(args.inner_voice)
args.min_p = float(args.min_p or 0)
args.top_k = int(args.top_k or 0)
args.voice_drop = float(args.voice_drop or 0)
args.caption_feed = float(args.caption_feed or 0)
args.text_feed = float(args.text_feed or 0)
args.speech_delay = float(args.speech_delay or 0)
args.audio_hz = float(args.audio_hz or 0)
args.streams = int(args.streams or 1)
args.fifo3 = bool(args.fifo3)
args.speech_align = bool(args.speech_align)
if not 0 <= args.reset_prob <= 1:
    raise SystemExit(f'--reset_prob {args.reset_prob}: a probability, 0 .. 1')
_lm_from = None                 # --lm: the loaded checkpoint's media arch args, when it had any
if args.lm:
    _sv = _loaded_ckpt['saved_args'] if _loaded_ckpt is not None else {}   # (the checkpoint's own, not the
    if _loaded_ckpt is not None and (int(_sv.get('streams') or 1) != 1    # command line's media flags)
                                     or (_sv.get('audio_encoder') or 'none') != 'none'
                                     or (_sv.get('image_encoder') or 'none') != 'none'):
        _lm_from = dict(streams=int(_sv.get('streams') or 1), audio_encoder=_sv.get('audio_encoder') or 'none',
                        image_encoder=_sv.get('image_encoder') or 'none')
    args.streams, args.audio_encoder, args.image_encoder = 1, 'none', 'none'
    args.fifo3 = args.speech_align = args.inner_voice = False
    args.voice_drop = args.caption_feed = args.text_feed = 0.0
    _media = [n for n, _ in _MIX if n in _MEDIA_DATASETS]
    if _media:
        raise SystemExit(f'--lm: --mix has media corpora {_media}; give text corpora only')
if args.eval_recent and args.doc_log_len < 1 + args.eval_gen_prompt + args.eval_gen_len:
    raise SystemExit(f'--eval_recent: --doc_log_len {args.doc_log_len} is shorter than a prompt '
                     f'and its continuation ({1 + args.eval_gen_prompt + args.eval_gen_len})')
if args.write_surprise in (None, '', '0', 'off'):
    args.write_surprise = None
_surprise, _surp_init = None, None      # ('rat', H) or ('clamp', LO, HI); the starting mean
if args.write_surprise:
    _v = str(args.write_surprise).split(',')
    try:
        if _v[0] == 'rat' and len(_v) in (2, 3) and float(_v[1]) > 1:
            _surprise, _surp_init = ('rat', float(_v[1])), (float(_v[2]) if len(_v) == 3 else None)
        elif len(_v) in (2, 3) and 0 < float(_v[0]) <= 1 <= float(_v[1]):
            _surprise = ('clamp', float(_v[0]), float(_v[1]))
            _surp_init = float(_v[2]) if len(_v) == 3 else None
    except ValueError:
        pass
    if _surprise is None:
        raise SystemExit(f'--write_surprise {args.write_surprise}: want rat,H[,MEAN] with H > 1, '
                         f'or LO,HI[,MEAN] with 0 < LO <= 1 <= HI')
if args.ckpt_ticks and not args.convdelta and (args.bptt < 2 or args.learn_win or args.write_surprise
                        or (not args.read_rmsnorm and args.ctx_read_norm > 0)):
    # the backward recomputes each step: state kept outside the registers (the --learn_win
    # traces, the surprise and read-norm running means) would be advanced twice
    raise SystemExit('--ckpt_ticks needs --bptt > 1 and --read_rmsnorm (or --ctx_read_norm 0), '
                     'without --learn_win or --write_surprise')
args.align_min = 0.5 if args.align_min is None else float(args.align_min)
if args.speech_align and not (args.fifo3 and args.clock_hz):
    raise SystemExit('--speech_align needs --fifo3 and --clock_hz')
args.nul_weight = 0.2 if args.nul_weight is None else float(args.nul_weight)
args.loss_norm = args.loss_norm or 'weight'
if args.fifo3 and args.streams != 3:
    raise SystemExit('--fifo3 needs --streams 3')
if args.streams == 3:
    if not args.clock_hz:
        raise SystemExit('--streams 3 needs --clock_hz')
    if args.inner_voice or args.voice_drop or args.caption_feed or args.text_feed:
        raise SystemExit('--streams 3: the text stream is the inner voice; give --no-inner_voice '
                         'and no --voice_drop / --caption_feed / --text_feed')
if args.inner_voice and not args.clock_hz:
    raise SystemExit('--inner_voice needs --clock_hz')
if args.ctx_tau:
    if not args.clock_hz:
        raise SystemExit('--ctx_tau needs --clock_hz')
    args.ctx_ema = '' if str(args.ctx_tau) == 'none' else \
        ','.join(f'{float(t) * args.clock_hz:g}' for t in str(args.ctx_tau).split(',') if t.strip()) + ',1'


def _upgrade_state_dict(sd):
    """Rename a pre-rewrite (v395) state_dict to this model's module names."""
    out = {}
    for k, v in sd.items():
        k = re.sub(r'^(ctx_cat|linout)\.0\.', r'\1.', k)
        k = re.sub(r'^dec_tree\.layers\.(\d+)\.0\.', r'text_dec.tree.\1.', k)
        k = re.sub(r'^decoder\.proj\.', 'text_dec.proj.', k)
        k = re.sub(r'^lmhead\.', 'text_dec.lmhead.', k)
        if k == 'ctx_read_rms' and v.dim() == 2:
            v = v[0]
        if re.match(r'cd\.\d+\.qc_w$', k):          # --cd_qkv_conv as raw parameters (lag 0 first) -> the Conv3d
            k, v = k[:-5] + '.qc.weight', v.flip(1)[:, None].contiguous()
        elif re.match(r'cd\.\d+\.qc_b$', k):
            k = k[:-5] + '.qc.bias'
        out[k] = v
    return out


def _switch_audio_state_dict(sd, model, old, new):
    """--load with another --audio_encoder: ctx_cat's audio-grid columns are replaced by zeros
    of the new encoder's width, so the model starts deaf and learns to read the new grid."""
    sd = dict(sd)
    w = sd['ctx_cat.weight']
    o = model.c_text + model.img_width
    wo = _AUD_DIMS[old] if old != 'none' else 0
    sd['ctx_cat.weight'] = torch.cat([w[:, :o], w.new_zeros(w.shape[0], model.aud_width, 1, 1),
                                      w[:, o + wo:]], dim=1)
    print(f'--audio_encoder {new} (checkpoint: {old}): ctx_cat audio columns {wo} -> '
          f'{model.aud_width}, zero-initialized; ctx_cat {tuple(w.shape)} -> '
          f'{tuple(sd["ctx_cat.weight"].shape)}', flush=True)
    return sd


def _widen_state_dict(sd, model):
    """A one-stream state_dict -> streams 3: the voice and image decoders start as copies of
    the text decoder (its <NUL> logit included), the text decoder loses its <NUL> logit, and
    ctx_cat gets the voice and image token-grid columns as copies of the text token columns, so
    a caption word in either new stream reads as it did in the one stream."""
    sd = dict(sd)
    for k in [k for k in sd if k.startswith('text_dec.')]:
        for d in ('voc_dec', 'img_dec'):
            sd[d + k[len('text_dec'):]] = sd[k].clone()
        if k.startswith('text_dec.nul.'):
            del sd[k]
    w = sd['ctx_cat.weight']
    n_in = sum(model.in_widths[:len(model.in_widths) - 2])        # text, image, audio grids
    c = model.c_text
    sd['ctx_cat.weight'] = torch.cat([w[:, :n_in], w[:, :c], w[:, :c], w[:, n_in:]], dim=1)
    print(f'--streams 3: widened a one-stream checkpoint (voice/image decoders copied from the '
          f'text decoder; ctx_cat {tuple(w.shape)} -> {tuple(sd["ctx_cat.weight"].shape)})',
          flush=True)
    return sd


def _narrow_state_dict(sd, model, old):
    """--lm: a media state_dict (old: its streams, audio_encoder, image_encoder) -> this
    text-only model: the voice and image decoders and the frozen encoders go, and so do
    ctx_cat's input columns for the image grid, the audio grid and the voice/image token
    grids; the text token columns and everything after the inputs (registers) stay."""
    sd = {k: v for k, v in sd.items()
          if not k.startswith(('voc_dec.', 'img_dec.', 'aud_enc.', 'img_enc.'))}
    widths = ([('text', model.c_text)] +
              ([('image', 2048)] if old['image_encoder'] != 'none' else []) +
              ([('audio', _AUD_DIMS[old['audio_encoder']])] if old['audio_encoder'] != 'none' else []) +
              [('tok', model.c_text)] * (int(old['streams']) - 1))
    if 'ctx_cat.weight' not in sd:   # --cd_no_cat: no input columns to narrow
        return sd
    w = sd['ctx_cat.weight']
    keep, o = [], 0
    for name, n in widths:
        if name == 'text':
            keep.append(w[:, o:o + n])
        o += n
    sd['ctx_cat.weight'] = torch.cat(keep + [w[:, o:]], dim=1)
    print(f'--lm: narrowed a media checkpoint ({", ".join(n for n, _ in widths[1:])} inputs and the '
          f'voice/image decoders dropped; ctx_cat {tuple(w.shape)} -> {tuple(sd["ctx_cat.weight"].shape)})',
          flush=True)
    return sd


# ── log / device / seed ───────────────────────────────────────────────────────

if args.log is None:
    if _ONESHOT:
        args.log = os.devnull
    else:
        os.makedirs('log', exist_ok=True)
        stem = 'log/log.' + datetime.datetime.now().strftime('%Y.%m.%d-%H.%M.%S')
        args.log, n = stem, 1
        while os.path.exists(args.log):        # never interleave two runs in one file
            args.log, n = f'{stem}.{n}', n + 1
if args.device is None:
    args.device = 'cuda' if torch.cuda.is_available() else 'cpu'
if args.seed is None:
    args.seed = int.from_bytes(os.urandom(4), byteorder='big')
    print('seed', args.seed)
torch.manual_seed(args.seed)
if args.generate:                # --generate: only the text (and a one-line header), not the whole configuration
    import transformers
    transformers.utils.logging.disable_progress_bar()
else:
    print(args)
# a resumed run's log starts with the checkpoint's log, so chart.py sees one sequence
if _loaded_ckpt is not None and args.log != os.devnull and _loaded_ckpt.get('log'):
    with open(args.log, 'a') as f:
        f.write(_loaded_ckpt['log'].rstrip('\n') + '\n')


def _emit(line, stdout=True):
    """One line to stdout and the log."""
    if stdout:
        print(line, flush=True)
    with open(args.log, 'a') as f:
        print(line, file=f)


_emit(f'ARGS {args}', stdout=False)


def _viewer(inbox, stem, show, parent):
    """--gen_vis / --sample_vis, in their own process so the windows stay responsive between
    GEN steps. Two windows side by side across the top half of the screen (the bottom half
    is left for the log): GEN captions top-left, the training sample top-right. Each message
    redraws its window in place and saves it as <stem>.gen.png / <stem>.sample.png. Exits
    when the trainer does."""
    import textwrap
    if show:
        os.environ['QT_QPA_PLATFORM'] = 'xcb'         # XWayland: Qt may position windows
    import matplotlib
    if not show:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.style.use('dark_background')                  # the same look as --vis
    plt.rcParams['text.parse_math'] = False           # generated text may contain '$'
    plt.ion()
    figs = {}
    slot = {'gen': 0, 'sample': 1, 'imagine': 1, 'genv': 0, 'video': 1}
    title = {'gen': 'GEN captions', 'sample': 'TRAIN sample', 'imagine': 'TRAIN imagine',
             'genv': 'GEN video captions', 'video': 'TRAIN video'}
    cut = lambda t, n: t if len(t) <= n else t[:n - 3] + '...'

    def figure(kind):
        fig = figs.get(kind)
        if fig is not None and (not show or plt.fignum_exists(fig.number)):
            fig.clf()
            return fig
        fig = figs[kind] = plt.figure(figsize=(12.45, 6.6), dpi=100)    # a quarter screen
        fig.canvas.manager.set_window_title(f'{title[kind]} -- {args.log}')
        if show:
            plt.show(block=False)
            try:                                      # top half, side by side
                win = fig.canvas.manager.window
                g = win.screen().availableGeometry()
                w, h = g.width() // 2, g.height() // 2 - 40
                if w >= 640 and h >= 360:             # a bogus screen (display asleep at
                    win.setGeometry(g.x() + slot[kind] * w, g.y(), w, h)   # launch): keep figsize
            except Exception:
                pass
        return fig

    def draw_gen(fig, step, items):
        cols = min(4, len(items))
        rows = math.ceil(len(items) / cols)
        gs = fig.add_gridspec(2 * rows, cols, height_ratios=[2.6, 2.2] * rows, left=0.01,
                              right=0.99, top=0.93, bottom=0.01, wspace=0.06, hspace=0.2)
        for k, (img, name, cap, ref) in enumerate(items):
            r, c = divmod(k, cols)
            ax = fig.add_subplot(gs[2 * r, c])
            ax.imshow(img)
            ax.set_axis_off()
            ax.set_title(name, fontsize=8)
            tx = fig.add_subplot(gs[2 * r + 1, c])
            tx.set_axis_off()
            tx.text(0, 1, textwrap.fill(cut(cap, 150), 42), va='top', fontsize=8,
                    color='white', transform=tx.transAxes, clip_on=True)
            tx.text(0, 0, textwrap.fill('REF: ' + cut(ref, 130), 42), va='bottom', fontsize=8,
                    color='limegreen', transform=tx.transAxes, clip_on=True)
        fig.suptitle(f'GEN step {step}   {args.log}', family='monospace', fontsize=8)

    def draw_sample(fig, step, img, name, crops, toks):
        """The full image and caption, then one cell per token: the 224x224 crop the model
        saw at that step, labelled with the token it was reading (the first _SAMPLE_CELLS)."""
        n = len(toks)
        crops = crops[:_SAMPLE_CELLS]
        m = len(crops)
        cols = max(1, min(m, math.ceil(math.sqrt(m * 2.2))))
        rows = math.ceil(m / cols)
        gs = fig.add_gridspec(2, 2, height_ratios=[1, 2.6], width_ratios=[1, 2.4], left=0.01,
                              right=0.99, top=0.93, bottom=0.04, wspace=0.03, hspace=0.06)
        ax = fig.add_subplot(gs[0, 0])
        ax.imshow(img)
        ax.set_axis_off()
        ax.set_title(name, fontsize=8)
        tx = fig.add_subplot(gs[0, 1])
        tx.set_axis_off()
        tx.text(0, 1, textwrap.fill(cut(''.join(toks[1:]), 600), 110), va='top', fontsize=8,
                color='limegreen', transform=tx.transAxes, clip_on=True)
        sub = gs[1, :].subgridspec(rows, cols, wspace=0.04, hspace=0.35)
        for k, (crop, tok) in enumerate(zip(crops, toks)):
            a = fig.add_subplot(sub[k // cols, k % cols])
            a.imshow(crop)
            a.set_xticks([])
            a.set_yticks([])
            a.set_xlabel(tok.replace(' ', '·') or '∅', fontsize=8, labelpad=1,
                         family='monospace')
        fig.suptitle(f'TRAIN sample step {step}   {n} tokens   {args.log}', family='monospace',
                     fontsize=8)

    def draw_imagine(fig, step, text, n, spans):
        """--imagine: one recorded text example and the pictures invented for it, each
        labelled with the token span it was shown for and the prompt it was made from."""
        spans = [s for s in spans if s[1] < s[2]]
        m = max(1, len(spans))
        cols = max(1, min(m, math.ceil(math.sqrt(m * 2.2))))
        rows = math.ceil(m / cols)
        gs = fig.add_gridspec(2, 1, height_ratios=[1, 3.2], left=0.01, right=0.99, top=0.93,
                              bottom=0.08, hspace=0.06)        # room for 3-line labels
        tx = fig.add_subplot(gs[0])
        tx.set_axis_off()
        tx.text(0, 1, textwrap.fill(cut(text, 900), 170), va='top', fontsize=8,
                color='limegreen', transform=tx.transAxes, clip_on=True)
        sub = gs[1].subgridspec(rows, cols, wspace=0.06, hspace=0.75)
        for k, (im, a, b, span, prompt) in enumerate(spans):
            ax = fig.add_subplot(sub[k // cols, k % cols])
            ax.imshow(im)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f'[{a}:{b}] ' + cut(span.replace(chr(10), ' '), 18), fontsize=8,
                         family='monospace', pad=2)
            ax.set_xlabel(textwrap.fill(prompt[-56:].replace(chr(10), ' '), 28), fontsize=8,
                          labelpad=1, color='0.7')
        fig.suptitle(f'TRAIN imagine step {step}   {n} tokens   {len(spans)} pictures   '
                     f'{args.imagine}   {args.log}', family='monospace', fontsize=8)

    def spec_ax(ax, spec, ext, marks=()):
        """A spectrogram (0-8 kHz) over media time ext = (t0, t1) seconds."""
        if spec is None or spec.size < 2:
            ax.text(0.5, 0.5, 'no sound', ha='center', va='center', fontsize=8, color='0.6',
                    transform=ax.transAxes)
            ax.set_axis_off()
            return
        lo, hi = np.percentile(spec, 5), spec.max()
        ax.imshow(spec, origin='lower', aspect='auto', cmap='magma', vmin=lo, vmax=hi,
                  extent=(ext[0], ext[1], 0, 8))
        for t in marks:
            ax.axvline(t, color='cyan', lw=0.6, alpha=0.7)
        ax.set_yticks([0, 4, 8])
        ax.set_yticklabels(['0', '4k', '8k'], fontsize=7)
        ax.tick_params(axis='x', labelsize=7, pad=1)

    def draw_genv(fig, step, items):
        """Held-out clips: 4 frames (titled with their media time) and the spectrogram of the
        sound over the stretch captioned, then the caption generated with picture and sound
        (A+V, or see / hear / think) and the reference (REF), marked every _GENV_MARK s."""
        n = len(items)
        gs = fig.add_gridspec(n, 2, width_ratios=[1, 1.25], left=0.03, right=0.99, top=0.94,
                              bottom=0.03, wspace=0.03, hspace=0.3)
        colors = {'A+V': 'white', 'see': 'white', 'hear': 'white', 'think': 'skyblue'}
        for k, (strip, spec, name, caps, ftimes, ext) in enumerate(items):
            sub = gs[k, 0].subgridspec(2, 1, height_ratios=[1, 0.7], hspace=0.25)
            ax = fig.add_subplot(sub[0])
            ax.imshow(strip)
            w = strip.shape[1] / max(1, len(ftimes))  # each frame titled with its media time
            ax.set_xticks([(j + 0.5) * w for j in range(len(ftimes))])
            ax.set_xticklabels([f't={t:.1f}s' for t in ftimes], fontsize=7, color='0.7')
            ax.tick_params(length=0, pad=1)
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.set_title(name, fontsize=8, pad=2)
            sa = fig.add_subplot(sub[1])
            spec_ax(sa, spec, ext, ftimes)            # cyan: when those frames were shown
            tx = fig.add_subplot(gs[k, 1])
            tx.set_axis_off()
            dy = 0                                    # points below the top of the cell
            for lab, cap in caps.items():
                t = textwrap.fill(f'{lab}: ' + cut(cap.replace(chr(10), ' / '), 500), 100)
                tx.annotate(t, xy=(0, 1), xycoords='axes fraction', xytext=(0, -dy),
                            textcoords='offset points', va='top', fontsize=7.5,
                            color=colors.get(lab, 'limegreen'), annotation_clip=False)
                dy += 9.0 * (t.count(chr(10)) + 1) + 3
        fig.suptitle(f'GEN video step {step}   {args.log}', family='monospace', fontsize=8)

    def draw_video(fig, step, name, text, cells, spec, ext, n):
        """One training video example: its opening tokens, the frames shown while they were
        read (each titled with its token span and media time) and the sound's spectrogram with
        the frames' times marked."""
        m = max(1, len(cells))
        cols = min(m, 6)
        rows = math.ceil(m / cols)
        tracks = isinstance(text, list)   # --fifo3: [(stream, text marked [Ns])]
        gs = fig.add_gridspec(3, 1, height_ratios=[1.8 if tracks else 1.0, 1.55 * rows, 0.9],
                              left=0.04, right=0.99, top=0.93, bottom=0.05, hspace=0.18)
        tx = fig.add_subplot(gs[0])
        tx.set_axis_off()
        if tracks:                        # one block per stream, each in its own colour
            dy = 0
            for lab, t in text:
                t = textwrap.fill(f'{lab}: ' + cut(t, 560), 170)
                tx.annotate(t, xy=(0, 1), xycoords='axes fraction', xytext=(0, -dy),
                            textcoords='offset points', va='top', fontsize=8,
                            color={'see': 'white', 'hear': 'gold'}.get(lab, 'skyblue'),
                            annotation_clip=False)
                dy += 10.0 * (t.count(chr(10)) + 1) + 3
        else:
            tx.text(0, 1, textwrap.fill(cut(text.replace(chr(10), ' / '), 900), 170), va='top',
                    fontsize=8, color='limegreen', transform=tx.transAxes, clip_on=True)
        sub = gs[1].subgridspec(rows, cols, wspace=0.05, hspace=0.45)
        for k, (im, t, a, b, span) in enumerate(cells):
            ax = fig.add_subplot(sub[k // cols, k % cols])
            ax.imshow(im)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f'[{a}:{b}] ' + cut(span.replace(chr(10), ' '), 22), fontsize=8,
                         family='monospace', pad=2)
            ax.set_xlabel(f't={t:.1f}s', fontsize=8, labelpad=1, color='0.7')
        spec_ax(fig.add_subplot(gs[2]), spec, ext, [c[1] for c in cells])
        fig.suptitle(f'TRAIN video step {step}   {name}   {n}   {args.log}',
                     family='monospace', fontsize=8)

    draw = {'gen': draw_gen, 'sample': draw_sample, 'imagine': draw_imagine,
            'genv': draw_genv, 'video': draw_video}

    while os.getppid() == parent:
        try:
            msg = inbox.get(timeout=0.1)
        except queue.Empty:
            if show:
                for kind, fig in list(figs.items()):
                    if plt.fignum_exists(fig.number):
                        fig.canvas.flush_events()
                    else:
                        del figs[kind]                # closed by the user: reopen next time
            continue
        if msg is None:
            return
        kind = msg[0]
        try:
            fig = figure(kind)
            draw[kind](fig, *msg[1:])
            if stem:
                fig.savefig(f'{stem}.{kind}.png', dpi=100)
            if show:
                fig.canvas.draw()
                fig.canvas.flush_events()
        except Exception as e:                        # never lose the viewer to one panel
            print(f'viewer: {kind} panel failed: {e!r}', flush=True)


_gen_inbox = _gen_proc = None

if (not _ONESHOT and args.image_encoder != 'none'
        and ((args.gen_vis and args.gen_images) or args.sample_vis)):
    import multiprocessing
    _ctx = multiprocessing.get_context('fork')     # before CUDA and the data threads exist
    _gen_inbox = _ctx.Queue(maxsize=4)
    _gen_proc = _ctx.Process(target=_viewer, daemon=True, args=(
        _gen_inbox, None if args.log == os.devnull else args.log,
        bool(os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY')), os.getpid()))
    _gen_proc.start()

# ── model ─────────────────────────────────────────────────────────────────────


class ContextCNN(nn.Module):
    """The state update: depth x (conv -> BatchNorm(affine=False) -> ReLU) at constant width."""

    def __init__(self, width, depth, kernel, bn_momentum=0.1):
        super().__init__()
        self.layers = nn.ModuleList(
            nn.Sequential(nn.Conv2d(width, width, kernel, padding=kernel // 2),
                          nn.BatchNorm2d(width, affine=False, momentum=bn_momentum or None),
                          nn.ReLU())
            for _ in range(depth))

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


def _ema_powers(c, L):
    """c^0 .. c^L per channel [C, L + 1], by products."""
    pw = [torch.ones_like(c)]
    for _ in range(L):
        pw.append(pw[-1] * c)
    return torch.stack(pw, 1)


class _EmaScan(torch.autograd.Function):
    """--cd_gamma: one stage of the ladder over a sequence, chunkwise in parallel.
    s'(t) = s(t), or 0 entering a reset tick;  s(t+1) = c s'(t) + (1 - c) y(t);  s(0) = h0.
    y [B, T, C, P], c [C], reset [B, T] bool, h0 [B, C, P] -> (s'(t) for t < T [B, T, C, P], s(T)).
    Its backward is the same recurrence backwards in time (l(t) = dLoss/ds(t)):
       l(T) = dLoss/ds(T),  l(t) = keep(t) (g(t) + c l(t+1)),  g(t) = dLoss/ds'(t);
       dLoss/dy(t) = (1 - c) l(t+1),  dLoss/dc = sum l(t+1) (s'(t) - y(t)),  dLoss/dh0 = l(0);
    both directions write straight into their results, so autograd keeps only y and s'."""

    @staticmethod
    def forward(ctx, y, c, reset, h0, chunk):
        B, T, C, P = y.shape
        L = min(chunk, T)
        pw = _ema_powers(c, L)
        ar = torch.arange(L, device=y.device)
        s, out = h0, y.new_empty(B, T, C, P)
        for t0 in range(0, T, L):
            n = min(L, T - t0)
            yc, rc = y[:, t0:t0 + n], reset[:, t0:t0 + n]
            seg = torch.cumsum(rc.long(), 1)                               # resets so far in the chunk
            diff = ar[:n, None] - ar[None, :n] - 1                         # t - 1 - j
            D = (1 - c)[:, None, None] * pw[:, diff.clamp(min=0)] * (diff >= 0)   # [C, n, n]: j < t
            W = D[None] * (seg[:, :, None] == seg[:, None, :])[:, None]    # [B, C, n, n]
            rd = torch.einsum('bctj,bjcp->btcp', W, yc)                    # s'(t) from this chunk's y
            rd.add_((pw[:, :n].T[None] * (seg == 0)[:, :, None])[..., None] * s[:, None])   # ... and s(t0)
            out[:, t0:t0 + n] = rd
            s = c[None, :, None] * rd[:, -1] + (1 - c)[None, :, None] * yc[:, -1]
        ctx.save_for_backward(y, c, reset, out)
        ctx.chunk = chunk
        return out, s

    @staticmethod
    def backward(ctx, g, gT):
        y, c, reset, out = ctx.saved_tensors
        B, T, C, P = y.shape
        L = min(ctx.chunk, T)
        g = torch.zeros_like(y) if g is None else g
        lam = torch.zeros_like(y[:, 0]) if gT is None else gT              # l(t1), entering from the right
        pw = _ema_powers(c, L)
        ar = torch.arange(L, device=y.device)
        keep = ~reset
        dy, dc = torch.empty_like(y), torch.zeros_like(c)
        dy[:, -1] = (1 - c)[None, :, None] * lam
        dc += (lam * (out[:, -1] - y[:, -1])).sum((0, 2))
        for t1 in range(T, 0, -L):
            t0 = max(0, t1 - L)
            n = t1 - t0
            kc = keep[:, t0:t1]
            bc = torch.cumsum((~kc).long(), 1)                             # breaks in [t0, t]
            diff = ar[None, :n] - ar[:n, None]                             # j - t
            D = pw[:, diff.clamp(min=0)] * (diff >= 0)                     # [C, n, n]: c^(j-t), j >= t
            W = D[None] * ((bc[:, :, None] == bc[:, None, :]) & kc[:, :, None])[:, None]
            lc = torch.einsum('bctj,bjcp->btcp', W, g[:, t0:t1])          # l(t), t in the chunk
            lc.add_((pw[:, n - ar[:n]].T[None] * ((bc == bc[:, -1:]) & kc)[:, :, None])[..., None]
                    * lam[:, None])
            if t0 > 0:               # l(t) feeds dy(t-1) and dc
                dy[:, t0 - 1:t1 - 1] = (1 - c)[None, None, :, None] * lc
                dc += (lc * (out[:, t0 - 1:t1 - 1] - y[:, t0 - 1:t1 - 1])).sum((0, 1, 3))
            else:
                dy[:, :t1 - 1] = (1 - c)[None, None, :, None] * lc[:, 1:]
                dc += (lc[:, 1:] * (out[:, :t1 - 1] - y[:, :t1 - 1])).sum((0, 1, 3))
            lam = lc[:, 0]
        return dy, dc, None, lam, None


def _ema_scan(y, c, reset, h0, chunk=16):
    """--cd_gamma: one stage of the ladder (see _EmaScan) -> (s'(t) [B, T, C, P], s(T))."""
    return _EmaScan.apply(y, c, reset, h0, chunk)


def _spiral_cells(S):
    """The S*S cells of an SxS grid (S odd) in square-spiral order from the centre, as flat indices:
    each cell is a grid neighbour of the one before (right, down, left, up, legs 1, 1, 2, 2, ...)."""
    r = c = S // 2
    cells, d, leg = [r * S + c], 0, 1
    dirs = ((0, 1), (1, 0), (0, -1), (-1, 0))
    while len(cells) < S * S:
        for _ in range(2):
            for _ in range(leg):
                r, c = r + dirs[d][0], c + dirs[d][1]
                if 0 <= r < S and 0 <= c < S and len(cells) < S * S:
                    cells.append(r * S + c)
            d = (d + 1) % 4
        leg += 1
    return cells


def _delta_chunk(qc, kc, vc, bc, lc, rc, S):
    """_delta_scan's work on one chunk of ticks: -> (o [N, C, dv], S at its end)."""
    C = kc.shape[1]
    G = torch.cumsum(lc, 1)                                            # log decay since chunk start
    seg = torch.cumsum(rc.long(), 1)                                   # resets so far in the chunk
    tri = torch.ones(C, C, dtype=torch.bool, device=kc.device).tril()
    live = tri & (seg[:, :, None] == seg[:, None, :])                  # [N, r, i]: i reaches r
    Gam = torch.exp(torch.where(live, G[:, :, None] - G[:, None, :], float('-inf')))
    g0 = torch.exp(G) * (seg == 0)                                     # S0 reaches r
    A = (Gam * (kc @ kc.transpose(1, 2))).tril(-1)
    L = torch.eye(C, device=kc.device) + bc[:, :, None] * A
    Ut = torch.linalg.solve_triangular(L, bc[:, :, None] * vc, upper=False, unitriangular=True)
    Wk = torch.linalg.solve_triangular(L, (bc * g0)[:, :, None] * kc, upper=False, unitriangular=True)
    U = Ut - Wk @ S.transpose(1, 2)                                    # [N, C, dv]
    o = g0[:, :, None] * (qc @ S.transpose(1, 2)) + (Gam * (qc @ kc.transpose(1, 2))) @ U
    gC = Gam[:, -1]                                                    # [N, C]: i reaches the end
    return o, g0[:, -1, None, None] * S + (U * gC[:, :, None]).transpose(1, 2) @ kc



class _TauL2(torch.autograd.Function):
    """Identity on log a; backward adds c x d/d(log a) of sum (tau^2), tau = -1/log a (clamped at
    1e6 ticks): c 2 tau^3. A larger log a (nearer 0) is a longer window, so descent shortens it."""
    @staticmethod
    def forward(ctx, loga, c):
        ctx.save_for_backward(loga)
        ctx.c = c
        return loga.view_as(loga)

    @staticmethod
    def backward(ctx, g):
        loga, = ctx.saved_tensors
        tau = -1.0 / loga.float().clamp_max(-1e-6)
        return g + (ctx.c * 2.0 * tau ** 3).to(g.dtype), None

class _TauLadder(torch.autograd.Function):
    """Identity on log a [M, P, H]; backward adds c x d/d(log a) of sum_h (m_h - t_h)^2, m_h the mean of log tau
    = -log(-log a) over (M, P): per element c 2 (m_h - t_h) / N (-1 / log a)."""
    @staticmethod
    def forward(ctx, loga, c, t, cap=0.0):
        ctx.save_for_backward(loga, t)
        ctx.c, ctx.cap = c, cap
        return loga.view_as(loga)

    @staticmethod
    def backward(ctx, g):
        loga, t = ctx.saved_tensors
        la = loga.float()
        if ctx.cap:                                                     # --tau_ladder_cap: the ladder's own ceiling
            la = la - 1.0 / ctx.cap
        la = la.clamp_max(-1e-12)
        m = (-torch.log(-la)).mean((0, 1))                              # [H]
        n = la.shape[0] * la.shape[1]
        add = ctx.c * 2.0 * (m - t) / n * (-1.0 / la)
        return g + add.to(g.dtype), None, None, None


_ladder_step = 0                     # --tau_ladder: the training step (for the ramp)
_MEM_Q_ROWS = 8192                   # MEM p50 / p90: rows (token x position) sampled per head per training call
_TG_DECADES = (4, 5, 6, 7, 8)         # --cd_tau_cap: MEM lines' TG, shares of gate windows above 1e4 .. 1e8
_PL_NB = 48                          # --tau_pl: histogram bins over log tau


def _pl_shape():
    v = [float(x) for x in str(args.tau_pl_shape).split(',')]
    if len(v) != 4 or not (0 < v[1] < v[2] and 0 <= v[3] < 1):
        raise SystemExit(f'--tau_pl_shape {args.tau_pl_shape}: B,TMIN,TMAX,P0 with 0 < TMIN < TMAX, 0 <= P0 < 1')
    return tuple(v)


def _pl_u(loga):
    """log tau = -log(-log a), in float64; the 1e-30 keeps it finite (smoothly) if log a reaches 0."""
    return -torch.log(-loga.double() + 1e-30)


def _pl_grid(tmin, tmax, dtype=torch.float64, device=None):
    """Bin centres over log tau, log TMIN - 1 .. log TMAX + 2, and the bin width (also the width of
    the smooth TMIN edge)."""
    c = torch.linspace(math.log(tmin) - 1, math.log(tmax) + 2, _PL_NB, dtype=dtype, device=device)
    return c, float(c[1] - c[0])


def _pl_logz(b, tmin, tmax):
    """log of the power law's normalizer over log tau above the smooth TMIN edge (numerically)."""
    _, w = _pl_grid(tmin, tmax)
    u = torch.linspace(math.log(tmin) - 12, math.log(tmax) + 6, 40001, dtype=torch.float64)
    lp = torch.nn.functional.logsigmoid((u - math.log(tmin)) / w) - (b - 1) * u - torch.exp(u) / tmax
    return float(torch.logsumexp(lp, 0) + math.log(float(u[1] - u[0])))


def _pl_kl(u, shape, stride, logz):
    """--tau_pl: KL(q || p) of the windows u = log tau [n] (float64) from the target p: a share P0
    below TMIN (any shape: a free bin) and 1 - P0 as tau^-b exp(-tau/TMAX) above it. With pi the
    share below (smooth edge): KL = pi log(pi/P0) + (1-pi) log((1-pi)/(1-P0)) + (1-pi) KL_above,
    KL_above = E[(b-1) u + tau/TMAX] + log Z - H, the mean over every token above, H the entropy
    of a Gaussian-kernel histogram of every stride-th token's u (plus log bin width)."""
    b, tmin, tmax, p0 = shape
    c, w = _pl_grid(tmin, tmax, u.dtype, u.device)
    m = torch.sigmoid((u - math.log(tmin)) / w)                        # membership of tau >= TMIN
    pi = 1 - m.mean()
    ce = (m * ((b - 1) * u + torch.exp(u) / tmax)).sum() / (m.sum() + 1e-30)
    us, ms, cf = u[::stride].float(), m[::stride].float(), c.float()     # float32: the [n, bins] kernel
    k = (ms[:, None] * torch.exp(-0.5 * ((us[:, None] - cf[None, :]) / w) ** 2)).sum(0).double()
    q = k / (k.sum() + 1e-30)
    H = -(q * torch.log(q + 1e-12)).sum() + math.log(w)
    kb = (pi * torch.log((pi + 1e-12) / p0) if p0 > 0 else 0) + (1 - pi) * torch.log((1 - pi + 1e-12) / (1 - p0))
    return kb + (1 - pi) * (ce + logz - H)


class _TauPL(torch.autograd.Function):
    """--tau_pl: identity on log a; backward adds c x d/d(log a) of _pl_kl (u = log tau,
    du/d(log a) = tau)."""
    @staticmethod
    def forward(ctx, loga, c, shape, stride, logz):
        ctx.save_for_backward(loga)
        ctx.c, ctx.shape, ctx.stride, ctx.logz = c, shape, stride, logz
        return loga.view_as(loga)

    @staticmethod
    def backward(ctx, g):
        loga, = ctx.saved_tensors
        with torch.enable_grad():
            u = _pl_u(loga).reshape(-1).detach().requires_grad_(True)
            gu, = torch.autograd.grad(_pl_kl(u, ctx.shape, ctx.stride, ctx.logz), u)
        return g + (ctx.c * gu * torch.exp(u.detach())).view_as(loga).to(g.dtype), None, None, None, None

def _delta_scan(q, k, v, beta, loga, reset, S0, chunk=64, grid=None, ckpt=True):
    """--convdelta: the gated delta rule over a sequence, chunkwise in parallel.
    q, k [N, T, dk] (L2-normalized), v [N, T, dv], beta, loga [N, T] (write strength, log decay),
    reset [N, T] bool (the state entering that tick is zero), S0 [N, dv, dk]
    -> (o [N, T, dv], S_T [N, dv, dk]), the same as stepping, per tick,
       S <- a S (I - b k k^T) + b v k^T  (S = 0 first where reset),  o = S q.
    Within a chunk the updates are u_r k_r^T with u_r = b_r (v_r - a_r S_{r-1} k_r), solved
    for all r at once from a unit lower-triangular system (the WY form of the delta rule).
    Under autograd (and ckpt) each chunk is checkpointed: only the chunk-boundary states [N, dv, dk]
    are kept, and a chunk's own state-sized products are rebuilt in the backward (they grow as d^2).
    ckpt=False (--no-cd_scan_ckpt under --ckpt_ticks, the block already checkpointed): one forward
    of the scan fewer, its whole window's products held in the block's backward instead.
    grid=(B, P, H): q, k, v [B, T, P, H, d], beta, loga [B, T, P, H], reset [B, T] instead (N = B P H),
    and o comes back [B, T, P, H, dv]; each chunk is put in the [N, C, ...] order on its own, so no
    whole-window copy of the inputs is made."""
    T = k.shape[1]
    if grid is None:
        take = lambda t, sl: t[:, sl]
    else:
        B, P, H = grid

        def take(t, sl):                                                   # [B, C, P, H, ...] -> [N, C, ...]
            t = t[:, sl]
            if t.dim() == 2:                                               # reset [B, C]
                return t[:, None, None, :].expand(B, P, H, t.shape[1]).reshape(B * P * H, t.shape[1])
            return t.permute(0, 2, 3, 1, *range(4, t.dim())).reshape(B * P * H, t.shape[1], *t.shape[4:])

    def run(q, k, v, beta, loga, reset, S, c0):                            # one chunk, from the whole window
        sl = slice(c0, min(T, c0 + chunk))
        return _delta_chunk(take(q, sl), take(k, sl), take(v, sl), take(beta, sl), take(loga, sl),
                            take(reset, sl), S)
    outs, S = [], S0
    for c0 in range(0, T, chunk):
        if ckpt and torch.is_grad_enabled():   # the checkpoint keeps the window's tensors, not chunk copies
            o, S = torch.utils.checkpoint.checkpoint(run, q, k, v, beta, loga, reset, S, c0, use_reentrant=False)
        else:
            o, S = run(q, k, v, beta, loga, reset, S, c0)
        if grid is not None:
            o = o.view(B, P, H, o.shape[1], -1).permute(0, 3, 1, 2, 4)
        outs.append(o)
    return torch.cat(outs, 1), S


def _convfw_chunk(q, k, v, b, loga, reset, S_):
    """_convfw_scan's work on one chunk of ticks: -> (o [N, C, P, dv], S at its end)."""
    N, C, P, D = k.shape
    G = torch.cumsum(loga, 1)
    seg = torch.cumsum(reset.long(), 1)
    live = torch.ones(C, C, dtype=torch.bool, device=k.device).tril() & (seg[:, :, None] == seg[:, None, :])
    Gam = torch.exp(torch.where(live, G[:, :, None] - G[:, None, :], float('-inf')))
    g0 = torch.exp(G) * (seg == 0)
    kc, qc = k.reshape(N, C * P, D), q.reshape(N, C * P, D)
    vc, bc = v.reshape(N, C * P, -1), b.reshape(N, C * P)
    tick = torch.arange(C, device=k.device).repeat_interleave(P)
    GI = Gam[:, tick][:, :, tick]
    A = GI * (tick[:, None] > tick[None, :]) * (kc @ kc.transpose(1, 2))
    L = torch.eye(C * P, dtype=k.dtype, device=k.device) + bc[:, :, None] * A
    g0i = g0[:, tick]
    Ut = torch.linalg.solve_triangular(L, bc[:, :, None] * vc, upper=False, unitriangular=True)
    Wk = torch.linalg.solve_triangular(L, (bc * g0i)[:, :, None] * kc, upper=False, unitriangular=True)
    U = Ut - Wk @ S_.transpose(1, 2)
    o = (g0i[:, :, None] * (qc @ S_.transpose(1, 2)) +
         (GI * (tick[:, None] >= tick[None, :]) * (qc @ kc.transpose(1, 2))) @ U).view(N, C, P, -1)
    return o, g0[:, -1, None, None] * S_ + (U * Gam[:, -1][:, tick][:, :, None]).transpose(1, 2) @ kc


def _convfw_scan(q, k, v, b, loga, reset, S0, chunk=8):
    """--cd_fw: the conv fast-weight delta rule over a sequence, chunkwise in parallel.
    q, k [N, T, P, D] (unit keys / queries: 3x3 patches, or per position), v [N, T, P, dv],
    b [N, T, P] (beta / P), loga [N, T], reset [N, T] (zero state entering that tick), S0 [N, dv, D]
    -> (o [N, T, P, dv], S_T), the same as stepping S <- a S (I - sum_p b_p k_p k_p^T) + sum_p b_p
    v_p k_p^T, o_p = S q_p. Each tick's P writes all read S_{t-1}: within a chunk the items (tick,
    position) solve a unit block-lower-triangular system (items of one tick do not see each other),
    as in _delta_scan. Under autograd each chunk is checkpointed: its (C P)^2 matrices are rebuilt in
    the backward instead of kept for every chunk of the window."""
    T = k.shape[1]
    outs, S_ = [], S0
    for c0 in range(0, T, chunk):
        sl = slice(c0, min(T, c0 + chunk))
        args_ = (q[:, sl], k[:, sl], v[:, sl], b[:, sl], loga[:, sl], reset[:, sl], S_)
        if torch.is_grad_enabled():
            o, S_ = torch.utils.checkpoint.checkpoint(_convfw_chunk, *args_, use_reentrant=False)
        else:
            o, S_ = _convfw_chunk(*args_)
        outs.append(o)
    return torch.cat(outs, 1), S_


def _block_taus(tau, n, H, flag='--cd_tau'):
    """--cd_tau (--cd_beta, --cd_init_tau, --cd_init_beta) -> one comma list (or None) per block: the same H
    values for every block, H per block separated by ';', or all n*H in one list, block by block."""
    if not tau:
        return [None] * n
    t = str(tau)
    if ';' in t:
        parts = [p.strip() for p in t.split(';') if p.strip()]
        if len(parts) != n:
            raise SystemExit(f'{flag} {tau}: {len(parts)} blocks given, the model has {n} (--convdelta)')
        return parts
    v = [x.strip() for x in t.split(',') if x.strip()]
    if len(v) == n * H and n > 1:
        return [','.join(v[b * H:(b + 1) * H]) for b in range(n)]
    return [t] * n


# --cd_act dwgate: the gate's starting slope (sigmoid(1.702 x) ~ gelu's gate) and the convs' he-style gain for it,
# 1 / sqrt(E[(z sigmoid(1.702 z))^2]) for z ~ N(0, 1) (solved numerically; sqrt(2) is relu's)
_DWGATE_C0 = 1.702
_DWGATE_ACTS = ('dwgate', 'dwpwgate', 'pwdwgate', 'pwgate')
_DWGATE_GAIN = 1.5393


class _DWGate(nn.Module):
    """--cd_act dwgate: y -> y sigmoid(dw(y / r)), r the RMS of y over channels at each position, dw a depthwise
    3x3 conv (starting as 1.702 at the centre: y sigmoid(1.702 y / r)). Scale-free: the gate does not move when
    y is scaled, so a small signal is neither lost nor left linear."""
    def __init__(self, C, pw=None):
        super().__init__()
        # a 1x1 starting as the identity: after dw (--cd_act dwpwgate) or before it (pwdwgate); pwgate: the 1x1
        # alone, starting as 1.702 x the identity, and no dw
        self.dw = None if pw == 'only' else nn.Conv2d(C, C, 3, padding=1, groups=C)
        self.pw = nn.Conv2d(C, C, 1) if pw else None
        self.pw_first = pw == 'before'
        with torch.no_grad():
            if self.dw is not None:
                self.dw.weight.zero_()
                self.dw.weight[:, 0, 1, 1] = _DWGATE_C0
                self.dw.bias.zero_()
            if pw:
                self.pw.weight.copy_(torch.eye(C)[:, :, None, None] * (_DWGATE_C0 if self.dw is None else 1.0))
                self.pw.bias.zero_()

    def forward(self, y):
        yf = y.float()
        z = yf * torch.rsqrt(yf.pow(2).mean(1, keepdim=True) + 1e-12)   # (the floor: finite gradients where y = 0)
        z = z.to(y.dtype)
        if self.pw is None:
            g = self.dw(z)
        elif self.dw is None:
            g = self.pw(z)
        elif self.pw_first:
            g = self.dw(self.pw(z))
        else:
            g = self.pw(self.dw(z))
        return y * torch.sigmoid(g)


class ConvDeltaBlock(nn.Module):
    """--convdelta: one residual block. Per tick, on x [B, C, S, S]:
         u = x + TimeConv(RMS(x))            causal depthwise conv over this and the last
                                             taps-1 ticks' RMS(x) (a FIFO in the state)
         u = u + ReLU(BN(conv3x3(ReLU(BN(conv3x3(u))))))
         q, k, v, b, a = 1x1 convs of u     (H heads of d at each position; q, k L2-normalized;
                                             b = sigmoid, a = exp(-exp(lam_h) * 2 sigmoid))
         S = a S (I - b k k^T) + b v k^T    a d x d memory per head and grid position
         x' = u + out(S q)                   out starts at zero
    (--cd_recur: u = x + ReLU(BN(conv3x3(...(u[t-1])))), the convs on the last tick's u, carried
    in the state; the convs then run tick by tick in seq.)
    (--cd_delta_first: the convs come last, on x' = u + out(S q), u without them.)
    (--cd_no_res: neither add, u = convs(x) and x' = out(S q); with --cd_delta_first x' = convs(out(S q));
    --cd_mem_res keeps the second, x' = u + out(S q).)
    The convs never read the state, so a whole sequence runs at once (seq) and only the
    memories S are carried tick to tick (_delta_scan); step does one tick."""

    def __init__(self, C, H, d, taps, S, bn_momentum=0.1, n_convs=2, fw=0, fw_chunk=2, fw_kernel=0, fw_dk=64,
                 neg=False, band=0.0, gamma=False, delta_first=False, recur=False, no_res=False,
                 mem_res=False, mix_out=False, mix_ch=0, no_bn=False, tau=None, qkv_conv=None, ceil=False, act='relu',
                 beta=None, gate_z=False, gate_sig=False, mem='delta'):
        super().__init__()
        self.acc = mem == 'acc'                # --cd_mem acc: the accumulator memory (see _acc_seq)
        self.tern = mem == 'tern'              # --cd_mem tern: the ternary sign registers (see _tern_seq)
        self.res = not no_res                  # --cd_no_res: no residual adds around the convs ...
        self.mem_res = self.res or bool(mem_res)   # ... nor (unless --cd_mem_res) around the memory
        if no_res and recur:
            raise SystemExit('--cd_no_res does not combine with --cd_recur')
        self.delta_first = bool(delta_first)   # --cd_delta_first: the memories, then the convs
        self.recur = bool(recur)               # --cd_recur: the convs read the last tick's u
        if self.recur and self.delta_first:
            raise SystemExit('--cd_recur does not combine with --cd_delta_first')
        self.C, self.H, self.d, self.taps, self.S = C, H, d, taps, S
        self.fw, self.fw_chunk = int(fw), int(fw_chunk)
        # fw_kernel 0: keys/queries are the 3x3 patches of a 1x1 projection (memory d x 9d, a 3x3
        # kernel); K >= 1: each position's own key/query (memory d x fw_dk, a 1x1 kernel) from a KxK
        # projection, no patches
        self.fw_k = int(fw_kernel or 0)
        self.fw_D = int(fw_dk) if self.fw_k else 9 * d
        self.tconv = nn.Parameter(torch.zeros(taps, C)) if taps else None  # [lag, channel]; 0: none
        # --cd_gamma: the FIFO is a gamma ladder, c = 0.99 tanh(gz) per channel (0: the FIFO)
        self.gz = nn.Parameter(torch.zeros(C)) if gamma and taps > 1 else None
        bn = dict(affine=False, momentum=bn_momentum or None)
        Cm = int(mix_ch or 0) or C             # --cd_mix_ch: the convs' own width
        if Cm != C and not mix_out:
            raise SystemExit('--cd_mix_ch needs --cd_mix_out (the 1x1 back to --c_context)')
        self.mix = nn.Sequential(*[m for j in range(int(n_convs)) for m in
                                   (nn.Conv2d(C if j == 0 else Cm, Cm, 3, padding=1),
                                    nn.Identity() if no_bn else nn.BatchNorm2d(Cm, **bn),
                                    _DWGate(Cm, {'dwpwgate': 'after', 'pwdwgate': 'before', 'pwgate': 'only'}.get(act)) if act in _DWGATE_ACTS else nn.SiLU() if act == 'silu' else nn.ReLU())])
        if getattr(args, 'cd_mix_init', 'default') == 'he':   # --cd_mix_init he: Kaiming for ReLU, bias zero
            with torch.no_grad():
                for m in self.mix:
                    if isinstance(m, nn.Conv2d):
                        if act in _DWGATE_ACTS:  # std g / sqrt(fan_in): E[(z sigmoid(1.702 z))^2] g^2 = 1, z ~ N(0, 1)
                            m.weight.normal_(0.0, _DWGATE_GAIN / math.sqrt(m.weight[0].numel()))
                        else:
                            nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                        m.bias.zero_()
        if mix_out:                  # --cd_mix_out: a 1x1 conv after the convs, starting as the identity
            self.mix.append(nn.Conv2d(Cm, C, 1))
            with torch.no_grad():
                if Cm == C:
                    self.mix[-1].weight.copy_(torch.eye(C)[:, :, None, None])
                elif self.res:       # (--cd_mix_ch, with the skip: zero, the block starts as the skip)
                    self.mix[-1].weight.zero_()
                else:                # (no skip: semi-orthogonal, the convs' output gets through)
                    self.mix[-1].weight.copy_(nn.init.orthogonal_(torch.empty(C, Cm))[:, :, None, None])
                self.mix[-1].bias.zero_()
        # --cd_fw F: F conv fast-weight heads, each one memory [d, 9 d] shared by every position
        # (a 3x3 kernel over the key grid): written from every position's 3x3 key patch at once,
        # read by convolving it over the query grid (see _convfw_scan)
        if self.fw:
            self.fw_qkv = (nn.Conv2d(C, self.fw * (2 * self.fw_D + d), self.fw_k, padding=self.fw_k // 2)
                           if self.fw_k else nn.Conv2d(C, 3 * self.fw * d, 1))
            self.fw_beta = nn.Conv2d(C, self.fw, 1)                        # per position
            self.fw_alpha = nn.Conv2d(C, self.fw, 1)                       # on the grid mean: per head
            with torch.no_grad():
                for m in (self.fw_beta, self.fw_alpha):
                    m.weight.zero_()
                    m.bias.zero_()
            wf = torch.logspace(math.log10(16), math.log10(1024), self.fw) if self.fw > 1 else torch.tensor([64.0])
            self.fw_lam = nn.Parameter(-torch.log(wf))
        if self.acc or self.tern:    # the delta memory's modules not built
            if taps or recur or delta_first or self.fw or qkv_conv or not self.mem_res:
                raise SystemExit(f'--cd_mem {mem}: not with --cd_taps, --cd_recur, --cd_delta_first, --cd_fw, '
                                 '--cd_qkv_conv or without the residual (--cd_mem_res)')
            if self.acc:             # H projections C -> C, one per head
                self.accw = nn.Parameter(torch.empty(H, C, C))
                with torch.no_grad():
                    for h in range(H):   # a 1x1 conv's default init (uniform, 1 / sqrt(C)), x --cd_out_init
                        nn.init.kaiming_uniform_(self.accw[h], a=math.sqrt(5))
                    self.accw.mul_(getattr(args, 'cd_out_init', 0) or 1.0)
            else:                    # tern: w_h (C -> 1) per head, the rows of tw; v_h (1 -> C), the columns of tv
                self.tw = nn.Parameter(torch.empty(H, C))
                self.tv = nn.Parameter(torch.empty(C, H))
                with torch.no_grad():
                    nn.init.kaiming_uniform_(self.tw, a=math.sqrt(5))          # uniform, 1 / sqrt(C)
                    nn.init.kaiming_uniform_(self.tv, a=math.sqrt(5))          # uniform, 1 / sqrt(H)
                    self.tv.mul_(getattr(args, 'cd_out_init', 0) or 1.0)
            self.qc_s, self.qc_t, self.sig, self.stats = 0, 0, False, None
            self.mem_acc, self.mem_n, self.sat_acc = None, 0, None
            self.band, self.ceil, self.tau, self.tau_c, self.beta_c, self.zgate, self.neg = 0.0, False, None, None, None, None, None
            self.lam = nn.Parameter(torch.zeros(H), requires_grad=False)   # (unused: keeps the window code's loops working)
            return
        self.qkv = nn.Conv2d(C, 3 * H * d, 1)
        # --cd_qkv_conv SxSxT: qkv += depthwise (S x S over the grid, T causal taps over ticks) conv of
        # the last T ticks' qkv; zero at the start. self.qc: an nn.Conv3d over (ticks, grid), depthwise
        # (groups 3Hd), weight [3Hd, 1, T, S, S] with the oldest tick first, unpadded in ticks (causal)
        self.qc_s, self.qc_t = 0, 0
        if qkv_conv:
            m_ = re.fullmatch(r'(\d+)x(\d+)x(\d+)', str(qkv_conv).strip())
            if not m_ or m_.group(1) != m_.group(2) or int(m_.group(1)) % 2 == 0 or int(m_.group(3)) < 1:
                raise SystemExit(f'--cd_qkv_conv {qkv_conv}: SxSxT with S odd, e.g. 3x3x4')
            self.qc_s, self.qc_t = int(m_.group(1)), int(m_.group(3))
            self.qc = nn.Conv3d(3 * H * d, 3 * H * d, (self.qc_t, self.qc_s, self.qc_s), groups=3 * H * d,
                                padding=(0, self.qc_s // 2, self.qc_s // 2))
            with torch.no_grad():
                self.qc.weight.zero_()
                self.qc.bias.zero_()
        self.gates = nn.Conv2d(C, 2 * H, 1)                                # beta, alpha logits
        with torch.no_grad():
            self.gates.weight.zero_()
            self.gates.bias.zero_()
        # --cd_gate_z: log a = -(1/w) 2 sigmoid(g) e^z, z starts at zero (the gate unchanged): no w/2 floor
        self.zgate = nn.Conv2d(C, H, 1) if gate_z else None
        if gate_z:
            with torch.no_grad():
                self.zgate.weight.zero_()
                self.zgate.bias.zero_()
        # --cd_neg: beta = sigmoid(g) (1 + tanh(n)) in (0, 2); n starts at zero (beta unchanged)
        self.neg = nn.Conv2d(C, H, 1) if neg else None
        if neg:
            with torch.no_grad():
                self.neg.weight.zero_()
                self.neg.bias.zero_()
        # base decay windows log-spaced 4 .. 4096 ticks over the heads
        w = torch.logspace(math.log10(4), math.log10(4096), H) if H > 1 else torch.tensor([64.0])
        self.lam = nn.Parameter(-torch.log(w))
        self.scan_ckpt = True        # each scan chunk checkpointed (off under a block checkpoint)
        self.stats = None            # training: [3, H], the last window's median log tau, mean beta and mean sigmoid(g_a) per head
        self.mem_acc, self.mem_n = None, 0   # MEM lines: [3, H] sums since the last MEM line (see _proj)
        self.sat_acc = None          # SAT lines: [5, H] saturated fractions x rows since the last MEM line
        # --cd_band F: the window stays within [w/F, w F] and w is fixed
        self.band = float(band or 0)
        if self.band:
            self.lam.requires_grad_(False)
        # --cd_ceil: tau = 0.05 + 2 w sigmoid(g), a smooth ceiling 2w (w learned)
        self.ceil = bool(ceil)
        if self.ceil and self.band:
            raise SystemExit('--cd_ceil does not combine with --cd_band')
        if gate_z and (self.ceil or self.band or tau):
            raise SystemExit('--cd_gate_z extends the default gate: not with --cd_ceil, --cd_band or --cd_tau')
        # --cd_gate_sig: a = sigmoid(g + logit(exp(-1/w))), the keep fraction in (0, 1) like beta
        self.sig = bool(gate_sig)
        if self.sig and (self.ceil or self.band or tau or gate_z):
            raise SystemExit('--cd_gate_sig replaces the default gate: not with --cd_ceil, --cd_band, --cd_tau or --cd_gate_z')
        # --cd_tau: a fixed decay per head, log a = -1/T_h (no gate, lam unused and frozen)
        self.tau = [float(t) for t in str(tau).split(',') if t.strip()] if tau else None
        self.tau_c = None            # --cd_tau with --cd_band: the fixed base windows, the gate still on
        if self.tau is not None:
            if len(self.tau) != H or min(self.tau) <= 0:
                raise SystemExit(f'--cd_tau {tau}: {H} positive windows, one per head (--cd_heads)')
            if self.band:            # log a = -(1/T_h) F^tanh(g): the window within [T_h/F, T_h F]
                self.tau_c, self.tau = self.tau, None
                with torch.no_grad():
                    self.lam.copy_(-torch.log(torch.tensor(self.tau_c)))
            self.lam.requires_grad_(False)
        # --cd_beta: a fixed write strength per head (no beta gate)
        self.beta_c = [float(x) for x in str(beta).split(',') if x.strip()] if beta else None
        if self.beta_c is not None:
            if len(self.beta_c) != H or not all(0 < x < 2 for x in self.beta_c):
                raise SystemExit(f'--cd_beta {beta}: {H} values in (0, 2), one per head (--cd_heads)')
            if neg:
                raise SystemExit('--cd_beta does not combine with --cd_neg')
        self.out = nn.Conv2d((H + self.fw) * d, C, 1)
        if self.mem_res:             # (no add here: the default init, else the convs see a constant)
            with torch.no_grad():    # --cd_out_init F: F x the default init instead of zero (bias zero)
                if getattr(args, 'cd_out_init', 0):
                    self.out.weight.mul_(args.cd_out_init)
                else:
                    self.out.weight.zero_()
                self.out.bias.zero_()

    @property
    def fw_ch(self):
        """--cd_fw: state channels holding the conv memories (F x d x 9d values, padded to the grid)."""
        return -(-self.fw * self.d * self.fw_D // (self.S * self.S)) if self.fw else 0

    @property
    def state_ch(self):
        """State channels per grid position: the memories, the FIFO of past RMS(x), (--cd_recur) the
        last tick's u, the conv memories. (--cd_mem acc: the heads' mean state, C.)"""
        if self.acc:
            return self.C
        if self.tern:                # (--cd_mem tern: H trits, stored as 1 - s)
            return self.H
        return (self.H * self.d * self.d + max(self.taps - 1, 0) * self.C + self.C * self.recur + self.fw_ch
                + self.qc_ch)

    @property
    def qc_ch(self):
        """--cd_qkv_conv: state channels for the FIFO of the last T-1 ticks' qkv (newest first), at the end."""
        return max(self.qc_t - 1, 0) * 3 * self.H * self.d

    def _qconv(self, qkv, fifo, reset, B, T):
        """--cd_qkv_conv over a window: qkv [B*T, Q, S, S] (this window's, Q = 3Hd), fifo [B, n, Q, S, S]
        (the n = T-1 ticks before it, newest first), reset [B, T] or None -> (qkv + the conv [B*T, Q, S, S],
        the FIFO after the last tick [B, n, Q, S, S]). A tap never reaches back across a reset. Under
        (No checkpoint of its own: --ckpt_ticks recomputes the block anyway.)"""
        Q, S, n = qkv.shape[1], self.S, self.qc_t - 1
        z = qkv.view(B, T, Q, S, S)
        if reset is None:
            reset = torch.zeros(B, T, dtype=torch.bool, device=qkv.device)
        doc = torch.cat([reset.new_zeros(B, n, dtype=torch.long), torch.cumsum(reset.long(), 1)], 1)
        if not reset[:, 1:].any() and not getattr(self, '_qc_loop', False):
            # no reset after tick 0: the Conv3d over (ticks, grid); a reset at tick 0 drops the FIFO
            f = fifo.to(z.dtype) * (~reset[:, 0]).to(z.dtype)[:, None, None, None, None] if n else None
            ext = torch.cat([f.flip(1), z], 1) if n else z                              # oldest first
            y = self.qc(ext.transpose(1, 2)).to(qkv.dtype)                              # [B, Q, T, S, S]
            y = qkv + y.transpose(1, 2).reshape(B * T, Q, S, S)
        else:                        # resets inside the window: lag by lag, masked (the Conv3d's taps as conv2ds)
            ext = torch.cat([fifo.flip(1).to(z.dtype), z], 1) if n else z
            y = qkv + self.qc.bias.to(qkv.dtype)[None, :, None, None]
            for j in range(self.qc_t):                                               # lag j
                src = ext[:, n - j:n - j + T]
                if j:
                    ok = (doc[:, n - j:n - j + T] == doc[:, n:]).to(z.dtype)
                    src = src * ok[:, :, None, None, None]
                y = y + F.conv2d(src.reshape(B * T, Q, S, S), self.qc.weight[:, :, self.qc_t - 1 - j].to(qkv.dtype),
                                 padding=self.qc_s // 2, groups=Q)
        if n:
            ext = torch.cat([fifo.flip(1).to(z.dtype), z], 1)
            last = ext[:, T:].flip(1)                                                 # newest first
            okl = (doc[:, T:].flip(1) == doc[:, -1:]).to(z.dtype)
            end = last * okl[:, :, None, None, None]
        else:
            end = None
        return y, end

    def _branch(self, u):
        """The spatial mixing branch alone; the convs in bf16 on the GPU."""
        with torch.autocast(u.device.type, dtype=torch.bfloat16, enabled=u.is_cuda):
            return self.mix(u).to(u.dtype)

    @contextlib.contextmanager
    def _bn_hold(self):
        """A checkpointed tick's recompute leaves the convs' BatchNorm statistics as they were."""
        bns = [m for m in self.mix if isinstance(m, nn.BatchNorm2d)]
        saved = [(m.momentum, m.num_batches_tracked.clone()) for m in bns]
        for m in bns:
            m.momentum = 0.0
        try:
            yield
        finally:
            for m, (mo, n) in zip(bns, saved):
                m.momentum = mo
                m.num_batches_tracked.copy_(n)

    def _fw_get(self, st):
        """The conv memories of a block state [B, state_ch, S, S] -> [B * F, d, 9 d]."""
        o = self.state_ch - self.fw_ch
        return st[:, o:].flatten(1)[:, :self.fw * self.d * self.fw_D].reshape(-1, self.d, self.fw_D)

    def _fw_put(self, Sf, B):
        """[B * F, d, 9 d] -> the state's conv-memory channels [B, fw_ch, S, S]."""
        h = Sf.new_zeros(B, self.fw_ch * self.S * self.S)
        h[:, :self.fw * self.d * self.fw_D] = Sf.reshape(B, -1)
        return h.view(B, self.fw_ch, self.S, self.S)

    def _fw_proj(self, u):
        """u [M, C, S, S] -> q, k [M, F, P, 9d] (unit 3x3 patches), v [M, F, P, d], b [M, F, P]
        (beta / P), loga [M, F]."""
        M, P, F_, d, S = u.shape[0], self.S * self.S, self.fw, self.d, self.S
        with torch.autocast(u.device.type, dtype=torch.bfloat16, enabled=u.is_cuda):
            qkv = self.fw_qkv(u)
        b = torch.sigmoid(self.fw_beta(u)).view(M, F_, P) / P
        loga = -self.fw_lam.exp() * 2 * torch.sigmoid(self.fw_alpha(u.mean((2, 3), keepdim=True)).view(M, F_))
        if self.fw_k:                # each position's own key and query
            D = self.fw_D
            q, k, v = qkv.to(u.dtype).view(M, F_, 2 * D + d, P).transpose(2, 3).split([D, D, d], -1)
            return F.normalize(q, dim=-1), F.normalize(k, dim=-1), v, b, loga
        q, k, v = qkv.to(u.dtype).view(M, 3, F_ * d, S, S).unbind(1)

        def patch(x):
            return F.normalize(F.unfold(x, 3, padding=1).view(M, F_, d * 9, P).transpose(2, 3), dim=-1)
        return patch(q), patch(k), v.view(M, F_, d, P).transpose(2, 3), b, loga

    def _mixed(self, u):
        """u + the spatial mixing branch; the convs in bf16 on the GPU. --cd_mix_ckpt: recomputed in the
        backward (exact; the BatchNorm statistics held), so the window keeps only the branch's input."""
        if getattr(args, 'cd_mix_ckpt', False) and torch.is_grad_enabled():
            m = torch.utils.checkpoint.checkpoint(self._branch, u, use_reentrant=False,
                                                  context_fn=lambda: (contextlib.nullcontext(), self._bn_hold()))
        else:
            m = self._branch(u)
        return u + m if self.res else m

    def _proj(self, u, qc=None):
        """u [M, C, S, S] -> q, k, v [M, P, H, d] (P = S*S positions), beta, loga [M, P, H].
        --cd_qkv_conv: qc = (fifo [B, n, Q, S, S], reset [B, T] or None, B, T); the FIFO after the
        window is left in self.qc_end."""
        M, P, H, d = u.shape[0], self.S * self.S, self.H, self.d
        with torch.autocast(u.device.type, dtype=torch.bfloat16, enabled=u.is_cuda):
            qkv = self.qkv(u)
            if self.qc_t:
                qkv, self.qc_end = self._qconv(qkv, *qc)
        q, k, v = qkv.to(u.dtype).view(M, 3, H, d, P).permute(1, 0, 4, 2, 3).unbind(0)
        q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
        gb, ga = self.gates(u).view(M, 2, H, P).permute(1, 0, 3, 2).unbind(0)
        if self.beta_c is not None:  # --cd_beta: constant per head
            beta = torch.tensor(self.beta_c, device=gb.device, dtype=gb.dtype).expand_as(gb).contiguous()
        else:
            beta = torch.sigmoid(gb)
        if self.neg is not None:
            beta = beta * (1 + torch.tanh(self.neg(u).view(M, H, P).transpose(1, 2)))
        if self.tau is not None:     # --cd_tau: constant per head
            loga = (-1.0 / torch.tensor(self.tau, device=beta.device, dtype=beta.dtype)).expand_as(beta).contiguous()
        elif self.band:
            loga = -self.lam.exp() * self.band ** torch.tanh(ga)
        elif self.sig:               # --cd_gate_sig: a = sigmoid(g + c), c = logit(exp(-1/w)): tau = w at g = 0
            r_ = self.lam.exp()                                   # 1/w
            loga = F.logsigmoid(ga + (-r_ - torch.log(-torch.expm1(-r_))))
        elif self.ceil:              # --cd_ceil: tau in (0.05, 2w + 0.05), smooth both ends
            loga = -1.0 / (0.05 + 2 * torch.sigmoid(ga) / self.lam.exp())
        else:
            loga = -self.lam.exp() * 2 * torch.sigmoid(ga)
            if self.zgate is not None:   # --cd_gate_z: e^z scales the decay rate, so tau has no floor
                loga = loga * self.zgate(u).view(M, H, P).transpose(1, 2).exp()
        if getattr(args, 'cd_tau_cap', 0):  # smooth ceiling tau < C: loga never reaches 0
            loga = loga - 1.0 / args.cd_tau_cap
        if self.training and args.tau_l2 and loga.requires_grad:
            loga = self._tau_l2(loga)
        if self.training and args.tau_pl and loga.requires_grad:
            loga = self._tau_pl(loga)
        if self.training and args.tau_ladder and loga.requires_grad:
            loga = self._tau_ladder(loga)
        if self.training:            # for the STEP line's tau, beta and the MEM lines
            with torch.no_grad():
                # MEM lines, uncapped and averaged over every training call since the last MEM line (weighted
                # by its rows): the mean forgetting rate 1/tau = -log a (hm = 1 / its mean, the harmonic-mean
                # window: no single gate can swamp it) and the median and 90th percentile of log tau (a sample)
                r = -loga.detach().float().flatten(0, -2)                    # [M*P, H] 1/tau per tick
                smp = r[::max(1, r.shape[0] // _MEM_Q_ROWS)]
                ql = torch.quantile(-torch.log(smp.clamp_min(1e-38)),
                                    torch.tensor([0.5, 0.9], device=r.device), dim=0)   # [2, H] log tau
                acc = torch.cat([r.mean(0, keepdim=True), ql]) * loga.shape[0]
                # per head, this call's median log tau (uncapped: the STEP line's tau is exp of its mean over
                # heads and blocks, the geometric mean of the medians) and mean write strength
                # (and the forget gate's dial sigmoid(g_a), mean per head: --cd_gate_sig's fgate, 0.5 = the base window)
                self.stats = torch.stack([ql[0], beta.detach().float().mean((0, 1)),
                                          torch.sigmoid(ga.detach().float()).mean((0, 1))])
                self.mem_acc = acc if self.mem_acc is None else self.mem_acc + acc
                self.mem_n += loga.shape[0]
                # SAT lines: per head, the share of entries in a gate's flat tail, where sigmoid' = s (1 - s)
                # < 0.01 (|g| > 4.6) and its gradient is gone: the forget gate high (tau at its floor w/2; e^z
                # can still shorten it under --cd_gate_z) and low (tau ~ unbounded), the write gate high and low
                # (none under --cd_beta), and a = exp(log a) underflowed to 0 in fp32 (log a < -87)
                # (--cd_gate_sig has no flat tail in log tau: there a_hi = windows past 65,536 ticks, a_lo = keep
                # fraction below 1 %, the board wiped every tick)
                ahi = (loga.detach() > -1.0 / 65536) if self.sig else (ga > _SAT_G)
                alo = (loga.detach() < math.log(0.01)) if self.sig else (ga < -_SAT_G)
                sat = torch.stack([ahi.float().mean((0, 1)), alo.float().mean((0, 1)),
                                   (gb > _SAT_G).float().mean((0, 1)) if self.beta_c is None else torch.zeros_like(ga[0, 0]),
                                   (gb < -_SAT_G).float().mean((0, 1)) if self.beta_c is None else torch.zeros_like(ga[0, 0]),
                                   (loga.detach() < -87.0).float().mean((0, 1))]).float() * loga.shape[0]
                self.sat_acc = sat if self.sat_acc is None else self.sat_acc + sat
                if getattr(args, 'cd_tau_cap', 0) or args.tau_ladder:   # the gate's own window, before any ceiling
                    cap_ = 1.0 / args.cd_tau_cap if getattr(args, 'cd_tau_cap', 0) else 0.0   # (exact inverse)
                    tg = (-(loga.detach().float() + cap_)).clamp_min(1e-30).reciprocal()
                    self.tg_share = torch.stack([(tg > 10.0 ** e).float().mean() for e in _TG_DECADES])
        return q, k, v, beta, loga

    def _tau_ladder(self, loga):
        """--tau_ladder: loga unchanged, the ladder penalty's gradient added in backward; the heads ranked by their
        mean log tau in this call, each pulled toward its rank's log-spaced target. Weighted by this call's share
        of a training window (a window may run in chunks). Records LAD for the MEM lines."""
        lo, hi = (float(x) for x in str(args.tau_ladder_range).split(':'))
        H = loga.shape[-1]
        with torch.no_grad():
            la = loga.detach().float() - (1.0 / args.tau_ladder_cap if args.tau_ladder_cap else 0.0)
            m = (-torch.log((-la).clamp_min(1e-12))).mean((0, 1))
            tg = torch.linspace(math.log(lo), math.log(hi), H, device=loga.device)
            t = torch.empty_like(m)
            t[torch.argsort(m)] = tg                                        # rank r -> the r-th target
            self.lad_pen = float(((m - t) ** 2).mean())
        ramp = min(1.0, max(0, _ladder_step - _start_step) / args.tau_ladder_ramp) if args.tau_ladder_ramp else 1.0
        share = loga.shape[0] / max(1, args.batch * args.bptt)
        coef = args.tau_ladder * ramp * share / (H * max(1, int(args.convdelta or 1)))
        return _TauLadder.apply(loga, coef, t, float(args.tau_ladder_cap or 0.0))

    def _tau_l2(self, loga):
        """--tau_l2: loga unchanged, with the penalty's gradient added in backward (no loss term:
        it survives the block checkpoint's recompute). Records the penalty and each head's
        largest tau for the MEM lines."""
        coef = args.tau_l2 / max(1, int(args.convdelta or 1))         # the blocks' mean
        with torch.no_grad():
            tau = (-1.0 / loga.detach().float().clamp_max(-1e-6))
            self.tau_pen = ((tau / args.tau_l2_ref) ** 2).mean()
            self.tau_hi = tau.flatten(0, -2).amax(0)
        return _TauL2.apply(loga, coef / (args.tau_l2_ref ** 2 * loga.numel()))

    def _tau_pl(self, loga):
        """--tau_pl: loga unchanged, the KL's gradient added in backward. Records the KL estimate
        (nats) for the MEM lines."""
        shape = _pl_shape()
        n, PH = loga.numel(), loga.shape[-1] * (loga.shape[-2] if loga.dim() > 1 else 1)
        stride = max(1, n // 65536)
        while math.gcd(stride, PH) != 1:   # every head and grid position sampled
            stride += 1
        if getattr(self, '_pl_z', None) is None:
            self._pl_z = _pl_logz(*shape[:3])
        with torch.no_grad():
            self.tau_pl_kl = float(_pl_kl(_pl_u(loga.detach()).reshape(-1), shape, stride, self._pl_z))
        coef = args.tau_pl / max(1, int(args.convdelta or 1))         # the blocks' mean
        return _TauPL.apply(loga, coef, shape, stride, self._pl_z)

    def _acc_proj(self, u):
        """--cd_mem acc: this tick's write, the heads' mean projection mean_h(W_h u) = (mean_h W_h) u, fp32."""
        return F.conv2d(u.float(), self.accw.mean(0)[:, :, None, None])

    def _acc_seq(self, u, st, reset, B, T):
        """--cd_mem acc over a window: u [B*T, C, S, S], st [B, C, S, S] (the mean state entering tick 0), reset
        [B, T] -> (x' = u + s_t [B, T, C, S, S], s after the last tick). s_t = s_{t-1} + p_t, zero entering a
        tick that starts a document: a cumulative sum restarted at each reset."""
        C, S = self.C, self.S
        p = self._acc_proj(u).view(B, T, C, S, S)
        cs = torch.cumsum(p, 1)                                           # inclusive
        t_ = torch.arange(T, device=u.device)
        last = torch.cummax(torch.where(reset, t_, -1), 1).values          # the latest reset at or before t, -1 none
        ex = cs - p                                                       # exclusive: the sum before tick t
        base = torch.gather(ex, 1, last.clamp_min(0)[:, :, None, None, None].expand_as(ex))
        s = torch.where((last >= 0)[:, :, None, None, None], cs - base, cs + st.float()[:, None])
        x = u.view(B, T, C, S, S) + s.to(u.dtype)
        return x, s[:, -1].to(st.dtype)

    def _tern_stats(self, z, s):
        """--cd_mem tern, training: accumulate per head, weighted by rows, for the MEM lines: the flip rate (share of
        ticks with t = -1, the register toggling), the share of the state at -1, the share of |z| < 1 (where tanh' >
        0.42: the surrogate's gradient), and a sample of |z|; self.stats = this window's [flip, state -1] per head."""
        n = z.shape[0]
        zf = z.transpose(1, 2).flatten(2)                                            # [B, H, T*P] -> per head
        flip = (zf < 0).float().mean((0, 2))
        neg = (s < 0).float().transpose(1, 2).flatten(2).mean((0, 2))
        near = (zf.abs() < 1).float().mean((0, 2))
        zs = zf[:, :, ::max(1, zf.shape[2] // 64)].abs().transpose(0, 1).flatten(1)    # [H, samples]
        zmed = zs.median(1).values
        acc = torch.stack([flip, neg, near, zmed]) * n
        self.stats = torch.stack([flip, neg])
        self.mem_acc = acc if self.mem_acc is None else self.mem_acc + acc
        self.mem_n += n

    def _tern_out(self, s):
        """--cd_mem tern: the heads' mean read-out, mean_h v_h s_h = V s / H: s [M, H, S, S] -> [M, C, S, S]."""
        return F.conv2d(s, self.tv[:, :, None, None]) / self.H

    def _tern_seq(self, u, st, reset, B, T):
        """--cd_mem tern over a window: u [B*T, C, S, S], st [B, H, S, S] (1 - s entering tick 0), reset [B, T] ->
        (x' [B, T, C, S, S], 1 - s after the last tick). s_t = sign(z_t) s_{t-1}, +1 entering a document's first tick:
        a cumulative product restarted at each reset, t = -1 if z < 0 else +1 (zero positive). As a cumprod (exact:
        every factor is +-1), the segment's product divided by its part before the reset (so no gradient crosses a
        reset). Forward exact, backward tanh'(z). Training: the statistics for the MEM lines and the STEP line's flip."""
        H, S = self.H, self.S
        z = F.conv2d(u.float(), self.tw[:, :, None, None]).view(B, T, H, S, S)
        th = torch.tanh(z)
        a = th + (torch.where(z < 0, -1.0, 1.0) - th).detach()                       # +-1 forward, tanh' backward
        A = torch.cumprod(a, 1)
        exA = torch.cat([torch.ones_like(A[:, :1]), A[:, :-1]], 1)                     # the product before tick t
        t_ = torch.arange(T, device=u.device)
        last = torch.cummax(torch.where(reset, t_, -1), 1).values                     # latest reset at or before t
        idx = last.clamp_min(0)[:, :, None, None, None].expand_as(A)
        seg = A / torch.gather(exA, 1, idx)                                           # product since that reset
        had = (last >= 0)[:, :, None, None, None]
        s0 = (1 - st.float())[:, None]                                                # the state entering tick 0
        s = torch.where(had, seg, A * s0)
        if self.training:
            self._tern_stats(z.detach(), s.detach())
        o = self._tern_out(s.flatten(0, 1))
        x = u.view(B, T, *u.shape[1:]) + o.view(B, T, -1, S, S).to(u.dtype)
        return x, (1 - s[:, -1]).to(st.dtype)

    def _read_out(self, o, M):
        """o [M, P, H (+ F), d] -> the block's addend [M, C, S, S]."""
        return self.out(o.permute(0, 2, 3, 1).reshape(M, -1, self.S, self.S))

    def step(self, x, st):
        """One tick: x [B, C, S, S], st [B, state_ch, S, S] -> (x', st')."""
        B, P, H, d, C = x.shape[0], self.S * self.S, self.H, self.d, self.C
        if self.acc:                 # --cd_mem acc: s += mean_h(W_h) u, x' = u + s
            u = self._mixed(x)
            s = st + self._acc_proj(u)
            return u + s.to(u.dtype), s
        if self.tern:                # --cd_mem tern: s <- sign(w . u) s, x' = u + V s / H
            u = self._mixed(x)
            z = F.conv2d(u.float(), self.tw[:, :, None, None])
            s = (1 - st.float()) * torch.where(z < 0, -1.0, 1.0)
            return u + self._tern_out(s).to(u.dtype), (1 - s).to(st.dtype)
        nm = H * d * d
        Sm = st[:, :nm].reshape(B, H, d, d, P).permute(0, 4, 1, 2, 3)      # [B, P, H, dv, dk]
        if self.taps:
            fifo = st[:, nm:nm + (self.taps - 1) * C].reshape(B, self.taps - 1, C, self.S, self.S)   # newest first
            r = _rms_pos(x)
            hist = torch.cat([r[:, None], fifo], 1)                        # lags 0 .. taps-1
            u = x + (hist * self.tconv[None, :, :, None, None]).sum(1)
        else:                        # --cd_taps 0: no time conv
            u = x
        if self.recur:               # the convs on the last tick's u
            o_ = nm + max(self.taps - 1, 0) * C
            u = u + self._branch(st[:, o_:o_ + C])
        elif not self.delta_first:
            u = self._mixed(u)
        qc = None
        if self.qc_t:
            o_ = self.state_ch - self.qc_ch
            qc = (st[:, o_:].reshape(B, self.qc_t - 1, 3 * H * d, self.S, self.S), None, B, 1)
        q, k, v, beta, loga = self._proj(u, qc)
        a, b = loga.exp()[..., None, None], beta[..., None, None]
        Sk = Sm @ k[..., None]                                             # [B, P, H, dv, 1]
        Sm = a * Sm - (a * b) * Sk @ k[..., None, :] + b * v[..., None] @ k[..., None, :]
        o = (Sm @ q[..., None])[..., 0]
        parts = [Sm.permute(0, 2, 3, 4, 1).reshape(B, nm, self.S, self.S)]
        if self.taps:
            nxt = hist[:, :self.taps - 1]                                  # the FIFO shifted by a tick
            if self.gz is not None:  # the gamma ladder: each stage leaks toward the one below
                c = 0.99 * torch.tanh(self.gz)[None, None, :, None, None]
                nxt = c * fifo + (1 - c) * nxt
            parts.append(nxt.reshape(B, -1, self.S, self.S))
        if self.recur:
            parts.append(u)
        if self.fw:                  # the conv memories: one rank-P write per head
            fq, fk, fv, fb, fa = self._fw_proj(u)
            Sf = self._fw_get(st)
            a2 = fa.reshape(-1).exp()[:, None, None]
            fk, fq = fk.flatten(0, 1), fq.flatten(0, 1)
            Sk = fk @ Sf.transpose(1, 2)
            Sf = a2 * Sf + (fb.reshape(-1, P)[..., None] * (fv.flatten(0, 1) - a2 * Sk)).transpose(1, 2) @ fk
            o = torch.cat([o, (fq @ Sf.transpose(1, 2)).view(B, self.fw, P, d).transpose(1, 2)], 2)
            parts.append(self._fw_put(Sf, B))
        if self.qc_ch:
            parts.append(self.qc_end.reshape(B, self.qc_ch, self.S, self.S).to(st.dtype))
        x = u + self._read_out(o, B) if self.mem_res else self._read_out(o, B)
        if self.delta_first:
            x = self._mixed(x)
        return x, torch.cat(parts, 1)

    def _ladder(self, r, reset, fifo):
        """--cd_gamma over a window: r [B, T, C, S, S] (RMS(x)), fifo [B, n, C, S, S] the stages
        entering it -> (the time conv's sum over r and the stages [B, T, C, S, S], the stages after
        the last tick [B, n, C, S, S])."""
        B, T, C = r.shape[:3]
        c, P_ = 0.99 * torch.tanh(self.gz), self.S * self.S
        stage, y, ends = r.reshape(B, T, C, P_), r * self.tconv[0][None, None, :, None, None], []
        for j in range(1, self.taps):
            stage, sT = _ema_scan(stage, c, reset, fifo[:, j - 1].reshape(B, C, P_))
            y = y.addcmul_(stage.view(B, T, C, self.S, self.S), self.tconv[j][None, None, :, None, None])
            ends.append(sT.view(B, C, self.S, self.S))
        return y, torch.stack(ends, 1)

    def _memory(self, u, st, reset, B, T, chunk):
        """seq's memories over the window: u [B*T, C, S, S] -> (u + their read-out, the memories' end
        state, the conv memories' end state or None)."""
        P, H, d = self.S * self.S, self.H, self.d
        nm = H * d * d
        SfT = None
        qc = None
        if self.qc_t:
            o_ = self.state_ch - self.qc_ch
            qc = (st[:, o_:].reshape(B, self.qc_t - 1, 3 * H * d, self.S, self.S), reset, B, T)
        q, k, v, beta, loga = (t.unflatten(0, (B, T)) for t in self._proj(u, qc))   # [B, T, P, H, ...]
        S0 = st[:, :nm].reshape(B, H, d, d, P).permute(0, 4, 1, 2, 3).reshape(B * P * H, d, d)
        o, ST = _delta_scan(q, k, v, beta, loga, reset, S0, chunk, grid=(B, P, H), ckpt=self.scan_ckpt)
        o = o.reshape(B * T, P, H, d)
        if self.fw:                  # the conv memories over the window
            fq, fk, fv, fb, fa = self._fw_proj(u)                          # [B*T, F, P, ...]

            def fh(t):                                                     # -> [B*F, T, ...]
                t = t.view(B, T, self.fw, *t.shape[2:])
                return t.transpose(1, 2).reshape(B * self.fw, T, *t.shape[3:])
            rsf = reset[:, None, :].expand(B, self.fw, T).reshape(B * self.fw, T)
            of, SfT = _convfw_scan(fh(fq), fh(fk), fh(fv), fh(fb), fh(fa), rsf, self._fw_get(st), self.fw_chunk)
            of = of.view(B, self.fw, T, P, d).permute(0, 2, 3, 1, 4).reshape(B * T, P, self.fw, d)
            o = torch.cat([o, of], 2)
        x = u + self._read_out(o, B * T) if self.mem_res else self._read_out(o, B * T)
        return x, ST, SfT

    def seq(self, x, st, reset, chunk=64):
        """A sequence: x [B, T, C, S, S], st [B, state_ch, S, S] entering tick 0, reset [B, T]
        (zero state entering that tick) -> (x' [B, T, C, S, S], st' after the last tick)."""
        B, T, C = x.shape[:3]
        P, H, d, n = self.S * self.S, self.H, self.d, max(self.taps - 1, 0)
        nm = H * d * d
        fifo = st[:, nm:nm + n * C].reshape(B, n, C, self.S, self.S)
        r = _rms_pos(x.flatten(0, 1)).view(B, T, C, self.S, self.S) if self.taps else None
        if not self.taps:            # --cd_taps 0: no time conv
            y = 0
        elif self.gz is not None:      # --cd_gamma: the ladder's stages over the window, one scan each;
            if torch.is_grad_enabled():  # checkpointed, so its stages are not held through the block
                y, ends = torch.utils.checkpoint.checkpoint(self._ladder, r, reset, fifo, use_reentrant=False)
            else:
                y, ends = self._ladder(r, reset, fifo)
        else:
            ext = torch.cat([fifo.flip(1), r], 1)                          # [B, n + T]: oldest first
            doc = torch.cat([reset.new_zeros(B, n, dtype=torch.long), torch.cumsum(reset.long(), 1)], 1)
            y = 0
            for j in range(self.taps):                                     # lag j
                src = ext[:, n - j:n - j + T]
                ok = (doc[:, n - j:n - j + T] == doc[:, n:]).to(x.dtype)
                y = y + src * (self.tconv[j][None, None, :, None, None] * ok[:, :, None, None, None])
        if self.recur:               # the convs tick by tick, each on the last tick's u
            base, up, us = x + y, st[:, nm + n * C:nm + n * C + C], []
            for t in range(T):
                up = up.masked_fill(reset[:, t, None, None, None], 0.0)
                if torch.is_grad_enabled():
                    m = torch.utils.checkpoint.checkpoint(self._branch, up, use_reentrant=False,
                                                          context_fn=lambda: (contextlib.nullcontext(), self._bn_hold()))
                else:
                    m = self._branch(up)
                up = base[:, t] + m
                us.append(up)
            u = torch.stack(us, 1).flatten(0, 1)
        else:
            u = (x + y).flatten(0, 1)
        if not self.delta_first and not self.recur:
            u = self._mixed(u)
        if self.acc:                 # --cd_mem acc
            return self._acc_seq(u, st, reset, B, T)
        if self.tern:                # --cd_mem tern
            return self._tern_seq(u, st, reset, B, T)
        x, ST, SfT = self._memory(u, st, reset, B, T, chunk)
        if self.delta_first:
            x = self._mixed(x)
        x = x.view(B, T, C, self.S, self.S)
        ST = ST.view(B, P, H, d, d).permute(0, 2, 3, 4, 1).reshape(B, nm, self.S, self.S)
        if not self.taps:
            parts = [ST]
        elif self.gz is not None:    # the ladder after the last tick
            parts = [ST, ends.reshape(B, n * C, self.S, self.S)]
        else:                        # the FIFO after the last tick: the last n RMS(x), zero where a reset came after them
            last = ext[:, T:].flip(1)                                      # newest first
            okl = (doc[:, T:].flip(1) == doc[:, -1:]).to(x.dtype)
            parts = [ST, (last * okl[:, :, None, None, None]).reshape(B, n * C, self.S, self.S)]
        if self.recur:
            parts.append(up)
        if self.fw:
            parts.append(self._fw_put(SfT, B))
        if self.qc_ch:
            parts.append(self.qc_end.reshape(B, self.qc_ch, self.S, self.S).to(st.dtype))
        return x, torch.cat(parts, 1)


def _linear_init(conv):
    """Variance-preserving init for a conv with nothing after it to rescale."""
    nn.init.kaiming_normal_(conv.weight, mode='fan_in', nonlinearity='linear')
    nn.init.zeros_(conv.bias)
    return conv


class TextDecoder(nn.Module):
    """Layer output [B, C, S, S] -> logits [B, vocab]. A linear tree of unpadded convs
    shrinks the grid, the last conv maps to the embedding width, whatever grid remains is
    average-pooled, and the borrowed (frozen) lm_head produces the logits. --dec_relu: a ReLU
    after each tree conv (not after the projection), --dec_bn: a BatchNorm before each ReLU."""

    def __init__(self, c_in, S, kernels, width, lmhead, nul_id=None, relu=False, bn=False, bn_momentum=0.1,
                 pool=False):
        super().__init__()
        if pool:                         # --dec_pool: grid average -> lm_head, nothing trained but the <NUL> logit
            if c_in != lmhead.in_features:
                raise SystemExit(f'--dec_pool: the layer width {c_in} must equal the embedding width '
                                 f'{lmhead.in_features}')
            kernels, relu, bn = [1], False, False
        red = sum(k - 1 for k in kernels)
        if not kernels or min(kernels) < 1 or red > S - 1:
            raise SystemExit(f'--dec_tree_kernels {kernels}: need sum(k-1) <= S-1 = {S - 1}')
        c_out = lmhead.in_features
        self.proj = None if pool else _linear_init(nn.Conv2d(width if len(kernels) > 1 else c_in, c_out,
                                                             kernels[-1]))
        self.tree = nn.ModuleList(_linear_init(nn.Conv2d(c_in if i == 0 else width, width, k))
                                  for i, k in enumerate(kernels[:-1]))
        self.pool = nn.AvgPool2d(S - red) if S - red > 1 else nn.Identity()
        self.S, self.kernels = S, list(kernels)
        self.acts = nn.ModuleList(nn.ReLU() for _ in self.tree) if relu else None   # --dec_relu
        self.norms = nn.ModuleList(nn.BatchNorm2d(width, affine=False, momentum=bn_momentum or None)
                                   for _ in self.tree) if relu and bn else None   # --dec_bn
        if relu:     # the convs reading a ReLU: He init (the linear one would halve the variance each layer)
            for c in list(self.tree)[1:] + [self.proj]:
                nn.init.kaiming_normal_(c.weight, mode='fan_in', nonlinearity='relu')
        self.lmhead = lmhead
        # --clock_hz: <NUL> is the first embedding row the tokenizer never uses. Those rows of
        # the frozen lm_head were never trained, so its logit gets its own trainable head and
        # the other unused rows are masked off.
        # --dec_pool: no <NUL> head either; <NUL> is masked off with the other unused rows (never predicted)
        self.nul_id = nul_id
        self.nul = None
        if nul_id is not None and not pool:
            self.nul = nn.Linear(lmhead.in_features, 1)
            nn.init.zeros_(self.nul.weight)
            nn.init.zeros_(self.nul.bias)

    def forward(self, x):
        for i, conv in enumerate(self.tree):
            x = conv(x)
            if self.acts is not None:
                if self.norms is not None:
                    x = self.norms[i](x)
                x = self.acts[i](x)
        h = (x.mean((2, 3)) if self.proj is None else self.pool(self.proj(x)).squeeze(-1).squeeze(-1))
        logits = self.lmhead(h)
        if self.nul_id is not None and self.nul is None:          # --dec_pool
            k = self.nul_id
            logits = torch.cat([logits[:, :k], logits.new_full((logits.shape[0], logits.shape[1] - k), -1e4)], dim=1)
        elif self.nul_id is not None:
            k = self.nul_id
            logits = torch.cat([logits[:, :k], self.nul(h).to(logits.dtype),
                                logits.new_full((logits.shape[0], logits.shape[1] - k - 1), -1e4)],
                               dim=1)
        return logits


class ImageEncoder(nn.Module):
    """Frozen pretrained ResNet-50 trunk (timm weights, torchvision layout): normalized
    [N, 3, 224, 224] -> [N, 2048, 7, 7], run in bf16, always in eval mode."""

    def __init__(self, name):
        super().__init__()
        import torchvision
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file
        net = torchvision.models.resnet50()
        net.load_state_dict(load_file(hf_hub_download(_IMAGE_ENCODERS[name], 'model.safetensors')))
        self.net = nn.Sequential(*list(net.children())[:-2]).to(memory_format=torch.channels_last)
        self.width = 2048
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        return super().train(False)

    @torch.no_grad()
    def forward(self, x):
        if x.is_cuda and '_fast' not in self.__dict__:
            # ~1.6x on the ResNet. Kept out of the module registry, so it adds no state_dict keys
            self.__dict__['_fast'] = torch.compile(self.net)
        net = self.__dict__['_fast'] if x.is_cuda else self.net
        with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=x.is_cuda):
            return net(x.contiguous(memory_format=torch.channels_last)).float()


class AudioEncoder(nn.Module):
    """Frozen Kyutai Mimi (transformers MimiModel) kept out of the module registry, so it adds
    no state_dict keys: codes [32, T] (12.5 Hz) -> dequantized latents [512, T], and, for the
    viewers only, codes -> 24 kHz audio."""

    def __init__(self, name):
        super().__init__()
        from transformers import MimiModel
        m = MimiModel.from_pretrained(_AUDIO_ENCODERS[name], dtype=torch.float32).eval()
        for p in m.parameters():
            p.requires_grad_(False)
        self.__dict__['_mimi'] = m
        self.width = _AUD_DIM

    def _on(self, dev):
        m = self.__dict__['_mimi']
        if next(m.parameters()).device != dev:
            m.to(dev)
        return m

    @torch.no_grad()
    def latents(self, codes, dev):
        """int16/long codes [32, T] -> float latents [512, T] on dev ([512, 0] if T == 0)."""
        codes = torch.as_tensor(codes)
        if codes.shape[-1] == 0:
            return torch.zeros(_AUD_DIM, 0, device=dev)
        m = self._on(dev)
        return m.quantizer.decode(codes.to(dev).long()[None])[0].float()

    @torch.no_grad()
    def codes(self, wav, dev):
        """float mono 24 kHz waveform (numpy) -> int16 codes [32, T] at 12.5 Hz, encoded in 30 s
        pieces (as tools/video_prep.py does)."""
        hop = int(24000 / _AUD_RATE)
        wav = wav[:len(wav) // hop * hop]
        m, out = self._on(dev), []
        for s in range(0, len(wav), 375 * hop):
            x = torch.from_numpy(np.ascontiguousarray(wav[s:s + 375 * hop])).to(dev)[None, None]
            out.append(m.encode(x, num_quantizers=32).audio_codes[0].short().cpu())
        return torch.cat(out, 1) if out else torch.zeros(32, 0, dtype=torch.short)

    @torch.no_grad()
    def audio(self, codes, dev):
        """codes [32, T] -> float numpy waveform at 24 kHz (viewers)."""
        codes = torch.as_tensor(codes)
        if codes.shape[-1] == 0:
            return np.zeros(0, np.float32)
        m, out = self._on(dev), []
        for s in range(0, codes.shape[-1], 375):            # 30 s pieces: a whole video fits
            c = codes[:, s:s + 375].to(dev).long()[None]
            out.append(m.decode(c).audio_values[0, 0].float().cpu().numpy())
        return np.concatenate(out)


class QuartzNetEncoder(nn.Module):
    """Frozen QuartzNet 15x5 (pure PyTorch, weights from the .nemo file, BatchNorm folded into
    the pointwise convs), kept out of the module registry like Mimi: 16 kHz sound -> NeMo's
    log-mel front end (pre-emphasis, 20/10 ms STFT, 64 mels, per-mel normalization) -> C1 +
    15 residual blocks of 5 separable conv sub-blocks + C2 + C3 -> [1024, T] at 50 Hz."""
    BLOCKS = ([(256, 33, 1, 2, 1)] + [(256, 33, 5, 1, 1)] * 3 + [(256, 39, 5, 1, 1)] * 3 +
              [(512, 51, 5, 1, 1)] * 3 + [(512, 63, 5, 1, 1)] * 3 + [(512, 75, 5, 1, 1)] * 3 +
              [(512, 87, 1, 1, 2)])          # (filters, kernel, sub-blocks, stride, dilation)

    def __init__(self):
        super().__init__()
        ck = os.path.join(_QN_DIR, 'model_weights.ckpt')
        if not os.path.exists(ck):
            import tarfile, urllib.request
            os.makedirs(_QN_DIR, exist_ok=True)
            nemo = os.path.join(_QN_DIR, 'stt_en_quartznet15x5.nemo')
            print(f'downloading {_QN_URL}', flush=True)
            urllib.request.urlretrieve(_QN_URL, nemo)
            with tarfile.open(nemo) as tf:
                tf.extract(tf.getmember(next(n for n in tf.getnames()
                                             if n.endswith('model_weights.ckpt'))), _QN_DIR,
                           filter='data')
            ck = next(os.path.join(r, f) for r, _, fs in os.walk(_QN_DIR) for f in fs
                      if f == 'model_weights.ckpt')
        sd = torch.load(ck, map_location='cpu', weights_only=True)

        def fold(pw, p):                     # pointwise conv + BatchNorm (eps 1e-3) -> (w, b)
            s = sd[p + '.weight'] / torch.sqrt(sd[p + '.running_var'] + 1e-3)
            return pw * s[:, None, None], sd[p + '.bias'] - sd[p + '.running_mean'] * s

        t = {'win': sd['preprocessor.featurizer.window'], 'fb': sd['preprocessor.featurizer.fb'][0]}
        blocks = []
        for b, (c, k, rep, st, dil) in enumerate(self.BLOCKS):
            p = f'encoder.encoder.{b}.'
            subs = [(sd[p + f'mconv.{5 * r}.conv.weight'],) +
                    fold(sd[p + f'mconv.{5 * r + 1}.conv.weight'], p + f'mconv.{5 * r + 2}')
                    for r in range(rep)]
            res = fold(sd[p + 'res.0.0.conv.weight'], p + 'res.0.1') if rep > 1 else None
            blocks.append((subs, res, k, st, dil))
        t['c3'] = fold(sd['encoder.encoder.17.mconv.0.conv.weight'], 'encoder.encoder.17.mconv.1')
        t['ctc'] = (sd['decoder.decoder_layers.0.weight'], sd['decoder.decoder_layers.0.bias'])
        self.__dict__['_t'], self.__dict__['_blocks'] = t, blocks
        self.__dict__['_dev'] = torch.device('cpu')
        self.width = _AUD_DIMS['quartznet']
        self.n_params = sum(v.numel() for k, v in sd.items() if k.startswith(('encoder.', 'decoder.')))

    def _on(self, dev):
        dev = torch.device(dev)
        if self._dev != dev:
            mv = lambda x: x.to(dev) if torch.is_tensor(x) else x
            self.__dict__['_t'] = {k: tuple(map(mv, v)) if isinstance(v, tuple) else mv(v)
                                   for k, v in self._t.items()}
            self.__dict__['_blocks'] = [([tuple(map(mv, sb)) for sb in subs],
                                         tuple(map(mv, res)) if res else None, k, st, dil)
                                        for subs, res, k, st, dil in self._blocks]
            self.__dict__['_dev'] = dev

    @torch.no_grad()
    def features(self, wav):
        """float sound [N, L] at 16 kHz -> (C3 features [N, 1024, T], valid [N, T]) at 50 Hz;
        a frame of digital silence (before the sound starts) is left out of the normalization
        and marked invalid."""
        self._on(wav.device)
        t = self._t
        x = torch.cat([wav[:, :1], wav[:, 1:] - 0.97 * wav[:, :-1]], 1)
        s = torch.stft(x, 512, 160, 320, t['win'], center=True, pad_mode='constant',
                       return_complex=True)
        p = t['fb'] @ s.abs().pow(2)                                        # [N, 64, T]
        ok = (p.sum(1, keepdim=True) > 1e-10).float()
        x = torch.log(p + 2 ** -24)
        n = ok.sum(2, keepdim=True).clamp(min=2)
        mu = (x * ok).sum(2, keepdim=True) / n
        sd = (((x - mu) * ok).pow(2).sum(2, keepdim=True) / (n - 1)).sqrt()
        x = (x - mu) / (sd + 1e-5) * ok
        with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=x.is_cuda):
            for subs, res, k, st, dil in self._blocks:
                y = x
                for j, (dw, pw, b) in enumerate(subs):
                    y = F.conv1d(y, dw.to(y.dtype), stride=st, padding=dil * (k // 2),
                                 dilation=dil, groups=y.shape[1])
                    y = F.conv1d(y, pw.to(y.dtype), b.to(y.dtype))
                    if j < len(subs) - 1:
                        y = F.relu(y)
                if res is not None:
                    y = y + F.conv1d(x, res[0].to(y.dtype), res[1].to(y.dtype))
                x = F.relu(y)
            w, b = t['c3']
            x = F.relu(F.conv1d(x, w.to(x.dtype), b.to(x.dtype)))
        return x.float(), ok[:, 0, ::2][:, :x.shape[2]] > 0

    @torch.no_grad()
    def grids(self, wav, ends, S):
        """int16 sound buffers [N, L] (sample 0 of a buffer = _QN_WIN samples before its grid
        cell 0) and cells heard [N] (in quarters: 20 ms frames) -> audio grids [N, 1024, S, S]:
        the C3 features of the _QN_WIN samples before each end, the last S*S cells of 4 frames
        (80 ms) each laid out row-major; a cell before the sound starts is zeros."""
        i0 = (ends.double() * _QN_HOP).round().long()[:, None] + \
            torch.arange(_QN_WIN, device=wav.device)[None]
        x = wav.gather(1, i0.clamp(max=wav.shape[1] - 1)).float() / 32768.0
        f, ok = self.features(x)
        W = S * S * 4
        f, ok = f[:, :, -W:], ok[:, -W:].float()
        f = (f * ok[:, None]).view(f.shape[0], f.shape[1], S * S, 4).sum(3)
        f = f / ok.view(ok.shape[0], 1, S * S, 4).sum(3).clamp(min=1)
        return f.view(f.shape[0], f.shape[1], S, S)

    @torch.no_grad()
    def transcribe(self, wav):
        """float sound [L] at 16 kHz -> greedy CTC text (a check that the weights loaded)."""
        f, _ = self.features(wav[None])
        lg = F.conv1d(f, *self._t['ctc'])[0].argmax(0).tolist()
        labels = " abcdefghijklmnopqrstuvwxyz'"
        return ''.join(labels[c] for c, p in zip(lg, [-1] + lg[:-1]) if c != p and c < len(labels))


class LogMelEncoder(nn.Module):
    """--audio_encoder logmel: a fixed log-mel front end, no weights (an FFT and a filter
    bank): 16 kHz sound -> 64 slaney mels of 25 ms frames every 10 ms (power, log), each mel
    standardized by fixed corpus constants (_LM_MU/_LM_SD). The grid is the spectrogram of the
    last S*S*4 frames heard, 4 frames (40 ms) per cell laid out row-major, channel = frame x 64
    + mel -- causal, so each 25 Hz tick only adds a cell (a shift register in hardware)."""

    def __init__(self):
        super().__init__()
        import torchaudio
        fb = torchaudio.functional.melscale_fbanks(_LM_NFFT // 2 + 1, 0.0, _QN_SR / 2, _LM_MELS,
                                                   _QN_SR, norm='slaney', mel_scale='slaney')
        self.__dict__['_t'] = {'fb': fb.T.contiguous(), 'win': torch.hann_window(_LM_WIN),
                               'mu': torch.tensor(_LM_MU)[:, None], 'sd': torch.tensor(_LM_SD)[:, None]}
        self.width = _AUD_DIMS['logmel']
        self.n_params = 0

    def _on(self, dev):
        if self._t['fb'].device != torch.device(dev):
            self.__dict__['_t'] = {k: v.to(dev) for k, v in self._t.items()}

    @torch.no_grad()
    def features(self, x, norm=True):
        """float sound [N, L] at 16 kHz -> (log-mel [N, 64, T], valid [N, T]), frame j over
        samples j*160 .. j*160+512 (no padding); a frame of digital silence (before the sound
        starts) is 0 and invalid."""
        self._on(x.device)
        t = self._t
        sp = torch.stft(x.float(), _LM_NFFT, _LM_HOP, _LM_WIN, t['win'], center=False,
                        return_complex=True)
        p = t['fb'] @ sp.abs().pow(2)
        ok = p.sum(1) > 1e-10
        f = torch.log(p + 1e-10)
        if norm:
            f = (f - t['mu']) / t['sd']
        return f * ok[:, None], ok

    def grids(self, wav, ends, S):
        """int16 sound buffers [N, L] (as QuartzNetEncoder.grids: sample 0 = _QN_WIN samples
        before grid cell 0 of 80 ms) and 80 ms cells heard [N] (in 20 ms quarters) -> grids
        [N, 256, S, S] of the S*S*4 frames ending at the sound heard."""
        nf = S * S * _LM_FR
        L = (nf - 1) * _LM_HOP + _LM_NFFT
        e = (ends.double() * _QN_HOP).round().long()[:, None] + _QN_WIN
        i0 = e - L + torch.arange(L, device=wav.device)[None]
        x = wav.gather(1, i0.clamp(0, wav.shape[1] - 1)).float() / 32768.0
        f, _ = self.features(x)
        N = f.shape[0]
        return f.view(N, _LM_MELS, S * S, _LM_FR).permute(0, 3, 1, 2).reshape(
            N, _LM_FR * _LM_MELS, S, S)


def _cells_heard(t):
    """Grid cells of sound heard by media time t (s): whole 80 ms cells for Mimi; for quartznet
    in quarter cells (one 20 ms QuartzNet frame each), so an --audio_hz above 12.5 still moves
    the grid every refresh."""
    if args.audio_encoder in _WAV_ENCODERS:
        return math.floor(t * _AUD_RATE * _QN_FRAMES + 1e-9) / _QN_FRAMES
    return int(t * _AUD_RATE)


def _qn_buffer(wav, a0, a1):
    """A row's whole-video int16 sound at 16 kHz -> the buffer QuartzNetEncoder.grids reads for
    an example whose grid cells a0..a1 (12.5 Hz) are heard: samples from _QN_WIN before cell
    a0 to cell a1, zeros before the start of the sound."""
    s0, s1 = a0 * _QN_HOP - _QN_WIN, round(max(a1, a0) * _QN_HOP)
    out = np.zeros(s1 - s0, np.int16)
    a, b = max(s0, 0), min(s1, len(wav))
    if b > a:
        out[a - s0:b - s0] = wav[a:b]
    return out


def _aud_windows(lat, ends, S):
    """lat [N, 512, T] latents, ends [N] long = Mimi frames heard so far per row -> the last
    S*S frames before each end laid out row-major over an SxS grid, [N, 512, S, S]; frames
    before the start of the sound are zeros."""
    N, C, T = lat.shape
    W = S * S
    idx = ends[:, None] - W + torch.arange(W, device=lat.device)[None]          # [N, W]
    ok = (idx >= 0) & (idx < T)
    g = lat.gather(2, idx.clamp(0, max(T - 1, 0))[:, None, :].expand(N, C, W))
    return (g * ok[:, None, :]).view(N, C, S, S)


def _prep_image(img):
    """PIL image -> uint8 [3, h, w] at native resolution, except that an image with a side
    under _IMG_IN is scaled up uniformly (pixel aspect 1:1) until its shorter side is _IMG_IN,
    so every crop is filled. A side longer than _IMG_BANK keeps its central _IMG_BANK pixels."""
    img = img.convert('RGB')
    w, h = img.size
    if min(w, h) < _IMG_IN:
        s = _IMG_IN / min(w, h)
        w, h = max(_IMG_IN, round(w * s)), max(_IMG_IN, round(h * s))
        img = img.resize((w, h), 3)                     # 3 = BICUBIC
    x0, y0 = max(0, (w - _IMG_BANK) // 2), max(0, (h - _IMG_BANK) // 2)
    img = img.crop((x0, y0, x0 + min(w, _IMG_BANK), y0 + min(h, _IMG_BANK)))
    return torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1)


def _norm_u8(x):
    """uint8 [N, 3, 224, 224] -> the encoder's normalized float input."""
    mean = torch.tensor(_IMG_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(_IMG_STD, device=x.device).view(1, 3, 1, 1)
    return (x.float() / 255.0 - mean) / std


def _crop224(im, off=0.5):
    """A video frame uint8 [3, h, w] -> [3, 224, 224]: scaled (if needed) so its shorter side
    is 224, then cropped along the longer side at fraction `off` (0 = left/top, 0.5 = centre)."""
    h, w = im.shape[1:]
    if min(h, w) != _IMG_IN:
        s = _IMG_IN / min(h, w)
        im = F.interpolate(im[None].float(), size=(max(_IMG_IN, round(h * s)), max(_IMG_IN, round(w * s))),
                           mode='bilinear', antialias=True, align_corners=False)[0].round().clamp(0, 255).byte()
        h, w = im.shape[1:]
    y, x = round(off * (h - _IMG_IN)), round(off * (w - _IMG_IN))
    return im[:, y:y + _IMG_IN, x:x + _IMG_IN]


def _decode_jpegs(jpegs, device='cpu'):
    """JPEG bytes -> list of uint8 RGB [3, h, w] (CPU: ~0.2 ms per 224p frame)."""
    from torchvision.io import decode_jpeg, ImageReadMode
    return [decode_jpeg(torch.frombuffer(bytearray(b), dtype=torch.uint8), mode=ImageReadMode.RGB)
            for b in jpegs]


class _VideoClip:
    """A held-out video example for EVAL and GEN: frames uint8 [F, 3, 224, 224] (centre crops,
    CPU), Mimi latents [512, T] (device), the codes (for the viewer's spectrogram), and per
    scored step (fi, ai); GEN plays it at `rate` tokens per second of media from t0. see /
    hear False blank the picture / the sound (blind / deaf)."""

    def __init__(self, frames, lat, codes, fi, ai, fps, t0, rate, meta, see=True, hear=True):
        self.frames, self.lat, self.codes, self.fi, self.ai = frames, lat, codes, fi, ai
        # grid cells of sound: a 1-D lat is a quartznet sound buffer (see _qn_buffer)
        self.n_aud = lat.shape[-1] if lat.dim() == 2 else max(0, lat.shape[0] - _QN_WIN) // _QN_HOP
        self._ag = (None, None)          # quartznet: (cells heard, audio grid) of the last step
        self._agrid, self._aidx = None, {}   # quartznet: grids precomputed per cells heard
        self.fps, self.t0, self.rate, self.meta = fps, t0, rate, meta
        self.see, self.hear = see, hear
        self.phase = 0.0 if args.clock_hz else 0.5     # tick k at t0 + k/R; token k mid-slot

    def precompute_audio(self, model, dev, chunk=64):
        """quartznet: the audio grid of every distinct cells-heard value of the clip's ticks,
        computed once (the encoder is frozen) and kept fp16 on dev -- only when the sound is
        held over several ticks (a grid per tick would not fit: _score computes them then)."""
        u = sorted(set(self.ai))
        if len(u) * 4 > len(self.ai):
            return
        lat = self.lat[None].to(dev)
        self._agrid = torch.cat([model.audio_grid(lat.expand(len(u[i:i + chunk]), -1),
                                                  torch.tensor(u[i:i + chunk], device=dev)).half()
                                 for i in range(0, len(u), chunk)])
        self._aidx = {a: k for k, a in enumerate(u)}

    def aud_at(self, model, ai, dev):
        """quartznet: the audio grid [1, 1024, S, S] after ai cells heard."""
        k = self._aidx.get(ai)
        if k is not None:
            return self._agrid[k:k + 1].float()
        return model.audio_grid(self.lat[None].to(dev), torch.tensor([ai], device=dev))

    def variant(self, see, hear):
        v = copy.copy(self)
        v.see, v.hear = see, hear
        return v

    def at(self, k):
        """(fi, ai) for generation step k: the media time of the k-th token at self.rate. A
        clocked eval clip has them per tick already (exactly as training builds them)."""
        if args.clock_hz and len(self.ai) > 1 and k < len(self.ai):
            return self.fi[k], self.ai[k]
        t = self.t0 + (k + self.phase) / max(self.rate, 1e-6)
        fi = min(self.frames.shape[0] - 1, max(0, int((t - self.t0) * self.fps)))
        if args.audio_hz:          # --audio_hz: the sound refreshes at multiples of 1/A s
            t = max(self.t0, math.floor(t * args.audio_hz + 1e-9) / args.audio_hz)
        return fi, min(self.n_aud, _cells_heard(t - self.t0) + self.ai[0])

    def grids(self, model, sels, dev):
        """(img, aud) grids [1, ...] for one step of this clip."""
        (fi, ai), = sels
        img = aud = None
        if model.img_width and self.see:
            img = model.image_grid(_norm_u8(self.frames[fi][None].to(dev)))
        if model.aud_width and self.hear:
            if self.lat.dim() == 2:
                aud = model.audio_grid(self.lat[None].to(dev), torch.tensor([ai], device=dev))
            else:                        # quartznet runs only when the sound refreshes
                if self._ag[0] != ai:
                    self._ag = (ai, self.aud_at(model, ai, dev))
                aud = self._ag[1]
        return img, aud


def _fit(im):
    """uint8 [3, h, w] -> uint8 [3, _IMG_IN, L]: the whole image scaled (antialiased, aspect
    kept) so its shorter side is _IMG_IN, stored with the long side across -- a tall image is
    transposed -- and L capped at _IMG_BANK by keeping the centre."""
    if im.shape[1] > im.shape[2]:
        im = im.transpose(1, 2)
    h, w = im.shape[1:]
    L = max(_IMG_IN, round(w * _IMG_IN / h))
    x = F.interpolate(im[None].float(), size=(_IMG_IN, L), mode='bilinear', antialias=True,
                      align_corners=False)[0].round().clamp(0, 255).to(torch.uint8)
    c = max(0, (L - _IMG_BANK) // 2)
    return x[:, :, c:c + _IMG_BANK]


def _bank_put(bank, hw, fit, j, im):
    """Load image im (uint8 [3, h, w], on the bank's device) into slot j: native pixels in the
    top-left of bank[j], its full view (see _fit) in fit[j], and hw[j] = (h, w, full-view L)."""
    h, w = im.shape[1:]
    bank[j, :, :h, :w] = im
    f = _fit(im)
    fit[j, :, :, :f.shape[2]] = f
    hw[j, 0], hw[j, 1], hw[j, 2] = h, w, f.shape[2]


def _bank(imgs, device):
    """uint8 [3, h, w] images -> (bank [N, 3, _IMG_BANK, _IMG_BANK] uint8, sizes [N, 3]
    (h, w, L), full views [N, 3, _IMG_IN, _IMG_BANK] uint8), the arguments of _views."""
    bank = torch.zeros(len(imgs), 3, _IMG_BANK, _IMG_BANK, dtype=torch.uint8, device=device)
    fit = torch.zeros(len(imgs), 3, _IMG_IN, _IMG_BANK, dtype=torch.uint8, device=device)
    hw = torch.zeros(len(imgs), 3, device=device)
    for j, im in enumerate(imgs):
        _bank_put(bank, hw, fit, j, im.to(device))
    return bank, hw, fit


def _views(bank, hw, fit, gen=None):
    """One random 224x224 crop per image, normalized for the encoder: a native-resolution
    close-up copied pixel for pixel (images are at least 224 on each side, see _prep_image)
    or, with probability --full_crops, a full view -- the whole image scaled so its shorter
    side is 224, at a random offset along the longer side (see _fit). gen: a torch.Generator
    on the bank's device, for reproducible crops (eval)."""
    N, dev = bank.shape[0], bank.device
    ar = torch.arange(_IMG_IN, device=dev)
    rows = torch.arange(N, device=dev)[:, None, None]
    H, W = hw[:, 0].long(), hw[:, 1].long()
    oy = (torch.rand(N, device=dev, generator=gen) * (H - _IMG_IN + 1)).long()
    ox = (torch.rand(N, device=dev, generator=gen) * (W - _IMG_IN + 1)).long()
    x = bank[rows, :, (oy[:, None] + ar)[:, :, None], (ox[:, None] + ar)[:, None, :]]
    if args.full_crops > 0:                       # skipped at 0, keeping the old random stream
        L = hw[:, 2].long()
        of = (torch.rand(N, device=dev, generator=gen) * (L - _IMG_IN + 1)).long()
        full = fit[rows, :, ar[None, :, None], (of[:, None] + ar)[:, None, :]]
        full = torch.where((H > W)[:, None, None, None], full.transpose(1, 2), full)
        pick = torch.rand(N, device=dev, generator=gen) < args.full_crops
        x = torch.where(pick[:, None, None, None], full, x)
    x = x.permute(0, 3, 1, 2).float() / 255.0                           # [N, 3, 224, 224]
    mean = torch.tensor(_IMG_MEAN, device=dev).view(1, 3, 1, 1)
    std = torch.tensor(_IMG_STD, device=dev).view(1, 3, 1, 1)
    return (x - mean) / std


# PyTorchModelHubMixin adds save_pretrained/push_to_hub/from_pretrained (--push,
# --pretrained) and records the __init__ kwargs as the hub config.
try:
    from huggingface_hub import PyTorchModelHubMixin as _HubMixin
except ImportError:                                  # pragma: no cover
    class _HubMixin:
        pass


def _lmu_matrices(d, theta):
    """--lmu: (A [d, d], B [d]) float32, one token's zero-order-hold step of the Legendre Memory
    Unit theta dm/dt = A m + B u: A_ij = (2i+1) (-1 if i < j else (-1)^(i-j+1)), B_i = (2i+1) (-1)^i.
    m then approximates the input's last theta tokens as u(t - s) ~ sum_i m_i P_i(2 s/theta - 1),
    P_i the Legendre polynomials."""
    i = torch.arange(d, dtype=torch.float64)
    r = (2 * i + 1).view(-1, 1)
    sgn = (-1.0) ** (i.view(-1, 1) - i.view(1, -1) + 1)
    Ac = r * torch.where(i.view(-1, 1) < i.view(1, -1), -torch.ones(d, d, dtype=torch.float64), sgn)
    Bc = (2 * i + 1) * (-1.0) ** i
    Ac, Bc = Ac / theta, Bc / theta
    A = torch.linalg.matrix_exp(Ac)
    B = torch.linalg.solve(Ac, (A - torch.eye(d, dtype=torch.float64)) @ Bc)
    return A.float(), B.float()


class RecallAttention(nn.Module):
    """--attn W: exact recall over the last W ticks. Its memory is a fixed-size shift register of W
    entries [B, W*R, S, S], part of the recurrent state (oldest first): every tick drops the oldest
    entry and appends one, so the state never grows, in training or inference (on chip: a ring
    buffer with a write pointer, the slot's age fixed by the pointer). An entry (R x S x S) is a
    1x1 conv of the token grid and the layer output. A read: one query per head from the current
    token and the newest entry, keys k_j = K e_j + age_j (--no-attn_age: K e_j) and values
    v_j = V e_j + V' e_{j+1} (what followed entry j: one layer can complete a repeat) shared by all
    heads (MQA); slots not written since the reset are masked, and a sink (score 0, value 0) lets a
    head read nothing. The result is RMS-normalized, as the token grid is."""

    def __init__(self, W, R, S, c_tok, n_hidden, H, dk, c_out, age=True):
        super().__init__()
        self.W, self.R, self.E, self.H, self.dk = W, R, R * S * S, H, dk
        self.entry = nn.Conv2d(c_tok + n_hidden, R, 1)
        self.q = nn.Linear(c_tok + self.E, H * dk)
        self.k = nn.Linear(self.E, dk)
        self.v = nn.Linear(self.E, dk)
        self.v_next = nn.Linear(self.E, dk, bias=False)
        self.age = nn.Parameter(torch.randn(W, dk) * 0.02) if age else None
        self.out = nn.Linear(H * dk, c_out)
        self.probe = None             # --attn_probe: an accumulator dict and the probe switches
        self.keep = False             # --vis: keep the last read's weights in last_p [B, H, W+1]
        self.last_p = None

    def read(self, tok, ring):
        """tok [B, c_tok] the current token (RMS-normalized), ring [B, W*R, S, S] -> [B, c_out].
        Training: recomputed in the backward pass (the W keys, values and scores of every BPTT tick
        are not kept)."""
        if torch.is_grad_enabled():
            return torch.utils.checkpoint.checkpoint(self._read, tok, ring, use_reentrant=False)
        return self._read(tok, ring)

    def _read(self, tok, ring):
        B = ring.shape[0]
        e = ring.reshape(B, self.W, self.E)
        valid = e.abs().amax(-1) > 0
        pr = self.probe
        newest = e[:, -1]
        if pr is not None and pr.get('rand_newest') and bool(valid.any()):
            j = torch.multinomial(valid.float() + 1e-9, 1)[:, 0]        # a random written slot
            newest = e[torch.arange(B, device=e.device), j]
        q = self.q(torch.cat([tok, newest], 1)).view(B, self.H, self.dk)
        k = self.k(e) if self.age is None else self.k(e) + self.age
        vn = self.v_next(e)
        if pr is not None and pr.get('break_next'):
            vn = vn[:, torch.randperm(self.W, device=e.device)]
        v = self.v(e) + torch.cat([vn[:, 1:], vn.new_zeros(B, 1, self.dk)], 1)
        sc = torch.einsum('bhd,bwd->bhw', q, k) / math.sqrt(self.dk)
        sc = torch.cat([sc.masked_fill(~valid[:, None], float('-inf')), sc.new_zeros(B, self.H, 1)], -1)
        if pr is not None and 'mass' in pr:            # by slot (slot j has age W - j), + the sink
            ps = sc.softmax(-1).float()
            pr['mass'] += ps.sum(0)                                    # [H, W+1]
            vf = valid.float()
            pr['unif'] += torch.cat([vf, torch.ones_like(vf[:, :1])], 1).div(vf.sum(1, keepdim=True) + 1).sum(0)
            pr['eff'] += (-(ps * ps.clamp(min=1e-30).log()).sum(-1)).exp().sum(0)   # [H] e^entropy
            pr['nvalid'] += float((vf.sum(1) + 1).sum())
            pr['reads'] += B
        p = sc.softmax(-1)
        if self.keep:
            self.last_p = p
        p = p[..., :-1]
        a = self.out(torch.einsum('bhw,bwd->bhd', p, v).reshape(B, self.H * self.dk))
        return a * torch.rsqrt(a.pow(2).mean(dim=1, keepdim=True) + 1e-12)    # RMSnorm, as the token grid

    def write(self, ring, tok_grid, o):
        """Drop the oldest entry, append this tick's."""
        return torch.cat([ring[:, self.R:], self.entry(torch.cat([tok_grid, o], 1))], 1)


def _rms_pos(x, eps=1e-6):
    """x [B, C, S, S] scaled to unit RMS over its channels at every grid position."""
    return x * torch.rsqrt(x.pow(2).mean(dim=1, keepdim=True) + eps)


class UpperLayer(nn.Module):
    """--layers L: one of the layers above the first. Reads only the output of the layer below and
    its own registers (each RMS-normalized per position; the inputs, text or A/V alike, reach it
    only through the layers below), and returns its addend
    d = linout(context(ctx_cat(...))): the layer's output is the one below plus d, and its
    registers hold d (the first layer's cascade, at the --up_ema windows). ctx_cat starts as I from the
    layer below's output (the other blocks zero) and linout at zero, so a new layer starts as the
    identity and a trained model it is added to keeps its function."""

    def __init__(self, n_hidden, c_context, depth, kernel, bn_momentum, linout_kernel, K):
        super().__init__()
        self.K = K
        self.ctx_cat = nn.Conv2d(n_hidden + K * n_hidden, c_context, 1)
        with torch.no_grad():
            self.ctx_cat.weight.zero_()
            n = min(n_hidden, c_context)
            self.ctx_cat.weight[:n, :n, 0, 0] = torch.eye(n)
            self.ctx_cat.bias.zero_()
        self.context = ContextCNN(c_context, depth, kernel, bn_momentum)
        self.linout = nn.Conv2d(c_context, n_hidden, linout_kernel, padding=linout_kernel // 2)
        with torch.no_grad():
            self.linout.weight.zero_()
            self.linout.bias.zero_()

    def forward(self, below, regs):
        """below [B, N, S, S], regs [B, K*N, S, S] -> d [B, N, S, S]."""
        reads = [_rms_pos(r) for r in regs.chunk(self.K, dim=1)] if self.K else []
        return self.linout(self.context(self.ctx_cat(torch.cat([_rms_pos(below)] + reads, 1))))


class VLAModel(nn.Module, _HubMixin):
    """One recurrent layer with K DFF registers, held concatenated as one
    [B, K*n_hidden, S, S] tensor (self.dff, detached every step: gradient horizon 1 token).
    --layers L: L-1 UpperLayers in series above it, their registers after the first layer's.

    step:  inputs   token grid                                        [c_text, S, S]
                    image feature map (zeros for text-only rows)      [2048, S, S]
           read     K registers, each scaled to RMS --ctx_read_norm   K x [n_hidden, S, S]
           x      = ctx_cat(concat(inputs, reads))                    [c_context, S, S]
           o      = linout(ContextCNN(x))                             [n_hidden, S, S]
           write    r_k <- r_k + a_k * (o - sum_{j<k} r_j[t] - r_k),  a_k = 1/W_k
           logits = text_dec(o)
    streams 3: three token grids (text, voice, image; the voice and image grids after the audio
    grid) and three decoders, logits [B, 3, vocab]; a one-stream idx [B] is read as the text
    stream with voice and image silent (as on a text row) and gets the text logits [B, vocab].
    """

    def __init__(self, S=8, n_hidden=512, c_context=384, depth=8, kernel=3,
                 tokenizer='pythia31m', word_vocab=None, word_unk=False, word_lower=False, word_numbers=False, word_digits=False, byte_onehot=False, windows=(256, 64, 16, 4, 1), read_norm=1.0,
                 dec_kernels=(3, 3, 3), dec_width=256, dec_relu=False, dec_bn=False, dec_pool=False, bn_momentum=0.1, init='zero',
                 image_encoder='none', audio_encoder='none', nul_head=False, streams=1,
                 text_nul=False, surprise=None, linout_kernel=1, learn_win=False,
                 learn_regs=(), lmu=False, attn=0, attn_ch=2, attn_heads=8, attn_dim=64, attn_age=True,
                 read_rmsnorm=False, layers=1, up_windows=None, write_gate=False,
                 convdelta=0, cd_heads=6, cd_dim=32, cd_taps=4, cd_chunk=64, grid_hist=0, grid_spiral=False, grid_rings=False,
                 cd_convs=2, cd_fw=0, cd_fw_chunk=2, cd_fw_kernel=0, cd_fw_dk=64, cd_neg=False, cd_band=0.0, cd_gamma=False,
                 cd_stem=0, cd_delta_first=False, grid_conv1d=0,
                 cd_recur=False, cd_no_res=False, cd_no_cat=False, cd_no_gp=False, cd_mem_res=False, cd_mix_out=False, cd_mix_ch=0, cd_no_bn=False, cd_tau=None, cd_qkv_conv=None, cd_ceil=False, cd_act='relu', cd_vec=False,
                 cd_beta=None, cd_gate_z=False, cd_gate_sig=False, cd_mem='delta'):
        super().__init__()
        self.cd_vec = bool(cd_vec)   # --cd_vec: the blocks pass one token vector, not the feature map
        from transformers import AutoModelForCausalLM
        repo = _TOKENIZERS[tokenizer]
        self.byte = tokenizer == 'byte'
        self.own = self.byte or tokenizer == 'words'        # its own embedding and lm_head, trained
        self.onehot = self.byte and bool(byte_onehot)       # (--byte_onehot: fixed identities)
        lm = None if self.own else AutoModelForCausalLM.from_pretrained(repo, dtype=torch.float32)
        self.S, self.n_hidden, self.c_context = S, n_hidden, c_context
        self._windows = [float(w) for w in windows]
        self.learn = []              # --learn_win: indices of the learned windows
        if convdelta:                # --convdelta: the blocks' memories are the whole state
            self._windows = []
            if attn or lmu or learn_win or surprise or write_gate or int(layers or 1) > 1:
                raise SystemExit('--convdelta does not combine with --attn, --lmu, --learn_win, '
                                 '--write_surprise, --write_gate or --layers')
        if (not self._windows and not attn and not convdelta) or (self._windows and min(self._windows) < 1):
            raise SystemExit(f'--ctx_ema {windows}: windows must be >= 1 token (no registers: --attn only)')
        self.K = len(self.windows)
        self.read_norm = float(read_norm)
        self.read_rmsnorm = bool(read_rmsnorm)
        self.init_mode = init
        if self.byte:                # --tokenizer byte: its own embedding and lm_head, trained
            self.vocab, self.c_text = ByteTokenizer.vocab_size, _BYTE_WIDTH
            self.tok = ByteTokenizer()
            self.tok_embed = nn.Embedding(self.vocab, self.c_text)
            nn.init.normal_(self.tok_embed.weight, std=0.02)
            byte_head = nn.Linear(self.c_text, self.vocab, bias=False)
            nn.init.normal_(byte_head.weight, std=0.02)
            if byte_onehot:          # --byte_onehot: one-hot in, the 256 features are the logits: nothing trained
                with torch.no_grad():
                    self.tok_embed.weight.copy_(torch.eye(self.vocab))
                    byte_head.weight.copy_(torch.eye(self.vocab))
        elif self.own:               # --tokenizer words: words + bytes, one embedding tied to the lm_head
            if not word_vocab:
                raise SystemExit('--tokenizer words needs --word_vocab FILE (tools/word_vocab.py)')
            self.tok = WordTokenizer(word_vocab, unk=word_unk, lower=word_lower, numbers=word_numbers, digits=word_digits)
            self.vocab, self.c_text = self.tok.vocab_size, _BYTE_WIDTH
            self.tok_embed = nn.Embedding(self.vocab, self.c_text)
            nn.init.normal_(self.tok_embed.weight, std=0.02)
            byte_head = nn.Linear(self.c_text, self.vocab, bias=False)
            byte_head.weight = self.tok_embed.weight                    # tied: logits = h . E
        else:
            self.vocab, self.c_text = lm.config.vocab_size, lm.config.hidden_size
            self.tok = HFTokenizer(repo, self.vocab)
            self.tok_embed = lm.get_input_embeddings()                  # frozen
        self.context = None if convdelta else ContextCNN(c_context, depth, kernel, bn_momentum)
        self.streams = int(streams)
        self.nul_id = len(self.tok.tok) if (nul_head or self.streams == 3) and \
            len(self.tok.tok) < self.vocab else None
        lmhead = byte_head if self.own else lm.get_output_embeddings()   # frozen (byte, words: trained), shared
        # streams 3: the text stream never says <NUL> (but --fifo3: text_nul); voice and image do
        self.text_dec = TextDecoder(n_hidden, S, list(dec_kernels), dec_width, lmhead,
                                    nul_id=None if self.streams == 3 and not text_nul
                                    else self.nul_id, relu=dec_relu, bn=dec_bn, bn_momentum=bn_momentum,
                                    pool=dec_pool)
        if self.streams == 3:
            self.voc_dec = TextDecoder(n_hidden, S, list(dec_kernels), dec_width, lmhead,
                                       nul_id=self.nul_id)
            self.img_dec = TextDecoder(n_hidden, S, list(dec_kernels), dec_width, lmhead,
                                       nul_id=self.nul_id)
        for p in self.pretrained_params():
            p.requires_grad_(False)

        # ctx_cat reads [input grids..., registers...]. It starts as I onto the first outputs
        # each token grid fits, i.e. the plain sum of the token grids; the image and audio
        # blocks start at zero, so a media model starts out as the text-only function and
        # learns to read its senses, and so do the registers: read back at full strength from
        # the start, the loop's gain per tick is over 1 and a --bptt 16 gradient explodes.
        self.image_encoder = image_encoder or 'none'
        self.audio_encoder = audio_encoder or 'none'
        self.img_width = 2048 if self.image_encoder != 'none' else 0
        self.aud_width = _AUD_DIMS[self.audio_encoder] if self.audio_encoder != 'none' else 0
        self.in_widths = ([self.c_text] + ([self.img_width] if self.img_width else [])
                          + ([self.aud_width] if self.aud_width else [])
                          + [self.c_text] * (self.streams - 1))     # voice, image token grids
        # --attn: the recall grid sits between the inputs and the registers (a zero ctx_cat block)
        self.attn = (RecallAttention(int(attn), int(attn_ch), S, self.c_text, n_hidden, int(attn_heads),
                                     int(attn_dim), self.c_text, bool(attn_age)) if attn else None)
        self.att_width = self.c_text if attn else 0
        widths = self.in_widths + ([self.att_width] if attn else []) + [n_hidden] * self.K
        n_tok_extra = self.streams - 1
        if self.cd_vec:              # --cd_vec: the token vector goes in as it is (no ctx_cat)
            if not convdelta or not cd_no_gp or self.streams != 1 or len(widths) != 1 or widths[0] != c_context \
                    or grid_hist or grid_conv1d or cd_stem or not dec_pool:
                raise SystemExit(f'--cd_vec needs --convdelta, --cd_no_gp, --dec_pool, one text stream (--lm, no media), '
                                 f'no --grid_hist/--grid_conv1d/--cd_stem, and the embedding width {sum(widths)} '
                                 f'= --c_context {c_context}')
            cd_no_cat = True
        if cd_no_cat:                # --cd_no_cat: the input grid as it is
            if not convdelta or sum(widths) != c_context:
                raise SystemExit(f'--cd_no_cat needs --convdelta and input width {sum(widths)} = --c_context')
            self.ctx_cat = nn.Identity()
        else:
            self.ctx_cat = nn.Conv2d(sum(widths), c_context, 1)
            with torch.no_grad():
                self.ctx_cat.weight.zero_()
                o = 0
                for i, w in enumerate(widths):
                    if i == 0 or len(self.in_widths) - n_tok_extra <= i < len(self.in_widths):
                        n = min(w, c_context)
                        self.ctx_cat.weight[:n, o:o + n, 0, 0] = torch.eye(n)
                    o += w
                self.ctx_cat.bias.zero_()

        # linout: c_context -> n_hidden, semi-orthogonal (norm-preserving, dense and signed) at
        # the centre tap of its K x K kernel, the other taps zero
        # (--linout_kernel 0: none, the last layer's output goes straight on; needs n_hidden == c_context)
        lk = int(linout_kernel)
        if lk == 0:
            if n_hidden != c_context:
                raise SystemExit(f'--linout_kernel 0 needs --n_hidden {c_context} (= --c_context)')
            self.linout = nn.Identity()
        elif lk < 1 or lk % 2 == 0:
            raise SystemExit(f'--linout_kernel {lk}: must be odd (or 0: none)')
        else:
            self.linout = nn.Conv2d(c_context, n_hidden, lk, padding=lk // 2)
            with torch.no_grad():
                self.linout.weight.zero_()
                self.linout.weight[:, :, lk // 2, lk // 2] = nn.init.orthogonal_(
                    torch.empty(n_hidden, c_context))
                self.linout.bias.zero_()

        self.img_enc = ImageEncoder(self.image_encoder) if self.img_width else None   # frozen
        self.aud_enc = (None if not self.aud_width else QuartzNetEncoder()       # frozen
                        if self.audio_encoder == 'quartznet' else LogMelEncoder()  # no weights
                        if self.audio_encoder == 'logmel' else AudioEncoder(self.audio_encoder))

        self.register_buffer('ctx_read_rms', torch.zeros(self.K))       # 0 = not measured yet
        self.register_buffer('rate', torch.tensor([min(1.0, 1.0 / w) for w in self.windows]),
                             persistent=False)
        # --write_gate: the windowed registers' write rates from the working state h, one 1x1 conv
        # (c_context -> n_hidden per gated register) and a sigmoid, its bias at logit(1/W)
        self.gated = [k for k, w in enumerate(self._windows) if w > 1] if write_gate else []
        if self.gated and (lmu or learn_win or surprise):
            raise SystemExit('--write_gate does not combine with --lmu, --learn_win or --write_surprise')
        self.wgate = nn.Conv2d(c_context, n_hidden * len(self.gated), 1) if self.gated else None
        if self.wgate is not None:
            with torch.no_grad():
                self.wgate.weight.zero_()
                self.wgate.bias.copy_(torch.cat([torch.full((n_hidden,), -math.log(self._windows[k] - 1))
                                                 for k in self.gated]))
        self.gate_stats = None       # --write_gate: the last tick's rates, mean and std ([2] tensor)
        # --lmu: the registers with a window over 1 are Legendre memories, one per distinct window
        # (lmu_A<g> [D, D], lmu_B<g> [D] for the g-th, over the registers lmu[g]); the window-1
        # registers are plain copies of o
        self.lmu = []
        if lmu:
            if learn_win or surprise:
                raise SystemExit('--lmu does not combine with --learn_win or --write_surprise')
            for w in dict.fromkeys(w for w in self._windows if w > 1):
                g = len(self.lmu)
                self.lmu.append([k for k, v in enumerate(self._windows) if v == w])
                A, B = _lmu_matrices(len(self.lmu[g]), w)
                self.register_buffer(f'lmu_A{g}', A, persistent=False)
                self.register_buffer(f'lmu_B{g}', B, persistent=False)
            if not self.lmu:
                raise SystemExit(f'--lmu: no register with a window over 1: {self._windows}')
        # --write_surprise ('rat', H) / ('clamp', LO, HI): the slow registers' write gain
        self.surprise = tuple(surprise) if surprise else None
        if self.surprise and self.windows[-1] != 1:
            raise SystemExit('--write_surprise needs a plain-copy last register (window 1)')
        # --learn_win: W_k = 1 + exp(theta_k) for every register but the plain copies (--learn_regs:
        # only those). etr holds the sensitivities d r_k / d a_j (a = 1/W) as (k, j) ->
        # [B, n_hidden, S, S], advanced by _write while etr_on (the training loop's own forwards),
        # reset with the registers; read
        # into the gradient on the ticks with etr_inject (--bptt: the last of each block, since
        # autograd keeps every trace a read uses until the block's backward)
        if learn_win:
            if self.surprise:
                raise SystemExit('--learn_win does not combine with --write_surprise')
            if any(not 1 <= k <= len(self._windows) or self._windows[k - 1] <= 1 for k in learn_regs):
                raise SystemExit(f'--learn_regs {learn_regs}: not a register with a window over 1')
            self.learn = [k for k, w in enumerate(self._windows)
                          if w > 1 and (not learn_regs or k + 1 in learn_regs)]
            self.win_theta = nn.Parameter(torch.tensor([math.log(self._windows[k] - 1)
                                                        for k in self.learn]))
        self.etr, self.etr_on, self.etr_inject = None, False, False
        self.register_buffer('surp_mean', torch.zeros(()))     # running mean surprise; 0 = unset
        self.register_buffer('gain_mean', torch.zeros(()))     # 'rat': running mean gain; 0 = unset
        # --layers: the layers above the first; the state holds every layer's registers in turn
        layers = int(layers or 1)
        if layers < 1:
            raise SystemExit(f'--layers {layers}: at least 1')
        if layers > 1 and (lmu or learn_win or surprise):
            raise SystemExit('--layers over 1 does not combine with --lmu, --learn_win or --write_surprise')
        self.up_windows = [float(w) for w in (up_windows or self._windows)]
        if len(self.up_windows) != self.K or min(self.up_windows, default=1) < 1:
            raise SystemExit(f'--up_ema {up_windows}: {self.K} windows >= 1 token, as --ctx_ema')
        self.up = nn.ModuleList(UpperLayer(n_hidden, c_context, depth, kernel, bn_momentum, lk, self.K)
                                for _ in range(layers - 1))
        self.register_buffer('up_rate', torch.tensor([min(1.0, 1.0 / w) for w in self.up_windows]),
                             persistent=False)
        self.ring_off = n_hidden * self.K * layers   # the registers of every layer, then the ring
        # --convdelta N: N ConvDeltaBlocks between ctx_cat and linout instead of the ContextCNN and
        # registers, the input grid scaled and shifted per position (cd_G, cd_P) so the 49
        # positions can differ; the state is every block's memories and FIFO in turn
        self.cd = (nn.ModuleList(ConvDeltaBlock(c_context, int(cd_heads), int(cd_dim), int(cd_taps), S,
                                                bn_momentum, int(cd_convs or 2), int(cd_fw or 0), int(cd_fw_chunk),
                                                int(cd_fw_kernel or 0), int(cd_fw_dk or 64), bool(cd_neg),
                                                float(cd_band or 0), bool(cd_gamma), bool(cd_delta_first),
                                                bool(cd_recur), bool(cd_no_res), bool(cd_mem_res),
                                                bool(cd_mix_out), int(cd_mix_ch or 0), bool(cd_no_bn),
                                                _block_taus(cd_tau, int(convdelta), int(cd_heads))[i], cd_qkv_conv,
                                                bool(cd_ceil), str(cd_act or 'relu'),
                                                _block_taus(cd_beta, int(convdelta), int(cd_heads), '--cd_beta')[i],
                                                bool(cd_gate_z), bool(cd_gate_sig), mem=str(cd_mem or 'delta'))
                                 for i in range(int(convdelta)))
                   if convdelta else None)
        self.cd_chunk, self.cd_ckpt = int(cd_chunk), False   # cd_ckpt: checkpoint each block (seq)
        if self.cd is not None:
            torch.set_float32_matmul_precision('high')      # TF32 matmuls (the scan, projections)
            self.cd_G = None if cd_no_gp else nn.Parameter(torch.ones(c_context, S, S))   # --cd_no_gp: none
            self.cd_P = None if cd_no_gp else nn.Parameter(torch.zeros(c_context, S, S))
            self.ring_off = sum(b.state_ch for b in self.cd)
        # --cd_stem N: N plain 3x3 conv + BN + ReLU layers on the input grid (no state, no residual)
        bn = dict(affine=False, momentum=bn_momentum or None)
        self.cd_stem = (nn.Sequential(*[m for _ in range(int(cd_stem)) for m in
                                        (nn.Conv2d(c_context, c_context, 3, padding=1),
                                         nn.BatchNorm2d(c_context, **bn), nn.ReLU())])
                        if self.cd is not None and cd_stem else None)
        # --grid_conv1d N: N conv1d(3) + BN + ReLU layers over the token window (padded, length S*S)
        self.grid_c1 = (nn.Sequential(*[m for _ in range(int(grid_conv1d)) for m in
                                        (nn.Conv1d(c_context, c_context, 3, padding=1),
                                         nn.BatchNorm1d(c_context, **bn), nn.ReLU())])
                        if self.cd is not None and grid_conv1d else None)
        # --grid_hist K: cell p of the input grid is sum_j a[j, p] ctx_cat(token t-j); a starts as
        # concentric rings (outer ring t, inward t-1, t-2, ..., the centre the oldest of them),
        # the tokens beyond the rings at 0. The last K-1 token ids ride in the state's first
        # channel (id + 1; 0 = none), so a document start clears them with everything else.
        self.grid_hist = int(grid_hist or 0)
        self.hist_ch = 0
        if self.grid_hist:
            if self.cd is None or self.streams != 1 or self.img_width or self.aud_width:
                raise SystemExit('--grid_hist needs --convdelta and --lm (one text stream, no media)')
            if not 2 <= self.grid_hist <= S * S + 1:
                raise SystemExit(f'--grid_hist {self.grid_hist}: 2 .. {S * S + 1}')
            if grid_conv1d and (grid_spiral or self.grid_hist != S * S):
                raise SystemExit(f'--grid_conv1d: needs --grid_hist {S * S}, no --grid_spiral')
            if grid_conv1d:          # --grid_conv1d: the window in time order, convs over time, no map
                self.grid_a = None
            elif grid_spiral:        # --grid_spiral: token t-j at the j-th cell of a square spiral, no map
                if self.grid_hist > S * S:
                    raise SystemExit(f'--grid_spiral: --grid_hist {self.grid_hist} > {S * S} cells')
                cells = _spiral_cells(S)
                inv = torch.full((S * S,), self.grid_hist, dtype=torch.long)   # cell -> lag (K: empty)
                for j in range(self.grid_hist):
                    inv[cells[j]] = j
                self.register_buffer('spiral_inv', inv, persistent=False)
                self.grid_a = None
            else:
                r = torch.arange(S) - S // 2
                ring = torch.maximum(r.abs()[:, None], r.abs()[None, :])      # 0 centre .. S//2 outer
                a = torch.zeros(self.grid_hist, S, S)
                for j in range(min(self.grid_hist, S // 2 + 1)):
                    a[j][ring == S // 2 - j] = 1.0
                if grid_rings:       # --grid_rings: the rings, fixed
                    self.register_buffer('grid_a', a)
                else:
                    self.grid_a = nn.Parameter(a)
            self.hist_ch = 1
            self.ring_off += 1
        self.dff = None              # [B, K*n_hidden, S, S], detached; None until first step
        self._ablate = None          # --eval_info: registers read as their mean ...
        self._read_mean = None       # ... which is this [1, K*n_hidden, S, S] tensor

    @property
    def windows(self):
        if not self.learn:
            return self._windows
        w = list(self._windows)
        for k, v in zip(self.learn, (1 + self.win_theta.detach().exp()).tolist()):
            w[k] = v
        return w

    def _rates(self):
        """[K] write rates 1/W; --learn_win: those of the learned windows carry the gradient."""
        if not self.learn:
            return self.rate
        a = self.rate.clone()
        a[self.learn] = torch.sigmoid(-self.win_theta)
        return a

    def pretrained_params(self):
        """The borrowed embedding and lm_head, deduplicated (tiny8m ties them); none for byte, words (--byte_onehot:
        the fixed identities)."""
        if self.onehot:
            return [self.tok_embed.weight, self.text_dec.lmhead.weight]
        if self.own:
            return []
        seen, out = set(), []
        for m in (self.tok_embed, self.text_dec.lmhead):
            for p in m.parameters():
                if id(p) not in seen:
                    seen.add(id(p))
                    out.append(p)
        return out

    def new_state(self, B, device):
        """[B, K*n_hidden (+ --attn W*R), S, S]: the registers, then the recall entries (always
        zero: an empty slot)."""
        shape = (B, self.ring_off, self.S, self.S)
        if self.init_mode == 'gaussian':
            h = torch.randn(shape, device=device)
        elif self.init_mode == 'relu':
            h = torch.randn(shape, device=device).relu()
        else:
            h = torch.zeros(shape, device=device)
        if self.attn is not None:
            h = torch.cat([h, h.new_zeros(B, self.attn.W * self.attn.R, self.S, self.S)], 1)
        return h

    def regs(self, dff):
        """The first layer's K registers of a state (without --layers' upper registers and --attn's
        recall entries)."""
        return dff[:, :self.n_hidden * self.K] if self.attn is not None or self.up else dff

    def all_regs(self, dff):
        """Every layer's registers (without --attn's recall entries)."""
        return dff[:, :self.ring_off]

    def image_grid(self, views):
        """Encoder views [N, 3, 224, 224] -> image grid [N, 2048, S, S], each position
        RMS-normalized over channels (as the token embedding is)."""
        f = self.img_enc(views)
        if f.shape[-1] != self.S:
            f = F.adaptive_avg_pool2d(f, self.S)
        return f * torch.rsqrt(f.pow(2).mean(dim=1, keepdim=True) + 1e-12)

    def audio_grid(self, lat, ends):
        """Latents [N, 512, T] and frames heard [N] -> audio grid [N, 512, S, S] (see
        _aud_windows), each position RMS-normalized over channels; silence-before-start stays 0.
        quartznet: lat is the int16 sound buffers [N, L] (see _qn_buffer), the grid [N, 1024,
        S, S] (see QuartzNetEncoder.grids)."""
        if self.audio_encoder in _WAV_ENCODERS:
            a = self.aud_enc.grids(lat, ends, self.S)
        else:
            a = _aud_windows(lat, ends, self.S).float()
        return a * torch.rsqrt(a.pow(2).mean(dim=1, keepdim=True) + 1e-6)

    def expand(self, idx):
        """streams 3: a one-stream idx [B] -> [B, 3], the text stream with voice and image
        silent (_PAD; _NULL at a blink), as on a text row."""
        if self.streams == 1 or idx.dim() == 2:
            return idx
        quiet = torch.where(idx == _NULL, _NULL, _PAD)
        return torch.stack([idx, quiet, quiet], dim=1)

    def _tok_grid(self, idx):
        B = idx.shape[0]
        tok = self.tok_embed(idx.clamp(min=0))
        tok = tok * torch.rsqrt(tok.pow(2).mean(dim=1, keepdim=True) + 1e-12)
        tok = tok.masked_fill((idx < 0)[:, None], 0.0)      # _NULL / _PAD: a zero token grid
        return tok.view(B, self.c_text, 1, 1).expand(-1, -1, self.S, self.S)

    def _inputs(self, idx, img, aud=None):
        """The input grids, in self.in_widths order: the RMS-normalized token embedding
        broadcast over the grid, then (image model) the image grid and (audio model) the audio
        grid, zeros where None, then (streams 3) the voice and image token grids."""
        idx = self.expand(idx)
        cols = [idx] if idx.dim() == 1 else list(idx.unbind(1))
        blink = cols[0] == _NULL
        B = idx.shape[0]
        grids = [self._tok_grid(cols[0])]
        if self.img_width:
            if img is None:
                img = grids[0].new_zeros(B, self.img_width, self.S, self.S)
            else:      # <NUL> is a blink: no token AND no image, the registers carry on
                img = img.masked_fill(blink[:, None, None, None], 0.0)
            grids.append(img)
        if self.aud_width:
            if aud is None:
                aud = grids[0].new_zeros(B, self.aud_width, self.S, self.S)
            else:      # ... and no sound (a _PAD tick keeps both)
                aud = aud.masked_fill(blink[:, None, None, None], 0.0)
            grids.append(aud)
        grids += [self._tok_grid(c) for c in cols[1:]]
        return grids

    def heads(self, o):
        """Layer output -> logits: [B, vocab], or (streams 3) [B, 3, vocab] for text, voice,
        image."""
        if self.streams == 1:
            return self.text_dec(o)
        return torch.stack([self.text_dec(o), self.voc_dec(o), self.img_dec(o)], dim=1)

    def _read(self, dff, inj=None):
        """The K registers as ctx_cat reads them (inj: --learn_win's per-register addends)."""
        if not self.K:                 # --ctx_tau none: the recall ring is the whole state
            return []
        regs = list(dff.chunk(self.K, dim=1))
        if inj is not None:
            regs = [r + e for r, e in zip(regs, inj)]
        if self._ablate:
            mu = self._read_mean.chunk(self.K, dim=1)
            regs = [mu[k].expand_as(r) if k in self._ablate else r for k, r in enumerate(regs)]
        if self.read_rmsnorm:          # per sample and grid position, over channels
            return [r * (self.read_norm * torch.rsqrt(r.pow(2).mean(dim=1, keepdim=True) + 1e-6)) for r in regs]
        if self.read_norm > 0:
            run = self.ctx_read_rms
            if self.training or bool((run == 0).any()):
                with torch.no_grad():
                    b = torch.stack([r.float().pow(2).mean() for r in regs]).sqrt()
                    if self.training:
                        run.copy_(torch.where(run == 0, b, 0.99 * run + 0.01 * b))
                    sc = torch.where(run == 0, b, run)
            else:
                sc = run
            regs = [r * (self.read_norm / (sc[k] + 1e-12)) for k, r in enumerate(regs)]
        return regs

    def _cascade(self, o, dff):
        """--layers: an upper layer's registers dff written from its addend o, as _write's cascade
        (at the --up_ema windows, no --learn_win / --write_surprise)."""
        new = []
        for k, p in enumerate(dff.chunk(self.K, dim=1)):
            inp = o - sum(new) if k else o
            new.append(p + self.up_rate[k] * (inp - p))
        return torch.cat(new, dim=1)

    def _gate(self, h):
        """--write_gate: {k: [B, N, S, S] write rate} for the windowed registers, else None."""
        if self.wgate is None:
            return None
        a = torch.sigmoid(self.wgate(h))
        self.gate_stats = torch.stack(torch.std_mean(a.detach()))[[1, 0]]
        return dict(zip(self.gated, a.chunk(len(self.gated), dim=1)))

    def _write(self, o, dff, gain=None, gate=None):
        """Laplacian-pyramid cascade: register k blends toward o minus registers 1..k-1 as
        just written. gain [B] (--write_surprise) scales the rate of every register but the
        plain copy, capped at 1. --lmu: the Legendre memory instead, the copies holding o."""
        if not self.K:
            return dff
        if self.lmu:
            regs = dff.chunk(self.K, dim=1)
            new = [o] * self.K
            for g, ks in enumerate(self.lmu):
                A, B = getattr(self, f'lmu_A{g}'), getattr(self, f'lmu_B{g}')
                m = torch.einsum('ij,j...->i...', A, torch.stack([regs[k] for k in ks]))
                m = m + B.view(-1, 1, 1, 1, 1) * o
                for i, k in enumerate(ks):
                    new[k] = m[i]
            return torch.cat(new, dim=1)
        new = []
        rates = self._rates().detach()
        for k, p in enumerate(dff.chunk(self.K, dim=1)):
            inp = o - sum(new) if k else o
            r = rates[k]
            if gate is not None and k in gate:         # --write_gate: per channel and position
                r = gate[k]
            elif gain is not None and self.windows[k] > 1:
                r = (r * gain).clamp(max=1.0).view(-1, 1, 1, 1)
            new.append(p + r * (inp - p))
        if self.learn and self.etr_on:
            self._advance_traces(o.detach(), dff.detach(), [n.detach() for n in new], rates)
        return torch.cat(new, dim=1)

    @torch.no_grad()
    def _advance_traces(self, o, dff, new, a):
        """--learn_win: e_kj <- (1 - a_k) e_kj + [k = j] (inp_k - r_k) - a_k sum_{i<k} e'_ij, the
        exact sensitivity of the cascade write to rate a_j (the layer output held fixed)."""
        old, E = self.etr or {}, {}
        for k, p in enumerate(dff.chunk(self.K, dim=1)):
            for j in self.learn:
                if j > k:
                    continue
                e = (1 - a[k]) * old[(k, j)] if (k, j) in old else torch.zeros_like(p)
                if k == j:
                    e = e + ((o - sum(new[:k]) if k else o) - p)
                up = [E[(i, j)] for i in range(j, k)]
                if up:
                    e = e - a[k] * sum(up)
                E[(k, j)] = e
        self.etr = E

    @torch.no_grad()
    def _gain(self, idx, dff):
        """--write_surprise: [B] write gain from the surprise s of the text token being read
        (-log p under the text logits of the state before it; the registers of a cascade
        whose last is a plain copy sum to the previous layer output) and its running mean m.
        'rat': H / (1 + (H-1) exp(m - s)) = H pm / ((H-1) p + pm), over its own running mean;
        'clamp': s / m clamped to (LO, HI). 1 for no token (<NUL> blink, pad). Training
        updates the means; until they are set, the row's own surprise stands in (gain 1)."""
        t = self.expand(idx)
        t = t[:, 0] if t.dim() == 2 else t
        lp = F.log_softmax(self.text_dec(sum(dff.chunk(self.K, dim=1))).float(), dim=-1)
        s = -lp.gather(1, t.clamp(min=0)[:, None])[:, 0]
        ok = t >= 0
        run = self.surp_mean
        if self.training and bool(ok.any()):
            b = s[ok].mean()
            run.copy_(torch.where(run == 0, b, 0.999 * run + 0.001 * b))
        m = torch.where(run > 0, run, s)
        if self.surprise[0] == 'rat':
            H = self.surprise[1]
            g = H / (1 + (H - 1) * torch.exp(m - s))
            gm = self.gain_mean
            if self.training and bool(ok.any()):
                b = g[ok].mean()
                gm.copy_(torch.where(gm == 0, b, 0.999 * gm + 0.001 * b))
            g = g / torch.where(gm > 0, gm, torch.ones_like(gm))
        else:
            g = (s / m.clamp(min=1e-6)).clamp(*self.surprise[1:])
        return torch.where(ok, g, torch.ones_like(g))

    def _cd_in(self, idx, img=None, aud=None):
        """--convdelta: the input grid [M, C, S, S] for a batch of ticks (--grid_hist: idx is
        [M, K], the tokens t, t-1, ..., -1 where none)."""
        if self.grid_hist:
            M, K = idx.shape
            e = self.tok_embed(idx.clamp(min=0))
            e = (e * torch.rsqrt(e.pow(2).mean(-1, keepdim=True) + 1e-12)).masked_fill((idx < 0)[..., None], 0.0)
            y = self.ctx_cat(e.reshape(M * K, -1, 1, 1)).view(M, K, -1)              # [M, K, C]
            if self.grid_c1 is not None:   # --grid_conv1d: oldest .. newest, the convs in _pre
                return y.flip(1).transpose(1, 2).reshape(M, -1, self.S, self.S)
            if self.grid_a is None:  # --grid_spiral: each cell holds its token (empty cells 0)
                y = torch.cat([y, y.new_zeros(M, 1, y.shape[2])], 1)
                x = y.index_select(1, self.spiral_inv).transpose(1, 2).reshape(M, -1, self.S, self.S)
            else:
                x = torch.einsum('mkc,kp->mcp', y, self.grid_a.view(K, -1)).view(M, -1, self.S, self.S)
            return self._gp(x)
        return self._gp(self.ctx_cat(torch.cat(self._inputs(idx, img, aud), 1)))

    def _gp(self, x):
        """The per-position scale and shift (--cd_no_gp: none)."""
        return x if self.cd_G is None else x * self.cd_G + self.cd_P

    def _pre(self, x):
        """The input grid [M, C, S, S] -> the first block's input: --grid_conv1d's convs over the
        window (then the per-position scale and shift), --cd_stem's convs."""
        if self.grid_c1 is not None:
            x = self._gp(self.grid_c1(x.flatten(2)).view_as(x))
        return self.cd_stem(x) if self.cd_stem is not None else x

    def _hist_get(self, dff):
        """--grid_hist: the last K-1 token ids in a state [B, K-1], newest first (-1: none)."""
        return dff[:, 0].flatten(1)[:, :self.grid_hist - 1].round().long() - 1

    def _hist_put(self, ids):
        """--grid_hist: ids [B, K-1] -> the state's history channel [B, 1, S, S]."""
        h = ids.new_zeros(ids.shape[0], self.S * self.S, dtype=torch.float32)
        h[:, :ids.shape[1]] = (ids + 1).clamp(min=0).float()
        return h.view(-1, 1, self.S, self.S)

    @contextlib.contextmanager
    def _bn_hold(self):
        """A checkpointed block's recompute leaves BatchNorm's running statistics and step
        counts where the forward left them."""
        bns = [m for m in self.modules() if isinstance(m, nn.BatchNorm2d)]
        saved = [(m.momentum, m.num_batches_tracked.clone()) for m in bns]
        for m in bns:
            m.momentum = 0.0
        try:
            yield
        finally:
            for m, (mo, n) in zip(bns, saved):
                m.momentum = mo
                m.num_batches_tracked.copy_(n)

    @contextlib.contextmanager
    def replay(self, X, window=64):
        """--convdelta eval: X [B, T] will be fed to forward() tick by tick from a zero state with
        no resets; compute it a window at a time with seq_forward instead and serve each tick's
        output from the window (self.dff then holds the state at the window's end)."""
        if self.cd is None or self.streams != 1 or X.dim() != 2:
            yield
            return
        if any(b.fw for b in self.cd):   # --cd_fw: the 3x3 key patches are 9x the grid; smaller windows
            window = min(window, 16)
        self._replay = dict(X=X, t=0, t0=0, o=None, w=window)
        try:
            yield
        finally:
            self._replay = None

    def _replay_tick(self, idx):
        r = self._replay
        t, X = r['t'], r['X']
        if t >= X.shape[1] or not torch.equal(idx, X[:, t]):
            raise RuntimeError('model.replay: forward() was not fed the replayed sequence in order')
        if r['o'] is None or t >= r['t0'] + r['o'].shape[1]:
            B, w = X.shape[0], min(r['w'], X.shape[1] - t)
            dff = self.dff if self.dff is not None and self.dff.shape[0] == B else self.new_state(B, X.device)
            o, self.dff = self.seq_forward(X[:, t:t + w], torch.zeros(B, w, dtype=torch.bool, device=X.device), dff)
            r['o'], r['t0'] = o.view(B, w, *o.shape[1:]), t
        r['t'] = t + 1
        return r['o'][:, t - r['t0']]

    def seq_forward(self, idx, reset, dff, img=None, aud=None):
        """--convdelta: a whole sequence at once. idx [B, T(, 3)], reset [B, T] (state zero
        entering that tick), dff [B, ring_off, S, S] entering tick 0 -> (o [B*T, n_hidden, S, S],
        the state after the last tick). Equal to T calls of step."""
        B, T = idx.shape[:2]
        sts, off = [], self.hist_ch
        if self.grid_hist:           # each tick's last K tokens, none before a document start
            K = self.grid_hist
            ext = torch.cat([self._hist_get(dff).flip(1), idx], 1)                  # oldest first
            doc = torch.cat([reset.new_zeros(B, K - 1, dtype=torch.long), torch.cumsum(reset.long(), 1)], 1)
            ids = []
            for j in range(K):
                ok = doc[:, K - 1 - j:K - 1 - j + T] == doc[:, K - 1:]
                ids.append(torch.where(ok, ext[:, K - 1 - j:K - 1 - j + T], -1))
            x = self._cd_in(torch.stack(ids, 2).flatten(0, 1))
            last = torch.where(doc[:, T:].flip(1) == doc[:, -1:], ext[:, T:].flip(1), -1)   # newest first
            sts.append(self._hist_put(last))
        else:
            x = self._cd_in(idx.flatten(0, 1), img, aud)
        if self.cd_stem is not None or self.grid_c1 is not None:
            if self.cd_ckpt and torch.is_grad_enabled():
                x = torch.utils.checkpoint.checkpoint(self._pre, x, use_reentrant=False,
                                                      context_fn=lambda: (contextlib.nullcontext(), self._bn_hold()))
            else:
                x = self._pre(x)
        x = x.view(B, T, self.c_context, self.S, self.S)
        if self.cd_vec:              # the token vector (the input grid is it, replicated)
            x = x[..., 0, 0]
        for blk in self.cd:
            st = dff[:, off:off + blk.state_ch]
            off += blk.state_ch
            if self.cd_ckpt and torch.is_grad_enabled():
                x, st = torch.utils.checkpoint.checkpoint(
                    self._blk_seq, blk, x, st, reset, use_reentrant=False,
                    context_fn=lambda: (contextlib.nullcontext(), self._bn_hold()))
            else:
                x, st = self._blk_seq(blk, x, st, reset)
            sts.append(st)
        if self.cd_vec:              # [B, T, C] -> [B*T, C, 1, 1], a one-cell grid for the decoder
            return x.flatten(0, 1)[:, :, None, None], torch.cat(sts, 1)
        return self.linout(x.flatten(0, 1)), torch.cat(sts, 1)

    def _blk_seq(self, blk, x, st, reset):
        """One block over a window; --cd_vec: x [B, T, C] replicated over the grid in, the grid average out."""
        if not self.cd_vec:
            return blk.seq(x, st, reset, self.cd_chunk)
        y, st = blk.seq(x[..., None, None].expand(*x.shape, self.S, self.S), st, reset, self.cd_chunk)
        return y.mean((3, 4)), st

    def step(self, idx, dff, img=None, aud=None):
        """One token for every row: -> (new state, layer output). No detach."""
        if self.cd is not None:
            if self.grid_hist:
                ids = torch.cat([idx[:, None], self._hist_get(dff)], 1)            # t, t-1, ...
                x, sts, off = self._cd_in(ids), [self._hist_put(ids[:, :self.grid_hist - 1])], 1
            else:
                x, sts, off = self._cd_in(idx, img, aud), [], 0
            x = self._pre(x)
            if self.cd_vec:          # --cd_vec: one vector between blocks, replicated in, grid-averaged out
                v = x[:, :, 0, 0]
                for blk in self.cd:
                    y, st = blk.step(v[:, :, None, None].expand(-1, -1, self.S, self.S), dff[:, off:off + blk.state_ch])
                    off += blk.state_ch
                    sts.append(st)
                    v = y.mean((2, 3))
                return torch.cat(sts, 1), v[:, :, None, None]
            for blk in self.cd:
                x, st = blk.step(x, dff[:, off:off + blk.state_ch])
                off += blk.state_ch
                sts.append(st)
            return torch.cat(sts, 1), self.linout(x)
        ring = dff[:, self.ring_off:] if self.attn is not None else None
        nk = self.n_hidden * self.K
        ups = [dff[:, nk * (i + 1):nk * (i + 2)] for i in range(len(self.up))]
        dff = self.regs(dff)
        gain = self._gain(idx, dff) if self.surprise else None
        inj = None
        if self.learn and self.etr_inject and self.etr and torch.is_grad_enabled():
            # value 0, gradient d loss/d a_j = <d loss/d r_k, d r_k/d a_j> summed over registers
            a = self._rates()
            d = a - a.detach()
            inj = [sum((d[j] * e for (kk, j), e in self.etr.items() if kk == k),
                       torch.zeros((), device=dff.device)) for k in range(self.K)]
        ins = self._inputs(idx, img, aud)
        if self.attn is not None:
            a = self.attn.read(ins[0][:, :, 0, 0], ring)
            ins = ins + [a[:, :, None, None].expand(-1, -1, self.S, self.S)]
        x = self.ctx_cat(torch.cat(ins + self._read(dff, inj), dim=1))
        h = self.context(x)
        o = self.linout(h)
        new = self._write(o, dff, gain, self._gate(h))
        o1 = o
        for u, h in zip(self.up, ups):                 # --layers: in series, each adding to o
            d = u(o, h)
            new = torch.cat([new, self._cascade(d, h)], 1)
            o = o + d
        if self.attn is not None:
            new = torch.cat([new, self.attn.write(ring, ins[0], o1)], 1)
        return new, o

    def forward(self, idx, targets=None, flag=None, img=None, aud=None, keep=0.0, graph=False):
        """idx [B] current tokens; targets [B] next tokens or None; flag [B] rows starting a
        document (their registers reset, or are scaled by keep if nonzero: --reset_scale);
        img [B, 2048, S, S] image grid and aud [B, 512, S, S] audio grid, or None (zeros).
        Advances self.dff by one step; graph (--bptt): self.dff keeps its autograd graph."""
        B, dev = idx.shape[0], idx.device
        if getattr(self, '_replay', None) is not None:      # --convdelta eval (replay)
            assert img is None and aud is None and (flag is None or not flag.any())
            o = self._replay_tick(idx)
            logits = self.heads(o)
            return logits, (F.cross_entropy(logits, targets.long()) if targets is not None else None)
        if self.dff is None or self.dff.shape[0] != B or self.dff.device != dev:
            self.dff = self.new_state(B, dev)
        if flag is not None and flag.any():
            self.dff = self.dff.clone()
            if keep:
                self.dff[flag] = self.dff[flag] * keep
            else:
                self.dff[flag] = self.new_state(int(flag.sum()), dev)
            if self.etr and self.etr_on:    # a fresh (or scaled) register has a fresh trace
                m = torch.where(flag, keep, 1.0).view(-1, 1, 1, 1).to(dev)
                self.etr = {kj: e * m for kj, e in self.etr.items()}
        new, o = self.step(idx, self.dff, img, aud)
        self.dff = new if graph else new.detach().clone()
        if self.streams == 3 and idx.dim() == 1:     # a one-stream caller: the text stream
            logits = self.text_dec(o)
        else:
            logits = self.heads(o)
        loss = F.cross_entropy(logits, targets.long()) if targets is not None else None
        return logits, loss

    @torch.no_grad()
    @torch.no_grad()
    def generate_batch(self, prompts, n_tokens, temperature=1.0):
        """Text only, as generate but every prompt at once: rows of equal-length prompt ids ->
        each row's sampled continuation ([] for a row that hit NaN/Inf)."""
        self.eval()
        dev = next(self.parameters()).device
        P = torch.tensor(prompts, device=dev)
        dff, o = self.new_state(P.shape[0], dev), None
        for t in range(P.shape[1]):
            dff, o = self.step(P[:, t], dff)
        outs, ok = [], torch.ones(P.shape[0], dtype=torch.bool, device=dev)
        for _ in range(n_tokens):                 # one tick each
            logits = self.text_dec(o).float()
            ok &= logits.isfinite().all(-1) & dff.flatten(1).isfinite().all(-1)
            prob = F.softmax(torch.nan_to_num(logits) / max(temperature, 1e-6), dim=-1)
            b = torch.multinomial(_truncate(prob), 1)[:, 0]
            outs.append(b)
            dff, o = self.step(torch.where(b == _NUL_ID, _PAD, b) if _NUL_ID is not None else b, dff)
        return [r if k else [] for r, k in zip(torch.stack(outs, 1).tolist(), ok.tolist())]

    @torch.no_grad()        # sampling: no graph (it held every tick's activations until the end)
    def generate(self, prompt_ids, n_tokens, temperature=1.0, image=None, video=None,
                 stop_chars=None, h0=None):
        """Sample n_tokens after prompt_ids (opened with _NULL, see _prompt_ids) on a private
        state; short only on NaN/Inf. image: uint8 [3, h, w], seen through a fresh random
        224x224 crop every token (as in training); None = text-only. video: a _VideoClip,
        played at its own token rate (see _VideoClip.at); its frames and/or sound may be
        None (blind / deaf). stop_chars: stop early once the text (<NUL> dropped) is that
        many characters long. h0: the starting registers [1, ...] (None = zero)."""
        self.eval()
        dev = next(self.parameters()).device
        bank = _bank([image], dev) if image is not None else None
        pos = [0]

        def feed(b, dff):
            img = self.image_grid(_views(*bank)) if bank is not None else None
            aud = None
            if video is not None:
                img, aud = video.grids(self, [video.at(pos[0])], dev)
            pos[0] += 1
            new, o = self.step(torch.tensor([b], device=dev), dff, img, aud)
            logits = self.text_dec(o)
            if not (new.isfinite().all() and logits.isfinite().all()):
                print('generate: NaN/Inf')
                return None, None
            return logits, new

        out, dff, logits = [], self.new_state(1, dev) if h0 is None else h0, None
        for b in prompt_ids:
            logits, dff = feed(b, dff)
            if logits is None:
                return out
        drop = args.voice_drop if args.inner_voice and video is not None else 0.0
        for _ in range(n_tokens):                 # one tick each
            prob = F.softmax(logits[0] / max(temperature, 1e-6), dim=-1)
            b = torch.multinomial(_truncate(prob), 1).item()
            out.append(b)
            if stop_chars and b != _NUL_ID and len(_decode_plain(out)) >= stop_chars:
                return out
            # --voice_drop: a dropped word is said (shown) but not fed back
            fed = _PAD if b == _NUL_ID or (drop and random.random() < drop) else b
            logits, dff = feed(fed, dff)
            if logits is None:
                return out
        return out

    @torch.no_grad()
    def generate3(self, n_ticks, video, temperature=1.0):
        """streams 3: n_ticks of a _VideoClip from a _NULL blink on a private state, every
        stream's sample fed back (no word after a <NUL>) -> (text, voice, image) id lists with
        <NUL> dropped, and each token's tick; short only on NaN/Inf."""
        self.eval()
        dev = next(self.parameters()).device
        dff = self.new_state(1, dev)
        x = torch.full((1, 3), _NULL, dtype=torch.long, device=dev)
        outs, ticks = ([], [], []), ([], [], [])
        for k in range(n_ticks):
            img, aud = video.grids(self, [video.at(k)], dev)
            dff, o = self.step(x, dff, img, aud)
            logits = self.heads(o)[0]
            if not (dff.isfinite().all() and logits.isfinite().all()):
                print('generate3: NaN/Inf')
                break
            prob = F.softmax(logits.float() / max(temperature, 1e-6), dim=-1)
            b = torch.multinomial(_truncate(prob), 1)[:, 0]
            for st in range(3):
                if int(b[st]) != _NUL_ID:
                    outs[st].append(int(b[st]))
                    ticks[st].append(k)
            x = torch.where(b == _NUL_ID, _PAD, b)[None]
        return outs, ticks


# ── data ──────────────────────────────────────────────────────────────────────

# name -> (hub repo, config, split, text column)
_TEXT_DATASETS = {
    'tiny':          ('roneneldan/TinyStories', None, 'train', 'text'),
    'c4':            ('allenai/c4', 'en', 'train', 'text'),
    'web':           ('Skylion007/openwebtext', None, 'train', 'text'),
    'pile':          ('EleutherAI/the_pile_deduplicated', None, 'train', 'text'),
    'pile_nc':       ('monology/pile-uncopyrighted', None, 'train', 'text'),
    'swiki':         ('wikimedia/wikipedia', '20231101.simple', 'train', 'text'),
    'fwedu':         ('HuggingFaceFW/fineweb-edu', 'sample-10BT', 'train', 'text'),
    'fineweb':       ('HuggingFaceFW/fineweb', 'sample-10BT', 'train', 'text'),
    'fwcrawl':       ('HuggingFaceFW/fineweb', 'CC-MAIN-2025-26', 'train', 'text'),
    'cosmo':         ('HuggingFaceTB/cosmopedia', 'stories', 'train', 'text'),
    'cosmoweb':      ('HuggingFaceTB/cosmopedia', 'web_samples_v2', 'train', 'text'),
    'smolcosmo':     ('HuggingFaceTB/smollm-corpus', 'cosmopedia-v2', 'train', 'text'),
    'smolfwedu':     ('HuggingFaceTB/smollm-corpus', 'fineweb-edu-dedup', 'train', 'text'),
    'dclmedu':       ('HuggingFaceTB/dclm-edu', None, 'train', 'text'),
    'strangetb':     ('nampdn-ai/tiny-strange-textbooks', None, 'train', 'text'),
    'tinytb':        ('nampdn-ai/tiny-textbooks', None, 'train', 'textbook'),
    'tinywt':        ('nampdn-ai/tiny-webtext', None, 'train', ('human', 'bot', 'part_of_speech')),
    'minifw':        ('nampdn-ai/mini-fineweb', 'sample-100BT', 'train', 'text'),
    'sebooks':       ('Nelathan/standardebooks', None, 'train', 'text'),
    'simplestories': ('SimpleStories/SimpleStories', None, 'train', 'story'),
    'littlec':       ('littlelearner/LittleCurriculum', None, 'train', 'text'),
    'ppdf':          ('ArrowLabs/PerfectPdfs', None, 'train', 'text'),
}

# Repos too large to resolve on demand: only the shards already in the hub cache are read,
# from (repo, subdirectory).
_HUB_SUBSET = {
    'smolcosmo': ('HuggingFaceTB/smollm-corpus', 'cosmopedia-v2'),
    'smolfwedu': ('HuggingFaceTB/smollm-corpus', 'fineweb-edu-dedup'),
    'dclmedu':   ('HuggingFaceTB/dclm-edu', 'data'),
    'fineweb':   ('HuggingFaceFW/fineweb', 'sample/10BT'),
    'fwcrawl':   ('HuggingFaceFW/fineweb', 'data/CC-MAIN-2025-26'),
    'minifw':    ('nampdn-ai/mini-fineweb', 'sample/100BT'),
    'littlec':   ('littlelearner/LittleCurriculum', ''),   # shard_*.parquet at the repo root
    'ppdf':      ('ArrowLabs/PerfectPdfs', 'data'),
}

# Local document parquets (a 'text' column) written by a prep script: name -> directory.
_LOCAL_PARQUET = {
    'babylm':   _DATA + '/babylm2026_nat/docs',  # tools/babylm_prep.py: BabyLM 2026 Strict, marked documents
    'babylm1k': _DATA + '/babylm2026_docs',      # v473: the same cut into ~1000-word pieces (--chunk 1000)
    'babylmseq': _DATA + '/babylm2026_seq2',     # the same pieces, up to 16 of a document in order per row (--seq 16;
                                              # Switchboard hidden in simple_wiki cut out, v476 on)
    'babylmseq0': _DATA + '/babylm2026_seq',     # v475's build (that Switchboard labelled simple_wiki, tabs kept)
    'babylmdev': _DATA + '/babylm2026_dev',      # BabyLM's official dev split as ~1000-word pieces: eval only
    'qaipt':     _DATA + '/qa_ipt',              # tools/qa_prep.py: RefinedWeb pages + synthesized Q/A pairs (ODC-BY)
}
_EVAL_ONLY = {'babylmdev'}                  # a held-out split as a whole: --eval_corpora only, never --mix

# Train-only corpora: a fixed 1/_HOLDOUT_MOD of documents, chosen by a hash of the text, is
# held out for eval and skipped in training (deterministic, streaming-compatible).
_HASH_HOLDOUT = {'swiki', 'fwedu', 'fineweb', 'fwcrawl', 'cosmo', 'cosmoweb', 'smolcosmo',
                 'smolfwedu', 'strangetb', 'sebooks', 'dclmedu', 'littlec', 'simplestories', 'babylm', 'babylm1k',
                 'babylmseq', 'babylmseq0', 'qaipt', 'minifw', 'ppdf'}
_HOLDOUT_MOD = 32

# Corpora with a real held-out split; a triple is a held-out set in another repo.
_EVAL_SPLITS = {
    'tinytb':  'test',
    'tinywt':  'validation',
    'tiny':    'validation',
    'c4':      'validation',
    'web':     'train[-3000:]',       # the tail tools/score.py holds out
    'pile':    ('mit-han-lab/pile-val-backup', None, 'validation'),
    'pile_nc': ('mit-han-lab/pile-val-backup', None, 'validation'),
}
_STREAM_EVAL = {'c4'}                  # always streamed for eval (the config is huge)


def _is_heldout(text):
    # crc32, not hash(): stable across processes and Python versions
    return zlib.crc32(text[:512].encode('utf-8', 'ignore')) % _HOLDOUT_MOD == 0


def _corpus_text(name, example):
    col = _TEXT_DATASETS[name][3] if name in _TEXT_DATASETS else 'text'
    if isinstance(col, tuple):        # several columns of one row as one document, blank-line separated
        return '\n\n'.join(t.strip() for t in (example.get(c) or '' for c in col) if t.strip())
    return example.get(col, example.get('text', '')) or ''


def _hub_subset_files(name):
    repo, sub = _HUB_SUBSET[name]
    home = os.environ.get('HF_HOME') or os.path.expanduser('~/.cache/huggingface')
    root = os.path.join(home, 'hub', 'datasets--' + repo.replace('/', '--'), 'snapshots')
    return sorted(glob.glob(os.path.join(root, '*', sub, '*.parquet')))


def _shard_files(hf, cfg, n):
    """First n train shard paths of a hub dataset repo (config subdir cfg if any)."""
    from huggingface_hub import HfApi
    exts = ('.parquet', '.jsonl.zst', '.json.zst', '.jsonl.gz', '.json.gz', '.jsonl')
    sib = [s.rfilename for s in HfApi().repo_info(hf, repo_type='dataset').siblings]
    par = sorted(f for f in sib if f.endswith(exts))
    if cfg:                             # fineweb(-edu) config sample-10BT lives under sample/10BT/
        d = {cfg, cfg.replace('-', '/', 1)}
        par = [f for f in par if any(f'/{x}/' in f or f.startswith(f'{x}/') for x in d)]
    par = [f for f in par if 'train' in f] or (par if cfg else [])    # a config's files need not say train
    if n and not par:
        raise SystemExit(f'{hf} {cfg}: --shards {n} matched no parquet files in the repo')
    return par[:n]


def _local_files(name):
    files = sorted(glob.glob(os.path.join(_LOCAL_PARQUET[name], '*.parquet')))
    if not files:
        raise SystemExit(f'{name}: no parquet under {_LOCAL_PARQUET[name]}; run its prep script first')
    return files


def _load_corpus(name, streaming, shards=None):
    from datasets import load_dataset, DownloadConfig
    if name in _EVAL_ONLY:
        raise SystemExit(f'{name} is a held-out split: --eval_corpora only, not --mix/--dataset')
    if name in _LOCAL_PARQUET:
        files = _local_files(name)
        print(f'{name}: {len(files)} local parquet file(s) from {_LOCAL_PARQUET[name]}', flush=True)
        return load_dataset('parquet', data_files={'train': files}, streaming=streaming)
    if name in _HUB_SUBSET:
        files = _hub_subset_files(name)
        if not files:
            raise SystemExit(f'{name}: no downloaded parquet files under HF_HOME for '
                             f'{_HUB_SUBSET[name]}; fetch a subset first')
        k = args.shard_offset
        files = files[k:k + shards] if shards else files[k:]
        print(f'{name}: {len(files)} local parquet file(s) from the hub cache'
              + (f', from shard {k}: {[os.path.basename(f) for f in files][:4]}' if k else ''),
              flush=True)
        return load_dataset('parquet', data_files={'train': files}, streaming=streaming)
    if name not in _TEXT_DATASETS:
        raise SystemExit(f'unknown dataset: {name}')
    hf, cfg, _, _ = _TEXT_DATASETS[name]
    if streaming:
        return load_dataset(hf, cfg, streaming=True)
    files = _shard_files(hf, cfg, shards) if shards else []
    if files:
        print(f'{name}: --shards {shards} -> {len(files)} shard(s)')
        load = lambda dlc: load_dataset(hf, data_files={'train': files}, download_config=dlc,
                                        verification_mode='no_checks')
    else:
        load = lambda dlc: load_dataset(hf, cfg, download_config=dlc)
    dlc = DownloadConfig(num_proc=4, max_retries=8)
    while True:                       # ride out HF 429 rate limits; cached shards persist
        try:
            return load(dlc)
        except Exception as e:
            if '429' not in str(e) and 'Too Many Requests' not in str(e):
                raise
            print(f'HF 429 rate-limit on {name}; cooling down 300s ...', flush=True)
            time.sleep(300)


# the data order: --data_seed, else the loaded run's, else --seed. A resume goes on in that order past every document
# the run has read (see --data_seed): _DATA_SKIP[corpus] documents are skipped
_ckpt_args = _loaded_ckpt['saved_args'] if _start_step else {}
_DATA_SEED = (args.data_seed if args.data_seed is not None else _ckpt_args.get('data_seed')
              if _ckpt_args.get('data_seed') is not None else _ckpt_args.get('seed', args.seed) if _start_step
              else args.seed)
args.data_seed = _DATA_SEED
_DATA_FILE = args.save + '.data'
_DATA_SKIP = {}
if _start_step:
    _DATA_SKIP = {n: int(k) + args.data_margin for n, k in _start_exs_by.items()}
    try:
        _dr = json.load(open(_DATA_FILE))
        if _dr.get('seed') == _DATA_SEED:
            for n, k in _dr.get('drawn', {}).items():
                _DATA_SKIP[n] = max(_DATA_SKIP.get(n, 0), int(k))
    except (OSError, ValueError):
        pass
_DATA_DRAWN = dict(_DATA_SKIP)          # documents read so far in the order, per corpus (written to _DATA_FILE)
print(f'data seed {_DATA_SEED}' + (f', skipping the documents already read: {_DATA_SKIP}' if _DATA_SKIP else ''),
      flush=True)


def _make_iter(ds, streaming, seed, shuffle=True, skip=0):
    """The corpus in its order for seed, the first skip documents left out."""
    split = ds['train']
    n = getattr(split, 'num_rows', None)
    if skip and n:                     # a skip past the end: the later passes (seed + pass) of a resumed run
        seed, skip = seed + skip // n, skip % n
    if (skip and n and not streaming and
            (not shuffle or args.full_shuffle or (getattr(split, 'dataset_size', None) or 1 << 31) <= 1 << 30)):
        perm = split.shuffle(seed=seed, keep_in_memory=True) if shuffle else split
        return iter(perm.select(range(skip, n)))
    if skip:
        return itertools.islice(_make_iter(ds, streaming, seed, shuffle), skip, None)
    if not shuffle:
        return iter(split)
    if streaming:
        return iter(split.shuffle(buffer_size=10000, seed=seed))
    if args.full_shuffle or (getattr(split, 'dataset_size', None) or 1 << 31) <= 1 << 30:
        return iter(split.shuffle(seed=seed, keep_in_memory=True))   # a true permutation (small, or --full_shuffle)
    # large and on disk: never Dataset.shuffle() (random access across the arrow file reads
    # ~400x the data); read shards sequentially through a shuffle buffer instead
    return iter(split.to_iterable_dataset(num_shards=64).shuffle(buffer_size=10000, seed=seed))


_PIECE_SEP = '\x1e'          # a row of consecutive pieces of one document (tools/babylm_prep.py --seq)


def clip_text(text):
    """A document or caption as (input, target) pairs over [_NULL] tokens; a row of pieces
    joined by _PIECE_SEP as each piece's pairs back to back (a <NUL> opens every piece)."""
    if _PIECE_SEP in text:
        return [st for piece in text.split(_PIECE_SEP) for st in clip_text(piece)]
    full = [_NULL] + _tokenizer.encode(text)
    return [(full[i], full[i + 1]) for i in range(len(full) - 1)]


def _id_heldout(key):
    """Image corpora: the held-out 1/_HOLDOUT_MOD, by a hash of the example id."""
    return zlib.crc32(key.encode('utf-8', 'ignore')) % _HOLDOUT_MOD == 0


def _decode_image(row):
    from PIL import Image, PngImagePlugin
    # Some PNGs carry metadata chunks over Pillow's 1 MB decompression cap (ValueError
    # "Decompressed data too large"); the text is ignored, so allow it rather than drop the image.
    PngImagePlugin.MAX_TEXT_CHUNK = 64 << 20
    im = row['image']                    # encoded bytes (or an HF image struct)
    return _prep_image(Image.open(io.BytesIO(im['bytes'] if isinstance(im, dict) else im)))


class _ImageSource:
    """Random training rows of a local image-caption corpus. Each source shard holds only a
    few classes, so whole row groups of random files are poured into a pool of rows and
    rows are drawn from the pool at random: at any time the draws mix ~POOL/100 shards."""
    POOL = 4000

    def __init__(self, name, seed):
        import pyarrow.parquet as pq
        self.pq, cfg = pq, _IMAGE_DATASETS[name]
        self.files = sorted(glob.glob(os.path.join(cfg['dir'], '*.parquet')))
        if not self.files:
            raise SystemExit(f'{name}: no parquet files in {cfg["dir"]} (see tools/img_prep.py)')
        self.cfg, self.rng = cfg, random.Random(seed)
        self.pool, self.lock = [], threading.Lock()
        print(f'{name}: {len(self.files)} local parquet files in {cfg["dir"]}', flush=True)

    def _fill(self):
        with self.lock:
            f = self.rng.choice(self.files)
        pf = self.pq.ParquetFile(f)
        with self.lock:
            g = self.rng.randrange(pf.metadata.num_row_groups)
        rows = pf.read_row_group(g, columns=['image', 'id', 'class',
                                             *_caption_cols(self.cfg)]).to_pylist()
        rows = [r for r in rows if not _id_heldout(r['id'])]
        with self.lock:
            self.pool.extend(rows)

    def next(self):
        """-> (caption, image row)."""
        while True:
            with self.lock:
                if len(self.pool) >= self.POOL:
                    i = self.rng.randrange(len(self.pool))
                    row, self.pool[i] = self.pool[i], self.pool[-1]
                    self.pool.pop()
                    return _caption_of(row, self.cfg), row
            self._fill()


def _video_files(name, split='train'):
    cfg = _VIDEO_DATASETS[name]
    pat = cfg[split] if split == 'train' or cfg.get(split) else cfg['train']
    return sorted(glob.glob(os.path.join(cfg['dir'], pat)))


_VID_COLS = ['id', 'category', 'duration', 'fps', 'frames', 'codes', 'n_codes', 'events']


_sidecar_idx = {}            # sidecar parquet -> (row-group bounds, {id: row})
_sidecar_lock = threading.Lock()


def _sidecar_path(corpus, feat_file):
    d = _AUD_SIDECAR.get(corpus)
    return os.path.join(d, os.path.basename(feat_file)) if d else None


_vcap_cache = collections.OrderedDict()   # --fifo3: sidecar parquet -> {id: (t, cap)}


def _vcap_path(corpus, feat_file):
    d = _VCAP_SIDECAR.get(corpus)
    return os.path.join(d, os.path.basename(feat_file)) if d else None


def _row_vcap(corpus, feat_file, vid):
    """--fifo3: a video's visual captions ([times], [captions]) from the sidecar corpus
    (tools/vcap_prep.py); None if its shard is not there (yet) or lacks the id. Whole shards are
    cached (small: text only), the 64 most recent."""
    import pyarrow.parquet as pq
    path = _vcap_path(corpus, feat_file)
    if not path or not os.path.exists(path):
        return None
    with _sidecar_lock:
        d = _vcap_cache.get(path)
        if d is not None:
            _vcap_cache.move_to_end(path)
    if d is None:
        d = {r['id']: (r['t'], r['cap']) for r in pq.read_table(path).to_pylist()}
        with _sidecar_lock:
            _vcap_cache[path] = d
            while len(_vcap_cache) > 64:
                _vcap_cache.popitem(last=False)
    return d.get(vid)


_align_cache = collections.OrderedDict()  # --speech_align: sidecar parquet -> {id: (s, we, score)}


def _align_path(corpus, feat_file):
    d = _ALIGN_SIDECAR.get(corpus)
    return os.path.join(d, os.path.basename(feat_file)) if d else None


def _row_align(corpus, feat_file, vid):
    """--speech_align: a video's word timings (say-event starts, per event its word ends,
    per event its score) from the sidecar corpus (tools/align_prep.py); None if its shard is not
    there (yet) or lacks the id. Whole shards are cached, the 64 most recent."""
    import pyarrow.parquet as pq
    path = _align_path(corpus, feat_file)
    if not path or not os.path.exists(path):
        return None
    with _sidecar_lock:
        d = _align_cache.get(path)
        if d is not None:
            _align_cache.move_to_end(path)
    if d is None:
        d = {r['id']: (r['s'], r['we'], r['score'])
             for r in pq.read_table(path, columns=['id', 's', 'we', 'score']).to_pylist()}
        with _sidecar_lock:
            _align_cache[path] = d
            while len(_align_cache) > 64:
                _align_cache.popitem(last=False)
    return d.get(vid)


def _row_wav(corpus, feat_file, vid):
    """--audio_encoder quartznet: a video's clean soundtrack, int16 [n] at 16 kHz, from the
    sidecar corpus (tools/audio_prep.py); None if its shard is not there (yet) or lacks the id."""
    import pyarrow.parquet as pq
    import soundfile as sf
    path = _sidecar_path(corpus, feat_file)
    if not path or not os.path.exists(path):
        return None
    with _sidecar_lock:
        idx = _sidecar_idx.get(path)
    pf = pq.ParquetFile(path)
    if idx is None:
        ids = pf.read(columns=['id']).column('id').to_pylist()
        idx = (np.cumsum([0] + [pf.metadata.row_group(g).num_rows
                                for g in range(pf.metadata.num_row_groups)]),
               {v: k for k, v in enumerate(ids)})
        with _sidecar_lock:
            _sidecar_idx[path] = idx
    bounds, at = idx
    k = at.get(vid)
    if k is None:
        return None
    g = int(np.searchsorted(bounds, k, side='right')) - 1
    flac = pf.read_row_group(g, columns=['flac']).column('flac')[int(k - bounds[g])].as_py()
    if not flac:
        return np.zeros(0, np.int16)
    return sf.read(io.BytesIO(flac), dtype='int16')[0]


def _video_events(row):
    """A video row's events [[start, end, kind, text]] that have text, in time order."""
    return [e for e in json.loads(row['events']) if e[3].strip()]


def _event_tokens(ev):
    """One token list per event: its line of text (speech in double quotes) and a newline."""
    return [_tokenizer.encode((f'"{t}"' if k == 'say' else t) + '\n') for _, _, k, t in ev]


def _timed_tokens(ev, toks, k0=0, maxtok=1 << 30, maxspan=math.inf):
    """(ids, media times) of events ev[k0:] as whole events, at most maxtok tokens and
    maxspan seconds (see _video_example for where each token is placed)."""
    ids, times, last = [], [], 0.0
    for (s, e, kind, _), tk in zip(ev[k0:], toks[k0:]):
        if ids and (len(ids) + len(tk) > maxtok or max(e, s) - ev[k0][0] > maxspan):
            break
        for m in range(len(tk)):
            last = max(last, s + (e - s) * (m + 1) / len(tk) if kind == 'say' else s)
            ids.append(tk[m])
            times.append(last)
    return ids[:maxtok], times[:maxtok]


def _clocked_example(row, rng=None, maxspan=_VID_MAXSPAN):
    """--clock_hz R: a video row -> (text, media) with one step per tick of 1/R s over a window
    of at most maxspan seconds (the whole video, or from a random event's start with rng).
    Caption tokens are scheduled as in _video_example (speech where just heard, an activity
    line at its start) and wait in a FIFO for the first free tick at or after that time; an
    activity line that would start more than --max_lag s late is dropped. Every other tick's
    target is <NUL>. Step k's input is the previous target (_PAD after a <NUL>, the _NULL
    blink at k = 0) and it sees the frame on screen and the Mimi frames heard at t0 + k/R."""
    R, frames = args.clock_hz, row['frames']
    if not frames:
        return None
    fps = float(row['fps'])
    codes = np.frombuffer(row['codes'], dtype='<i2').reshape(32, -1)
    ev = _video_events(row)
    dur = float(row.get('duration') or 0) or len(frames) / fps
    ta = 0.0
    if rng is not None and dur > maxspan and ev:
        ta = max(0.0, min(ev[rng.randrange(len(ev))][0], dur - maxspan))
    tb = min(dur, ta + maxspan)
    n = int((tb - ta) * R)
    if n < 2:
        return None
    tgt, nxt, dropped = [_SIL] * n, 0, 0
    kind = [0] * n                           # per tick: 0 silent, 1 speech, 2 activity line
    for (s, e, kd, _), tk in zip(ev, _event_tokens(ev)):
        if not ta <= s < tb:
            continue
        if kd != 'say' and ta + nxt / R - s > args.max_lag:
            dropped += len(tk)
            continue
        for m in range(len(tk)):
            t = s + (e - s) * (m + 1) / len(tk) + args.speech_delay if kd == 'say' else s
            k = max(math.ceil((t - ta) * R - 1e-9), nxt)
            if k >= n:
                break
            tgt[k], nxt = tk[m], k + 1
            kind[k] = 1 if kd == 'say' else 2
    ids = [y for y in tgt if y != _SIL]
    if not ids:
        return None
    V = min(args.vision_hz or fps, fps)      # picture refresh: held between refreshes
    fabs = [min(len(frames) - 1, int(math.floor((ta + k / R) * V + 1e-9) / V * fps + 1e-9))
            for k in range(n)]
    A = args.audio_hz                        # --audio_hz: sound refresh, held in between
    aabs = [min(codes.shape[1], _cells_heard(math.floor((ta + k / R) * A + 1e-9) / A if A
                                             else ta + k / R)) for k in range(n)]
    f0, a0 = fabs[0], max(0, int(aabs[0]) - 64)
    xs = [_NULL] + [_PAD if y == _SIL else y for y in tgt[:-1]]
    text = _tokenizer.decode(ids)
    media = dict(jpegs=frames[f0:max(fabs) + 1], codes=np.ascontiguousarray(codes[:, a0:int(max(aabs))]),
                 wav=_qn_buffer(row['wav'], a0, max(aabs)) if row.get('wav') is not None else None,
                 off=rng.random() if rng is not None else 0.5,     # crop offset, per example
                 fi=[f - f0 for f in fabs], ai=[a - a0 for a in aabs], fps=fps,
                 t0=ta, t1=tb, text=text, n=n, f0=f0, a0=a0, clock=R, dropped=dropped, kind=kind,
                 name=f'{row["id"]}  {row.get("category") or ""}'.strip(),
                 steps=list(zip(xs, tgt)))
    return text, media


def _vcap_lines(vcap):
    """--fifo3: a video's visual captions (times, captions) -> [(t, caption)] without the
    near-repeats (word Jaccard over _VCAP_SAME with one of the last 3 kept)."""
    out, last = [], []
    for t, c in zip(*(vcap or ([], []))):
        w = set(c.lower().split())
        if not w or any(len(w & q) / len(w | q) > _VCAP_SAME for q in last):
            continue
        out.append((float(t), c.strip()))
        last = (last + [w])[-3:]
    return out


def _word_timed_tokens(text, ends):
    """--speech_align: a speech line's tokens ('"text"' and a newline) and the media time each
    is heard by: the aligned end of the word holding its last character (the opening quote:
    the first word's; the closing quote and newline: the last word's). (None, None) if the
    words do not match the alignment."""
    wb = [m.end() for m in re.finditer(r'\S+', text)]    # end offset of each word in text
    if len(wb) != len(ends) or not wb:
        return None, None
    enc = _tokenizer.tok(f'"{text}"\n', return_offsets_mapping=True, add_special_tokens=False)
    times = [ends[min(bisect.bisect_right(wb, min(max(b - 2, 0), len(text) - 1)), len(wb) - 1)]
             for _, b in enc['offset_mapping']]
    return enc['input_ids'], times


def _clocked3_example(row, rng=None, maxspan=_VID_MAXSPAN):
    """--fifo3: a video row -> (text, media) with one step per tick of 1/R s, as
    _clocked_example, but every tick has a target for each of the three streams, each from its
    own FIFO: voice the speech transcript (each token due where just heard, plus
    --speech_delay), image the visual captions (row['vcap'], each line due at its frame), text
    the activity lines (each due at its start); a line that would start more than --max_lag s
    late is dropped. A stream with nothing due targets <NUL>. Step k's input per stream is that
    stream's previous target (_PAD after a <NUL>; the _NULL blink at k = 0) -- always the
    dataset's, never the model's. steps: [((x_text, x_voice, x_image), (y_text, y_voice,
    y_image))] per tick."""
    R, frames = args.clock_hz, row['frames']
    if not frames:
        return None
    fps = float(row['fps'])
    codes = np.frombuffer(row['codes'], dtype='<i2').reshape(32, -1)
    ev = _video_events(row)
    caps = _vcap_lines(row.get('vcap'))
    dur = float(row.get('duration') or 0) or len(frames) / fps
    starts = [e[0] for e in ev] + [t for t, _ in caps]
    ta = 0.0
    if rng is not None and dur > maxspan and starts:
        ta = max(0.0, min(rng.choice(starts), dur - maxspan))
    tb = min(dur, ta + maxspan)
    n = int((tb - ta) * R)
    if n < 2:
        return None
    wend = [None] * len(ev)                  # --speech_align: per say event (word ends, score)
    if args.speech_align:
        a_s, a_we, a_sc = row['align']
        si = [i for i, x in enumerate(ev) if x[2] == 'say']
        if len(si) != len(a_s) or any(abs(ev[i][0] - x) > 1e-3 for i, x in zip(si, a_s)):
            return None                      # aligned to other events: not this row's
        for i, we, sc in zip(si, a_we, a_sc):
            wend[i] = (we, sc)
    # (stream, start, end, is speech, text, event) lines; stream 0 text, 1 voice, 2 image
    lines = [(1 if kd == 'say' else 0, s, e, kd == 'say', f'"{t}"' if kd == 'say' else t, i)
             for i, (s, e, kd, t) in enumerate(ev)] + [(2, t, t, False, c, None) for t, c in caps]
    lines.sort(key=lambda x: (x[1], x[0]))
    tgt = [[_SIL] * n for _ in range(3)]
    nxt, dropped = [0, 0, 0], 0
    for st, s, e, say, txt, i in lines:
        if not ta <= s < tb:
            continue
        tt = None
        if say and args.speech_align:
            we, sc = wend[i]
            if not sc >= args.align_min:     # a failed (NaN) or doubtful alignment
                return None
            tk, tt = _word_timed_tokens(txt[1:-1], we)
            if tk is None:
                return None
        else:
            tk = _tokenizer.encode(txt + '\n')
        if not say and ta + nxt[st] / R - s > args.max_lag:
            dropped += len(tk)
            continue
        for m in range(len(tk)):
            t = (tt[m] if tt else s + (e - s) * (m + 1) / len(tk)) + args.speech_delay if say \
                else s
            k = max(math.ceil((t - ta) * R - 1e-9), nxt[st])
            if k >= n:
                break
            tgt[st][k], nxt[st] = tk[m], k + 1
    ids = [[y for y in tg if y != _SIL] for tg in tgt]
    if not any(ids):
        return None
    V = min(args.vision_hz or fps, fps)
    fabs = [min(len(frames) - 1, int(math.floor((ta + k / R) * V + 1e-9) / V * fps + 1e-9))
            for k in range(n)]
    A = args.audio_hz
    aabs = [min(codes.shape[1], _cells_heard(math.floor((ta + k / R) * A + 1e-9) / A if A
                                             else ta + k / R)) for k in range(n)]
    f0, a0 = fabs[0], max(0, int(aabs[0]) - 64)
    xs = [tuple(_NULL for _ in range(3))] + \
        [tuple(_PAD if tgt[st][k] == _SIL else tgt[st][k] for st in range(3)) for k in range(n - 1)]
    ys = [tuple(tgt[st][k] for st in range(3)) for k in range(n)]
    text = '\n'.join(f'{lab}: ' + _tokenizer.decode(i).replace('\n', ' / ')
                      for lab, i in zip(('think', 'hear', 'see'), ids))
    media = dict(jpegs=frames[f0:max(fabs) + 1], codes=np.ascontiguousarray(codes[:, a0:int(max(aabs))]),
                 wav=_qn_buffer(row['wav'], a0, max(aabs)) if row.get('wav') is not None else None,
                 off=rng.random() if rng is not None else 0.5,
                 fi=[f - f0 for f in fabs], ai=[a - a0 for a in aabs], fps=fps,
                 t0=ta, t1=tb, text=text, n=n, f0=f0, a0=a0, clock=R, dropped=dropped,
                 name=f'{row["id"]}  {row.get("category") or ""}'.strip(),
                 steps=list(zip(xs, ys)))
    return text, media


def _ntok(steps):
    """Caption / text targets in an example's steps (every stream's, --fifo3)."""
    return sum(sum(v != _SIL for v in y) if isinstance(y, tuple) else y != _SIL
               for _, y in steps)


def _loss_den(wt, y):
    """The clocked loss's denominator: the summed target weight, or (--loss_norm words) the
    number of word targets."""
    if args.loss_norm == 'words':
        return ((y != _NUL_ID) & (y != -100)).sum().clamp(min=1)
    return wt.sum()


def _as3(x, y):
    """--fifo3: a one-stream text / image row's (x, y) -> the three streams' (as _stream_xy):
    the word is the text stream's, voice and image read _PAD and target <NUL>."""
    if isinstance(y, tuple):
        return x, y
    return ((x, x, x) if x == _NULL else (x, _PAD, _PAD)), (y, _NUL_ID, _NUL_ID)


def _video_example(row, rng=None, maxtok=_VID_MAXTOK, maxspan=_VID_MAXSPAN):
    """A video row -> (text, steps, media) for one token-clocked example. Events become lines
    of text in time order (speech segments in double quotes); a video longer than maxtok
    tokens or maxspan seconds is cut to a window of whole events starting at a random event
    (rng) or at the first (rng None). Each caption token is placed in media time, never moving
    backwards: an activity line is a headline, all of it at the event's start (activities span
    the speech heard during them -- spreading one over its span pushed that speech tens of
    seconds late); a speech token at the point in its segment where it has just been heard
    (evenly by token). Step i -- the one that PREDICTS token i --
    sees the frame on screen and the Mimi frames heard by that time. media: the window's JPEG
    frames and codes plus, per step, fi (frame index into them) and ai (Mimi frames heard,
    relative to the codes kept)."""
    if args.clock_hz:
        return (_clocked3_example if args.fifo3 else _clocked_example)(row, rng, maxspan)
    ev = _video_events(row)
    if not ev:
        return None
    toks = _event_tokens(ev)
    k0 = rng.randrange(len(ev)) if rng is not None and (
        sum(map(len, toks)) > maxtok or ev[-1][1] - ev[0][0] > maxspan) else 0
    ids, times = _timed_tokens(ev, toks, k0, maxtok, maxspan)
    fps, frames = float(row['fps']), row['frames']
    codes = np.frombuffer(row['codes'], dtype='<i2').reshape(32, -1)
    if not frames:
        return None
    fabs = [min(len(frames) - 1, int(t * fps)) for t in times]
    aabs = [min(codes.shape[1], int(t * _AUD_RATE)) for t in times]
    f0, a0 = fabs[0], max(0, aabs[0] - 64)
    a1 = max(aabs) if aabs else 0
    text = _tokenizer.decode(ids)
    full = [_NULL] + ids
    media = dict(jpegs=frames[f0:max(fabs) + 1], codes=np.ascontiguousarray(codes[:, a0:a1]),
                 wav=_qn_buffer(row['wav'], a0, a1) if row.get('wav') is not None else None,
                 off=rng.random() if rng is not None else 0.5,     # crop offset, per example
                 fi=[f - f0 for f in fabs], ai=[a - a0 for a in aabs], fps=fps,
                 t0=times[0], t1=times[-1], text=text, n=len(ids), f0=f0, a0=a0,
                 name=f'{row["id"]}  {row.get("category") or ""}'.strip(),
                 steps=[(full[i], full[i + 1]) for i in range(len(ids))])
    return text, media


class _VideoSource(_ImageSource):
    """Random training videos of a local video corpus, drawn from a small pool of whole row
    groups of random files (rows hold every frame of a video, so the pool is kept small). The
    file list is re-read every RESCAN seconds, so shards still being written by
    tools/video_prep.py join the draw as they land."""
    POOL = 48
    RESCAN = 600

    def __init__(self, name, seed):
        import pyarrow.parquet as pq
        self.pq, self.name, self.cfg = pq, name, _VIDEO_DATASETS[name]
        self.files = _video_files(name)
        if not self.files:
            raise SystemExit(f'{name}: no parquet files in {self.cfg["dir"]} (see tools/video_prep.py)')
        self.rng, self.pool, self.lock = random.Random(seed), [], threading.Lock()
        self.held = self.cfg.get('eval') is None          # id-hash held-out split
        self.scanned = time.time()
        print(f'{name}: {len(self.files)} local parquet files in {self.cfg["dir"]}', flush=True)

    def _fill(self):
        with self.lock:
            if time.time() - self.scanned > self.RESCAN:
                self.scanned, n = time.time(), len(self.files)
                self.files = _video_files(self.name) or self.files
                if len(self.files) != n:
                    print(f'{self.name}: {len(self.files)} local parquet files', flush=True)
            files = self.files
            if args.fifo3:                             # only shards with visual captions
                files = [f for f in files if os.path.exists(_vcap_path(self.name, f) or '')]
                if not files:
                    raise SystemExit(f'{self.name}: no visual captions in '
                                     f'{_VCAP_SIDECAR.get(self.name)} (see tools/vcap_prep.py)')
            if args.speech_align:                      # only shards with word timings
                files = [f for f in files if os.path.exists(_align_path(self.name, f) or '')]
                if not files:
                    raise SystemExit(f'{self.name}: no word timings in '
                                     f'{_ALIGN_SIDECAR.get(self.name)} (see tools/align_prep.py)')
            if args.audio_encoder in _WAV_ENCODERS:      # only shards whose sound is there
                files = [f for f in files if os.path.exists(_sidecar_path(self.name, f) or '')]
                if not files:
                    raise SystemExit(f'{self.name}: no sidecar sound in '
                                     f'{_AUD_SIDECAR.get(self.name)} (see tools/audio_prep.py)')
            f = self.rng.choice(files)
        pf = self.pq.ParquetFile(f)
        if not pf.metadata.num_row_groups:
            return
        with self.lock:
            g = self.rng.randrange(pf.metadata.num_row_groups)
        rows = pf.read_row_group(g, columns=_VID_COLS).to_pylist()
        rows = [dict(r, _file=f) for r in rows if not (self.held and _id_heldout(r['id']))]
        with self.lock:
            self.pool.extend(rows)

    def next(self):
        """-> a video row (--audio_encoder quartznet: with its clean sound, 'wav')."""
        while True:
            row = None
            with self.lock:
                if len(self.pool) >= self.POOL:
                    i = self.rng.randrange(len(self.pool))
                    row, self.pool[i] = self.pool[i], self.pool[-1]
                    self.pool.pop()
            if row is None:
                self._fill()
                continue
            if args.fifo3:                              # read only now: the pool stays small
                row['vcap'] = _row_vcap(self.name, row['_file'], row['id'])
                if row['vcap'] is None:
                    continue
            if args.speech_align:
                row['align'] = _row_align(self.name, row['_file'], row['id'])
                if row['align'] is None:
                    continue
            if args.audio_encoder in _WAV_ENCODERS:
                row['wav'] = _row_wav(self.name, row['_file'], row['id'])
                if row['wav'] is None:
                    continue
            return row


# Worker -> training-loop tallies, per corpus: documents/tokens since the last TEXT line, the
# latest document (TXT lines) and epochs; plus the first text documents (GENSCORE anchors).
_text_lock = threading.Lock()
_text_stats = {n: {'examples': 0, 'tokens': 0, 'sample': ''} for n, _ in _MIX}
_anchors = []
_epoch = {n: 1 for n, _ in _MIX}


def _text_tally(name, n_tokens, sample):
    with _text_lock:
        st = _text_stats[name]
        st['examples'] += 1
        st['tokens'] += n_tokens
        st['sample'] = sample
        if name not in _MEDIA_DATASETS and len(_anchors) < 24:
            _anchors.append(sample)


def _text_drain():
    """-> {corpus: (examples, tokens)} since the last call."""
    with _text_lock:
        out = {n: (st['examples'], st['tokens']) for n, st in _text_stats.items()}
        for st in _text_stats.values():
            st['examples'] = st['tokens'] = 0
    return out


def _sample_window(text, n=240):
    """A random window of a document (its opening would repeat on long documents)."""
    if len(text) <= n:
        return text
    i = random.randrange(0, len(text) - n)
    return ('...' + text[i:i + n]) if i else text[:n]


class _Slot:
    """One batch row: the document it is currently reading (and a video's media)."""
    __slots__ = ['steps', 'pos', 'media', 'shown']

    def __init__(self):
        self.steps, self.pos, self.media, self.shown = [], 0, None, -1

    def load(self, steps, media=None):
        self.steps, self.pos, self.media, self.shown = steps, 0, media, -1


def worker(stop, q, datasets):
    """Per corpus, builder threads turn documents (and images) into clips on that corpus's
    queue; this loop advances every slot one token per step and puts (x_list, y_list,
    start_flags, new_images, media) on q. Slots are assigned to corpora in _MIX order;
    new_images lists (row, (uint8 image, name)) for image rows and (row, media dict) for video
    rows that started a new example this step; media = (per video row in _VIDEO_ROWS order the
    (frame, heard) indices of _video_example, [(video row index, uint8 [3, 224, 224] crop)]
    for the video rows whose frame on screen changed -- decoded here, off the GPU)."""
    clip_qs = {}

    def text_builder(name, ds, cq):
        it, lock = [_make_iter(ds, args.streaming, _DATA_SEED, args.shuffle, _DATA_SKIP.get(name, 0))], threading.Lock()

        def next_example():
            with lock:
                _DATA_DRAWN[name] = _DATA_DRAWN.get(name, 0) + 1   # how far the run has read (survives a NaN)
                try:
                    with open(_DATA_FILE + '.tmp', 'w') as f:
                        json.dump(dict(seed=_DATA_SEED, drawn=_DATA_DRAWN), f)
                    os.replace(_DATA_FILE + '.tmp', _DATA_FILE)
                except OSError:
                    pass
                try:
                    return next(it[0])
                except StopIteration:
                    _epoch[name] += 1
                    print(f'EPOCH {name} -> {_epoch[name]} (reshuffle seed '
                          f'{_DATA_SEED + _epoch[name]})', flush=True)
                    it[0] = _make_iter(ds, args.streaming, _DATA_SEED + _epoch[name], args.shuffle)
                    return next(it[0])

        def build():
            text = _corpus_text(name, next_example())
            if not text or (name in _HASH_HOLDOUT and _is_heldout(text)):
                return None
            return text, None
        return build

    def image_builder(name, cq):
        src = _ImageSource(name, args.seed)

        def build():
            text, row = src.next()
            name = f'{(row.get("class") or "").split(",")[0]}  ({row["id"]})'
            return (text, (_decode_image(row), name)) if text else None
        return build

    def video_builder(name, cq):
        src = _VideoSource(name, args.seed)
        rng = random.Random(args.seed + 7)

        def build():
            return _video_example(src.next(), rng)
        return build

    def run(name, build, cq):
        while not stop.is_set():
            try:
                got = build()
            except Exception as e:
                print(f'builder {name}: {e!r}')
                continue
            if got is None:
                continue
            vid = isinstance(got[1], dict)
            steps = got[1]['steps'] if vid else clip_text(got[0])
            _text_tally(name, len(steps), got[0])
            while not stop.is_set():
                try:
                    cq.put((steps, got[1]), timeout=0.5)
                    break
                except queue.Full:
                    pass

    for name in dict.fromkeys(n for n, _ in _MIX):
        cq = clip_qs[name] = queue.Queue(maxsize=2 * max(1, args.workers))
        build = (image_builder(name, cq) if name in _IMAGE_DATASETS
                 else video_builder(name, cq) if name in _VIDEO_DATASETS
                 else text_builder(name, datasets[name], cq))
        for _ in range(max(1, args.workers)):
            threading.Thread(target=run, args=(name, build, cq), daemon=True).start()

    global _ROW_SLOTS
    names = [n for n, k in _MIX for _ in range(k)]
    slots = _ROW_SLOTS = [_Slot() for _ in names]
    stagger = random.Random(args.seed)
    while not stop.is_set():
        new_imgs = []
        for r, slot in enumerate(slots):
            while slot.pos >= len(slot.steps):
                try:
                    steps, img = clip_qs[names[r]].get(timeout=0.5)
                except queue.Empty:
                    if stop.is_set():
                        return
                    continue
                first = not slot.steps
                slot.load(steps, img if isinstance(img, dict) else None)
                if first and len(steps) > 1:
                    # Stagger: rows that all start together (step 0, a resume) all read <NUL> on
                    # a zero state -- identical inputs (<NUL> blanks the image too), so
                    # BatchNorm divides by a zero variance and the first update explodes (v402: grad 4e9, never recovered).
                    slot.pos = stagger.randrange(len(steps))
                if img is not None:
                    new_imgs.append((r, img))
        # an example starts at a clip's first step, or at a later piece's <NUL> (--seq rows)
        flags = [slot.pos == 0 or (slot.media is None and slot.steps[slot.pos][0] == _NULL) for slot in slots]
        xy = [slot.steps[slot.pos] for slot in slots]
        idx, shown = [], []
        for j, r in enumerate(_VIDEO_ROWS):
            sl = slots[r]
            f = sl.media['fi'][sl.pos]
            kd = sl.media.get('kind')        # --streams 3: the tick kinds of this step's target and input
            idx.append((f, sl.media['ai'][sl.pos], kd[sl.pos] if kd else 0,
                        kd[sl.pos - 1] if kd and sl.pos else 0))
            if f != sl.shown:
                sl.shown = f
                shown.append((j, _crop224(_decode_jpegs([sl.media['jpegs'][f]])[0], sl.media['off'])))
        for slot in slots:
            slot.pos += 1
        if args.fifo3:                       # every row as the three streams' (x, y)
            xy = [_as3(x, y) for x, y in xy]
        q.put(([x for x, _ in xy], [y for _, y in xy], flags, new_imgs, (idx, shown)))


hf_datasets, _ROW_SLOTS = {}, []
if not _ONESHOT:
    print('loading datasets...')
    _t_data = time.time()
    for name in dict.fromkeys(n for n, _ in _MIX):
        if name not in _MEDIA_DATASETS:
            hf_datasets[name] = _load_corpus(name, args.streaming, args.shards)
    _t_data = time.time() - _t_data
    print('datasets ready')


def _corpus_size(name):
    """Training examples in one pass over a corpus, for the STEP ep_ columns; None if unknown
    (streaming). An image corpus is counted as its file count times the rows of its first file
    (tools/img_prep.py writes the same number per file -- reading every footer takes minutes),
    less the held-out 1/_HOLDOUT_MOD."""
    if name in _VIDEO_DATASETS:
        import pyarrow.parquet as pq
        files = _video_files(name)
        return (sum(pq.ParquetFile(f).metadata.num_rows for f in files) or None) if files else None
    if name in _IMAGE_DATASETS:
        import pyarrow.parquet as pq
        files = sorted(glob.glob(os.path.join(_IMAGE_DATASETS[name]['dir'], '*.parquet')))
        if not files:
            return None
        return len(files) * pq.ParquetFile(files[0]).metadata.num_rows * (1 - 1 / _HOLDOUT_MOD)
    try:
        return len(hf_datasets[name]['train']) or None
    except (KeyError, TypeError):
        return None

# ── build / load the model ────────────────────────────────────────────────────

model = VLAModel(S=args.context, n_hidden=args.n_hidden, c_context=args.c_context,
                 depth=args.depth, kernel=args.kernel, tokenizer=args.tokenizer, word_vocab=args.word_vocab,
                 word_unk=args.word_unk, word_lower=args.word_lower, word_numbers=args.word_numbers, word_digits=args.word_digits, byte_onehot=args.byte_onehot,
                 windows=[float(w) for w in str(args.ctx_ema).split(',') if w.strip()],
                 read_norm=args.ctx_read_norm,
                 dec_kernels=[int(k) for k in str(args.dec_tree_kernels).split(',') if k.strip()],
                 dec_relu=args.dec_relu, dec_bn=args.dec_bn, dec_pool=args.dec_pool,
                 dec_width=args.dec_width, bn_momentum=args.bn_momentum, init=args.init,
                 image_encoder=args.image_encoder, audio_encoder=args.audio_encoder,
                 nul_head=not args.inner_voice and (
                     bool(args.clock_hz) or (_loaded_ckpt is not None and
                                             'text_dec.nul.weight' in _loaded_ckpt['state_dict'])),
                 streams=args.streams, text_nul=args.fifo3,
                 surprise=_surprise, linout_kernel=args.linout_kernel,
                 learn_win=args.learn_win,
                 learn_regs=[int(k) for k in str(args.learn_regs or '').split(',') if k.strip()],
                 lmu=args.lmu, attn=args.attn, attn_ch=args.attn_ch, attn_heads=args.attn_heads,
                 attn_dim=args.attn_dim, attn_age=args.attn_age, read_rmsnorm=args.read_rmsnorm,
                 layers=args.layers, write_gate=args.write_gate,
                 convdelta=args.convdelta, cd_heads=args.cd_heads, cd_dim=args.cd_dim, cd_taps=args.cd_taps,
                 grid_hist=args.grid_hist, grid_spiral=args.grid_spiral, grid_rings=args.grid_rings, cd_convs=args.cd_convs, cd_fw=args.cd_fw, cd_fw_chunk=args.cd_fw_chunk,
                 cd_fw_kernel=args.cd_fw_kernel, cd_fw_dk=args.cd_fw_dk, cd_neg=args.cd_neg, cd_band=args.cd_band, cd_gamma=args.cd_gamma,
                 cd_stem=args.cd_stem, cd_delta_first=args.cd_delta_first,
                 grid_conv1d=args.grid_conv1d, cd_recur=args.cd_recur, cd_no_res=args.cd_no_res, cd_no_cat=args.cd_no_cat, cd_no_gp=args.cd_no_gp, cd_mem_res=args.cd_mem_res, cd_mix_out=args.cd_mix_out, cd_mix_ch=args.cd_mix_ch, cd_no_bn=args.cd_no_bn, cd_chunk=args.cd_chunk, cd_tau=args.cd_tau, cd_qkv_conv=args.cd_qkv_conv, cd_ceil=args.cd_ceil, cd_act=args.cd_act, cd_beta=args.cd_beta, cd_gate_z=args.cd_gate_z, cd_gate_sig=args.cd_gate_sig, cd_mem=args.cd_mem,
                 cd_vec=args.cd_vec,
                 up_windows=[float(w) for w in str(args.up_ema).split(',') if w.strip()] if args.up_ema else None)
_VOCAB_KEYS = ('tok_embed.weight', 'text_dec.lmhead.weight')


def _grow_rows(v, cur):
    """--word_vocab grown: the saved rows first, the new words' rows from cur (their fresh init)."""
    if v.shape == cur.shape or v.dim() != 2 or v.shape[1:] != cur.shape[1:] or v.shape[0] > cur.shape[0]:
        return v
    out = cur.detach().clone()
    out[:v.shape[0]] = v.to(out.device, out.dtype)
    return out


def _check_word_vocab(saved):
    """--tokenizer words, --word_vocab changed on a resume: the saved list must be the start of the new one (the
    same ids), e.g. aoa7w -> aoa10w (tools/word_vocab.py orders the words by age); its new words start fresh."""
    old_p = saved.get('word_vocab')
    if args.tokenizer != 'words' or not old_p or old_p == args.word_vocab:
        return
    old = WordTokenizer(old_p, numbers=bool(saved.get('word_numbers')))
    new = model.tok
    if old.clitics != new.clitics or old.numw != new.numw or new.words[:len(old.words)] != old.words:
        raise SystemExit(f'--word_vocab {args.word_vocab}: the checkpoint\'s {old_p} is not the start of it '
                         '(the token ids would change)')
    print(f'--word_vocab {args.word_vocab}: grown from {old_p}, {old.vocab_size:,} -> {new.vocab_size:,} tokens '
          f'(the {new.vocab_size - old.vocab_size:,} new words start fresh)', flush=True)


if _loaded_ckpt is not None:
    _sd = _upgrade_state_dict(_loaded_ckpt['state_dict'])
    _check_word_vocab(_loaded_ckpt['saved_args'])
    _sd = dict(_sd, **{k: _grow_rows(_sd[k], model.state_dict()[k]) for k in _VOCAB_KEYS if k in _sd})
    if model.cd is not None:     # --cd_taps fewer than saved: keep the time conv's first lags
        for _i, _b in enumerate(model.cd):
            _k = f'cd.{_i}.tconv'
            if _k in _sd and _sd[_k].shape[0] > _b.taps:
                if _i == 0:
                    print(f'--cd_taps {_b.taps}: ' + (f'the time conv keeps lags 0..{_b.taps - 1} of '
                          f'{_sd[_k].shape[0]} (the FIFO shrinks)' if _b.taps else
                          'the time conv and its FIFO are removed'), flush=True)
                _sd = dict(_sd, **{_k: _sd[_k][:_b.taps]}) if _b.taps else \
                    {k: v for k, v in _sd.items() if k != _k}
        if model.grid_hist and model.grid_a is None and 'grid_a' in _sd:
            print('--grid_spiral: the checkpoint\'s learned input map grid_a is dropped', flush=True)
            _sd = {k: v for k, v in _sd.items() if k != 'grid_a'}
        if not model.grid_hist and 'grid_a' in _sd:   # --grid_hist 0 on a history checkpoint
            print('--grid_hist 0: the checkpoint\'s input map grid_a is dropped (the token replicated)', flush=True)
            _sd = {k: v for k, v in _sd.items() if k != 'grid_a'}
        if model.cd[0].gz is None and any(re.match(r'cd\.\d+\.gz$', k) for k in _sd):
            print('no ladder (--no-cd_gamma or --cd_taps 1): the checkpoint\'s ladder c are dropped', flush=True)
            _sd = {k: v for k, v in _sd.items() if not re.match(r'cd\.\d+\.gz$', k)}
    if _aud_switch and not args.lm and 'ctx_cat.weight' in _sd:   # (--lm: no audio grid; --cd_no_cat: no columns)
        _sd = _switch_audio_state_dict(_sd, model, *_aud_switch)
    if model.streams == 3 and 'voc_dec.proj.weight' not in _sd:
        _sd = _widen_state_dict(_sd, model)
    if _lm_from is not None:
        _sd = _narrow_state_dict(_sd, model, _lm_from)
    missing, unexpected = model.load_state_dict(_sd, strict=False)
    if model.cd is not None:     # --convdelta above the checkpoint's: the new blocks start as the identity
        _cd_saved = len({k.split('.')[1] for k in _sd if re.match(r'cd\.\d+\.lam$', k)})
        if _cd_saved > len(model.cd):
            raise SystemExit(f'--convdelta {len(model.cd)}: the checkpoint has {_cd_saved} blocks (fewer is not supported)')
        _cd_grown = list(range(_cd_saved, len(model.cd)))
        if _cd_grown:
            if not model.cd[0].mem_res:
                raise SystemExit('--convdelta: growing a model needs the residual around the memory')
            with torch.no_grad():
                for _i in _cd_grown:   # the convs' last conv (the --cd_mix_out 1x1) and the read-out zero
                    _b = model.cd[_i]
                    _last = [m for m in _b.mix if isinstance(m, nn.Conv2d)][-1]
                    _last.weight.zero_()
                    _last.bias.zero_()
                    _b.out.weight.zero_()
                    _b.out.bias.zero_()
            print(f'--convdelta {len(model.cd)}: block(s) {", ".join(map(str, _cd_grown))} new (the checkpoint '
                  f'has {_cd_saved}), starting as the identity', flush=True)
            missing = [k for k in missing if not re.match(rf'cd\.({"|".join(map(str, _cd_grown))})\.', k)]
    _new_up = sorted({k.split('.')[1] for k in missing if k.startswith('up.')})
    if _new_up and not any(k.startswith(f'up.{i}.') for k in _sd for i in _new_up):
        print(f'--layers {args.layers}: layer(s) {", ".join(str(int(i) + 2) for i in _new_up)} new, '
              f'starting as the identity (linout zero)', flush=True)
        missing = [k for k in missing if not k.startswith('up.')]
    if 'wgate.weight' in missing and 'wgate.weight' not in _sd:
        print('--write_gate: the gate is new, writing at the fixed rates 1/W to start', flush=True)
        missing = [k for k in missing if not k.startswith('wgate.')]
    if 'win_theta' in missing:
        print(f'--learn_win: windows start at {model.windows}', flush=True)
    if any(re.match(r'cd\.\d+\.zgate\.', k) for k in missing) and not any('.zgate.' in k for k in _sd):
        print('--cd_gate_z: the gate\'s z channel is new, starting at zero (the windows unchanged)', flush=True)
        missing = [k for k in missing if not re.match(r'cd\.\d+\.zgate\.', k)]
        _new_names.append(r'cd\.\d+\.zgate\.(weight|bias)$')
    if any(re.match(r'cd\.\d+\.neg\.', k) for k in missing) and not any('.neg.' in k for k in _sd):
        print('--cd_neg: the beta extension is new, starting at zero (beta unchanged)', flush=True)
        missing = [k for k in missing if not re.match(r'cd\.\d+\.neg\.', k)]
    if any(re.match(r'cd\.\d+\.qc\.(weight|bias)$', k) for k in missing) and not any('.qc.' in k for k in _sd):
        print(f'--cd_qkv_conv {args.cd_qkv_conv}: the q, k, v conv is new, starting at zero (q, k, v unchanged)', flush=True)
        missing = [k for k in missing if not re.match(r'cd\.\d+\.qc\.(weight|bias)$', k)]
        _new_names.append(r'cd\.\d+\.qc\.(weight|bias)$')
    _dt_new = sorted({int(k.split('.')[2]) for k in missing if re.match(r'text_dec\.tree\.\d+\.', k)})
    if _dt_new and not any(k.startswith(f'text_dec.tree.{i}.') for k in _sd for i in _dt_new):
        # --dec_tree_kernels deeper than the checkpoint's: the new 3x3 tree convs start as factors of the
        # average pool they replace. The box polynomial 1 + z + .. + z^(P-1) is the product over
        # j = 1..(P-1)/2 of z^2 - 2cos(2 pi j / P) z + 1, so (P-1)/2 per-channel 3x3 convs (each the outer
        # product of one factor, normalized) make the P x P mean exactly. The tree is linear and its convs
        # shift-invariant, so these commute with the trained convs: the decoder's output is unchanged.
        _old_k = [int(k) for k in str(_loaded_ckpt['saved_args'].get('dec_tree_kernels', '3,3,3')).split(',') if k.strip()]
        _P = model.text_dec.S - sum(k - 1 for k in _old_k)
        _cv = [model.text_dec.tree[i] for i in _dt_new]
        if any(c.kernel_size != (3, 3) or c.in_channels != c.out_channels for c in _cv) or 2 * len(_cv) != _P - 1 \
                or sum(k - 1 for k in model.text_dec.kernels) != model.text_dec.S - 1:
            raise SystemExit(f'--dec_tree_kernels {args.dec_tree_kernels}: new tree convs {_dt_new} must be '
                             f'{(_P - 1) / 2:g} width-preserving 3x3s replacing the old {_P}x{_P} pool')
        with torch.no_grad():
            for j, _c in enumerate(_cv, 1):
                t = torch.tensor([1.0, -2 * math.cos(2 * math.pi * j / _P), 1.0])
                t = t / t.sum()
                _c.weight.zero_()
                _c.weight[torch.arange(_c.out_channels), torch.arange(_c.in_channels)] = torch.outer(t, t)
                _c.bias.zero_()
        print(f'--dec_tree_kernels {args.dec_tree_kernels}: tree conv(s) {", ".join(map(str, _dt_new))} new, '
              f'starting as exact factors of the old {_P}x{_P} average pool (output unchanged)', flush=True)
        missing = [k for k in missing if not re.match(rf'text_dec\.tree\.({"|".join(map(str, _dt_new))})\.', k)]
        _new_names.append(rf'text_dec\.tree\.({"|".join(map(str, _dt_new))})\.')
    if any(re.match(r'cd\.\d+\.gz$', k) for k in missing) and not any(k.endswith('.gz') for k in _sd):
        print('--cd_gamma: the ladder is new, starting as the FIFO (c = 0)', flush=True)
        missing = [k for k in missing if not re.match(r'cd\.\d+\.gz$', k)]
    if model.cd is not None and len(model.cd[0].mix) % 3:   # --cd_mix_out: the 1x1 after the convs
        _mo = [k for k in missing if re.match(rf'cd\.\d+\.mix\.{len(model.cd[0].mix) - 1}\.', k)]
        if _mo and not any(k in _sd for k in _mo):
            print('--cd_mix_out: the 1x1 after each block\'s convs is new, starting as the identity', flush=True)
            missing = [k for k in missing if k not in _mo]
    bad = [k for k in missing if not re.match(r'(text|voc|img)_dec\.nul\.|surp_mean$|gain_mean$|win_theta$', k)] + \
          [k for k in unexpected if not ((args.inner_voice or model.streams == 3)
                                         and k.startswith('text_dec.nul.'))]
    if bad:
        raise SystemExit(f'{args.load} does not fit this model: {bad[:6]}')
    if [k for k in missing if k not in ('surp_mean', 'gain_mean')]:
        print('text_dec.nul (the <NUL> logit) is new: zero-initialized', flush=True)
    if unexpected:
        print('--inner_voice: the checkpoint\'s <NUL> logit (text_dec.nul) is dropped', flush=True)
if _surp_init is not None and float(model.surp_mean) == 0:
    model.surp_mean.fill_(_surp_init)
if args.use_ema:
    _e = (_loaded_ckpt or {}).get('weight_ema', {}).get(args.use_ema)
    if _e is None:
        raise SystemExit(f'--use_ema {args.use_ema}: {args.load} has no such average '
                         f'(it has {sorted((_loaded_ckpt or {}).get("weight_ema", {}))})')
    model.load_state_dict(_e, strict=False)
    print(f'--use_ema: weights replaced by the T={args.use_ema} running average', flush=True)
if (args.cd_windows and model.cd is not None and _loaded_ckpt is not None
        and _loaded_ckpt['saved_args'].get('cd_windows') == args.cd_windows):
    print(f'--cd_windows {args.cd_windows}: already set in this run, the learned windows kept'
          + (' (the new blocks get them)' if _cd_grown else ''), flush=True)
if args.cd_windows and model.cd is not None and (_cd_grown or not (
        _loaded_ckpt is not None and _loaded_ckpt['saved_args'].get('cd_windows') == args.cd_windows)):
    _cw = [tuple(float(x) for x in b.split(':')) for b in args.cd_windows.split(',')]
    _cw_set = (set(_cd_grown) if _loaded_ckpt is not None and
               _loaded_ckpt['saved_args'].get('cd_windows') == args.cd_windows else set(range(len(model.cd))))
    if len(_cw) not in (1, len(model.cd)) or any(len(b) != 2 for b in _cw):
        raise SystemExit(f'--cd_windows {args.cd_windows}: one LO:HI, or one per block ({len(model.cd)})')
    with torch.no_grad():
        for _i, (_b, (_lo, _hi)) in enumerate(zip(model.cd, _cw * len(model.cd) if len(_cw) == 1 else _cw)):
            if _i not in _cw_set:
                continue
            _w = torch.logspace(math.log10(_lo), math.log10(_hi), _b.H) if _b.H > 1 else torch.tensor([_lo])
            _b.lam.copy_(-torch.log(_w))
    print('--cd_windows: base windows ' + ' | '.join(
        ' '.join(f'{w:g}' for w in (1 / _b.lam.exp()).round().tolist()) for _b in model.cd), flush=True)
if getattr(args, 'cd_fixed_windows', False) and model.cd is not None:
    if args.tau_ladder:
        raise SystemExit('--cd_fixed_windows does not combine with --tau_ladder (the windows are fixed already)')
    for _b in model.cd:
        _b.lam.requires_grad_(False)
    print('--cd_fixed_windows: base windows frozen at ' + ' | '.join(
        ' '.join(f'{w:g}' for w in (1 / _b.lam.exp()).round().tolist()) for _b in model.cd)
          + (' (--cd_ceil: the gate shortens each from a ceiling 2w + 0.05)' if args.cd_ceil
             else ' (the gate still lengthens each from w/2)'), flush=True)
if (args.cd_init_tau or args.cd_init_beta) and model.cd is not None:
    if _loaded_ckpt is not None:
        print('--cd_init_tau / --cd_init_beta: ignored with --load (the learned windows and gates kept)', flush=True)
    else:                        # a new model: the base windows and the beta gate biases
        with torch.no_grad():
            for _f, _v in (('--cd_init_tau', args.cd_init_tau), ('--cd_init_beta', args.cd_init_beta)):
                if not _v:
                    continue
                for _b, _l in zip(model.cd, _block_taus(_v, len(model.cd), model.cd[0].H, _f)):
                    _x = torch.tensor([float(t) for t in _l.split(',') if t.strip()], dtype=torch.float64)
                    if len(_x) != _b.H:
                        raise SystemExit(f'{_f} {_v}: {_b.H} values per block, one per head (--cd_heads)')
                    if _f == '--cd_init_tau':
                        if not bool((_x > 0).all()):
                            raise SystemExit(f'{_f} {_v}: positive windows')
                        _b.lam.copy_(-torch.log(_x).to(_b.lam.dtype))
                    else:
                        if not bool(((_x > 0) & (_x < 1)).all()):
                            raise SystemExit(f'{_f} {_v}: write strengths in (0, 1)')
                        _b.gates.bias[:_b.H].copy_(torch.log(_x / (1 - _x)).to(_b.gates.bias.dtype))
        if args.cd_init_tau:
            print('--cd_init_tau: base windows ' + ' | '.join(
                ' '.join(f'{w:.3g}' for w in (1 / _b.lam.exp()).tolist()) for _b in model.cd), flush=True)
        if args.cd_init_beta:
            print('--cd_init_beta: initial beta ' + ' | '.join(
                ' '.join(f'{x:.2f}' for x in torch.sigmoid(_b.gates.bias[:_b.H]).tolist()) for _b in model.cd), flush=True)
if model.cd is not None and any(_b.tau_c for _b in model.cd):   # --cd_tau + --cd_band: over the loaded lam
    with torch.no_grad():
        for _b in model.cd:
            if _b.tau_c:
                _b.lam.copy_(-torch.log(torch.tensor(_b.tau_c, dtype=_b.lam.dtype)))
    print(f'--cd_tau with --cd_band {args.cd_band:g}: fixed base windows ' + ' | '.join(
        ' '.join(f'{w:g}' for w in _b.tau_c) for _b in model.cd) + ', the gate within x/÷ the band', flush=True)
if args.cd_gamma_init is not None and model.cd is not None and model.cd[0].gz is not None:
    if _loaded_ckpt is not None and _loaded_ckpt['saved_args'].get('cd_gamma_init') == args.cd_gamma_init:
        pass                         # already set in this run: keep the learned c
    elif not abs(args.cd_gamma_init) < 0.99:
        raise SystemExit(f'--cd_gamma_init {args.cd_gamma_init}: |C| < 0.99')
    else:
        with torch.no_grad():
            for _b in model.cd:
                _b.gz.fill_(math.atanh(args.cd_gamma_init / 0.99))
        print(f'--cd_gamma_init: every ladder c set to {args.cd_gamma_init:g}', flush=True)
model = model.to(args.device)
if args.prompt_tune and model.cd is not None:
    raise SystemExit('--prompt_tune tunes the registers of a register model; a --convdelta model has none')
_tokenizer = model.tok
_NUL_ID = model.nul_id
_SIL = _NUL_ID if _NUL_ID is not None else -100
_TV = None                   # --target_vocab: {ok, alpha, alns, enda} bool [V] on the device, sized at first use
_TV_SRC = json.load(open(args.target_vocab)) if args.target_vocab else None
_TV_TOK = (re.sub(r'\.json$', '', os.path.basename(args.word_vocab or '')) if args.tokenizer == 'words'
           else None)               # a words tokenizer's sets name its vocabulary; pythia's name the HF repo
if _TV_SRC and (_TV_SRC.get('tokenizer') if _TV_TOK else None) != _TV_TOK:
    raise SystemExit(f'--target_vocab {args.target_vocab} holds ids of the tokenizer {_TV_SRC.get("tokenizer")}, '
                     f'not --tokenizer {args.tokenizer} {args.word_vocab or ""}')
if _TV_SRC and _TV_TOK and getattr(model.tok, 'numw', None):
    # --word_numbers: the sets (tools/word_vocab.py) number the list's words from after the clitics; here the
    # number-word block comes first, so the words move up by its size, and the number words are scored (ok)
    _n0, _nn = model.tok.n0, len(model.tok.numw)
    _TV_SRC = {k: ([i + _nn if i >= _n0 else i for i in v] + (list(range(_n0, _n0 + _nn)) if k == 'ok' else [])
                   if isinstance(v, list) and v and isinstance(v[0], int) else v) for k, v in _TV_SRC.items()}
if _TV_SRC:
    print(f'--target_vocab {args.target_vocab}: {_TV_SRC["words"]} words (AoA <= {_TV_SRC["max_aoa"]}), '
          f'{len(_TV_SRC["ok"])} scored tokens' + (', the training loss over them' if args.target_loss or args.target_softmax
                                                   else ', EVALTV only') + (', softmax over them' if args.target_softmax
                                                                            else ''), flush=True)
if (args.target_softmax or args.target_loss) and not _TV_SRC:
    raise SystemExit('--target_loss / --target_softmax need --target_vocab')
args.target_loss = bool(args.target_loss or args.target_softmax)


def _tv_sets(V, dev):
    """--target_vocab: the token-id sets as bool [V] tensors on dev (ok includes <NUL>)."""
    global _TV
    if _TV is None or _TV['ok'].shape[0] != V or _TV['ok'].device != torch.device(dev):
        _TV = {}
        for k in ('ok', 'alpha', 'alns', 'enda') + tuple(k for k in ('cont', 'mlead') if k in _TV_SRC):
            m = torch.zeros(V, dtype=torch.bool)
            ids = torch.tensor([i for i in _TV_SRC[k] if i < V], dtype=torch.long)
            m[ids] = True
            _TV[k] = m.to(dev)
        if _NUL_ID is not None and _NUL_ID < V:
            _TV['ok'][_NUL_ID] = True
    return _TV


def _tv_mask(X, Y, V, tail_cont=True):
    """--target_vocab: which targets Y [B, T] (inputs X) are scored: an ok token that neither continues a word
    (a no-space letters token after a token ending in a letter) nor starts a longer one (a letters token followed
    by a no-space letters token). tail_cont: the target after the last one is unknown, assume a continuation."""
    tv = _tv_sets(V, Y.device)
    y, x = Y.clamp(0, V - 1), X.clamp(0, V - 1)
    m = tv['ok'][y] & ~(tv['alns'][y] & tv['enda'][x]) & (Y >= 0)
    nxt = torch.cat([tv['alns'][y[:, 1:]], torch.full_like(m[:, :1], tail_cont)], 1)
    m = m & ~(tv['alpha'][y] & nxt)
    if 'mlead' in tv:        # --tokenizer words: a UTF-8 continuation byte goes with its character's lead byte,
        c = tv['cont']       # found up to 3 inputs back; a letter's (mlead: é, Greek, CJK, ...) is not scored
        p2 = torch.cat([x[:, :1], x[:, :-1]], 1)
        p3 = torch.cat([x[:, :1], p2[:, :-1]], 1)
        lead = torch.where(~c[y], y, torch.where(~c[x], x, torch.where(~c[p2], p2, p3)))
        m = m & ~tv['mlead'][lead]
    return m


def _grid_map_row(model, G, C):
    """--grid_hist: the graph row mapping the G history tokens onto the grid."""
    S, sp = model.S, model.grid_a is None
    fixed = not sp and not isinstance(model.grid_a, nn.Parameter)
    op = ('fixed spiral: token t-j at cell j from the centre (t) out, one per cell' if sp else
          f'fixed rings: t on the outer ring, t-1 .. t-{G - 1} inward' if fixed else
          f'learned map of the {G} tokens onto {S}x{S}')
    gp = model.cd_G is not None
    return dict(name=('spiral' if sp else 'grid_a') + (', cd_G, cd_P' if gp else ''),
                op=op + (', then scale + shift per position' if gp else ''),
                inp=f'{G}x{C}', out=f'{C}x{S}x{S}',
                tr=(0 if sp or fixed else model.grid_a.numel()) +
                   (model.cd_G.numel() + model.cd_P.numel() if gp else 0), fr=0)


def _op_repr(m):
    """A module as PyTorch prints it, less the arguments left at their defaults (stride 1,
    eps 1e-5, momentum 0.1, ...): e.g. Conv2d(256, 256, kernel_size=(3, 3), padding=(1, 1))."""
    import inspect
    try:
        sig = inspect.signature(type(m).__init__).parameters
        parts, depth, cur = [], 0, ''
        for ch in m.extra_repr():                    # split on the top-level commas only
            depth += ch in '([{'
            depth -= ch in ')]}'
            if ch == ',' and depth == 0:
                parts.append(cur.strip())
                cur = ''
            else:
                cur += ch
        if cur.strip():
            parts.append(cur.strip())
        keep = []
        for part in parts:
            k, eq, v = part.partition('=')
            d = sig.get(k.strip()) if eq else None
            if d is not None and d.default is not inspect.Parameter.empty:
                dv = d.default
                same = {repr(dv), str(dv)}
                if isinstance(dv, int) and not isinstance(dv, bool):
                    same |= {str((dv,) * n) for n in (1, 2, 3)}
                if v.strip() in same:
                    continue
            if k.strip() == 'bias' and getattr(m, 'affine', True) is False:
                continue                             # (a BatchNorm with no affine has no bias either)
            keep.append(part)
        return f'{type(m).__name__}({", ".join(keep)})'
    except (TypeError, ValueError):
        return type(m).__name__


def _model_graph(model):
    """One token step as a table, modules in execution order (conv rows absorb their
    BN/ReLU/pool), with marker rows for the tensor ops between modules. The op column gives
    each module as PyTorch prints it, with its non-default arguments (_op_repr)."""
    names = {m: n for n, m in model.named_modules()}
    rows = []

    def shape(t):
        t = t[0] if isinstance(t, (tuple, list)) else t
        return 'x'.join(str(d) for d in t.shape[1:]) if t.dim() > 1 else 'token'

    def hook(m, inp, out):
        n = names[m]
        rec = isinstance(m, _DWGate)             # the gate: one row, its convs inside
        tr = sum(p.numel() for p in m.parameters(recurse=rec) if p.requires_grad)
        fr = sum(p.numel() for p in m.parameters(recurse=rec) if not p.requires_grad)
        if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d, nn.ReLU, nn.SiLU, nn.AvgPool2d)) and rows:
            rows[-1]['op'] += ' + ' + _op_repr(m) + (' (elementwise)' if isinstance(m, (nn.ReLU, nn.SiLU)) else '')
            rows[-1]['out'] = shape(out)
            return
        if rec:                                  # --cd_act dwgate / dwpwgate / pwdwgate / pwgate
            cv = ([m.pw, m.dw] if m.pw_first else [m.dw, m.pw])
            cv = ' then '.join(_op_repr(c) for c in cv if c is not None)
            rows.append(dict(name=f'{n} (gate)', inp=shape(inp), out=shape(out), tr=tr, fr=fr,
                             op=f'r = sqrt(mean over channels of y^2) per position, z = y / r (elementwise); '
                                f'g = sigmoid({cv}(z)) (elementwise); y * g (elementwise multiply)'))
            return
        rows.append(dict(name=n, op=_op_repr(m), inp=shape(inp), out=shape(out), tr=tr, fr=fr))

    gate_kids = {id(c) for g in model.modules() if isinstance(g, _DWGate) for c in g.modules() if c is not g}
    hooks = [m.register_forward_hook(hook) for n, m in model.named_modules()
             if (isinstance(m, _DWGate) or not list(m.children())) and not isinstance(m, nn.Identity)
             and id(m) not in gate_kids
             and not n.startswith('img_enc') and not re.match(r'cd\.\d+\.qc$', n)]   # (qc: its own row below)
    was = model.training
    model.eval()
    try:
        with torch.no_grad():
            dev = next(model.parameters()).device
            new, o = model.step(model.expand(torch.zeros(1, dtype=torch.long, device=dev)),
                                model.new_state(1, dev))
            model.heads(o)
    finally:
        for h in hooks:
            h.remove()
        model.train(was)

    S, H = model.S, f'{model.n_hidden}x{model.S}x{model.S}'
    regs = [f'DFF_{k + 1}' for k in range(model.K)]
    out = []
    cd, G = model.cd, getattr(model, 'grid_hist', 0)
    for r in rows:
        mb = re.match(r'cd\.(\d+)\.(mix\.0|out)$', r['name']) if cd is not None else None
        mg = re.match(r'cd\.(\d+)\.gates$', r['name']) if cd is not None else None
        mq = re.match(r'cd\.(\d+)\.qkv$', r['name']) if cd is not None else None
        if mg and cd[int(mg.group(1))].qc_t:     # --cd_qkv_conv: after qkv, before the gates
            b = cd[int(mg.group(1))]
            Q = 3 * b.H * b.d
            out.append(dict(name=f'cd.{mg.group(1)}.qc <- QKV[t-1..t-{b.qc_t - 1}]' if b.qc_t > 1 else f'cd.{mg.group(1)}.qc',
                            op=f'{_op_repr(b.qc)}, causal in ticks, residual add',
                            inp=f'{Q}x{b.qc_t}x{model.S}x{model.S}', out=f'{Q}x{model.S}x{model.S}',
                            tr=b.qc.weight.numel() + b.qc.bias.numel(), fr=0))
        if mb and mb.group(2) == 'mix.0' and cd[int(mb.group(1))].taps:   # --convdelta: the time conv, then the convs
            b = cd[int(mb.group(1))]
            out.append(dict(name=f'cd.{mb.group(1)}.tconv <- RMS(x)' + ('' if b.taps < 2 else
                                 ', LADDER[t-1]' if b.gz is not None else ', FIFO[t-1]'),
                            op=(f'per-channel weighted sum of RMS(x) and a {b.taps - 1}-stage gamma ladder '
                                f'(c learned per channel), residual add'
                                if b.gz is not None else
                                f'causal depthwise time conv over {b.taps} ticks, residual add' if b.taps > 1 else
                                'per-channel scale of RMS(x), residual add (no FIFO)'),
                            inp=r['inp'], out=r['inp'],
                            tr=b.tconv.numel() + (b.gz.numel() if b.gz is not None else 0), fr=0))
        if mb and mb.group(2) == 'mix.0' and getattr(model, 'cd_vec', False):   # --cd_vec: the block's vector in
            C = r['inp'].split('x')[0]
            out.append(dict(name=f'cd.{mb.group(1)} (replicate)' + (' <- (token vector)' if mb.group(1) == '0'
                                                                    else f' <- cd.{int(mb.group(1)) - 1} vector'),
                            op=f'the vector replicated 1x1 -> {S}x{S}', inp=C, out=r['inp'], tr=0, fr=0))
        if mb and mb.group(2) == 'out':          # ... and its memories, read before out
            b = cd[int(mb.group(1))]
            mem = (f'{b.H} heads of {b.d}x{b.d} per position: S = a S (I - b k k^T) + b v k^T, '
                   f'read S q (S[t-1] from the state); q, k L2-normalized (F.normalize). Per head and position, '
                   f'in order: q, k / their L2 norms (elementwise); p = S k (matrix-vector); S - (b p) k^T '
                   f'(scalar x vector, outer product, subtract); x a (scalar x matrix); + (b v) k^T (scalar x '
                   f'vector, outer product, add); read o = S q (matrix-vector)'
                   + ('' if b.tau is not None or b.band or not b.lam.requires_grad
                      else f'; params: the {b.H} learned base windows w_h'))
            if b.neg is not None:
                mem += '; b in (0, 2) (--cd_neg)'
            if b.band:
                mem += f'; windows within x{b.band:g} of fixed bases (--cd_band)'
            elif getattr(b, 'ceil', False):
                mem += '; windows below a smooth ceiling of 2x the base (--cd_ceil)'
            elif getattr(b, 'sig', False):
                mem += '; a = sigmoid(g_a + logit(exp(-1/w))), keep fraction in (0, 1), no floor (--cd_gate_sig)'
            elif getattr(b, 'zgate', None) is not None:
                mem += '; a = exp(-(2/w) sigmoid(g_a) e^z), z per head from zgate: no w/2 floor (--cd_gate_z)'
            if b.fw:
                mem += f'; {b.fw} conv fast-weight heads of {b.d}x{b.fw_D}'
            out.append(dict(name=f'cd.{mb.group(1)} (delta memory)', op=mem,
                            inp=f'{3 * (b.H + b.fw)}x{b.d}x{model.S}x{model.S}', out=r['inp'],
                            tr=sum(p.numel() for n, p in b.named_parameters(recurse=False)
                                   if n not in ('tconv', 'gz') and p.requires_grad),
                            fr=sum(p.numel() for n, p in b.named_parameters(recurse=False) if not p.requires_grad)))
        if r['name'] == 'ctx_cat' and cd is not None and G:   # --grid_hist: per history token, then the map
            C = r['out'].split('x')[0]
            out.append(dict(r, op=r['op'] + ', per token', inp=f'{G}x{r["inp"].split("x")[0]}',
                            out=f'{G}x{C}'))
            if model.grid_c1 is not None:   # --grid_conv1d: the window as a sequence, convs after
                out.append(dict(name='(token window)', op=f'tokens in time order t-{G - 1} .. t, a 1-d sequence',
                                inp=f'{G}x{C}', out=f'{C}x{G}', tr=0, fr=0))
                continue
            out.append(_grid_map_row(model, G, C))
            continue
        if r['name'] == 'tok_embed' and cd is not None and G:
            out.append(dict(r, name=f'tok_embed <- tokens t .. t-{G - 1} (HIST[t-1])'))
            out.append(dict(name='(token history)', op='RMSnorm per token', inp=r['out'], out=r['out'],
                            tr=0, fr=0))
            if isinstance(model.ctx_cat, nn.Identity) and model.grid_c1 is None:   # --cd_no_cat: the map next
                out.append(_grid_map_row(model, G, r['out'].split('x')[-1]))
            continue
        if r['name'] == 'ctx_cat':
            srcs = ['(token grid)'] + [f'{g}[t-1]' for g in regs]
            if model.img_enc is not None:
                out.append(dict(name='img_enc -> (image grid)', op=f'ResNet-50 (frozen), RMSnorm',
                                inp=f'3x{_IMG_IN}x{_IMG_IN}', out=f'{model.img_width}x{S}x{S}', tr=0,
                                fr=sum(p.numel() for p in model.img_enc.parameters())))
                srcs.insert(1, '(image grid)')
            if model.audio_encoder == 'logmel':
                out.append(dict(name='aud_enc -> (audio grid)',
                                op=f'log-mel (fixed: STFT {_LM_NFFT}/{_LM_WIN}/{_LM_HOP}, {_LM_MELS} '
                                   f'mels, corpus mu/sd), last {S * S} cells of {_LM_FR} frames '
                                   f'(40 ms), RMSnorm',
                                inp=f'{(S * S * _LM_FR - 1) * _LM_HOP + _LM_NFFT} samples',
                                out=f'{model.aud_width}x{S}x{S}', tr=0, fr=0))
                srcs.insert(2 if model.img_enc is not None else 1, '(audio grid)')
            elif model.audio_encoder == 'quartznet':
                out.append(dict(name='aud_enc -> (audio grid)',
                                op=f'QuartzNet 15x5 C3 (frozen) over the last {_QN_WIN / _QN_SR:g} s, '
                                   f'last {S * S} cells of 80 ms, RMSnorm',
                                inp=f'{_QN_WIN} samples', out=f'{model.aud_width}x{S}x{S}', tr=0,
                                fr=model.aud_enc.n_params))
                srcs.insert(2 if model.img_enc is not None else 1, '(audio grid)')
            elif model.aud_enc is not None:
                mimi = model.aud_enc.__dict__['_mimi']
                out.append(dict(name='aud_enc -> (audio grid)',
                                op=f'Mimi codes -> latents (frozen), last {S * S} frames, RMSnorm',
                                inp=f'32x{S * S}', out=f'{model.aud_width}x{S}x{S}', tr=0,
                                fr=sum(p.numel() for p in mimi.quantizer.parameters())))
                srcs.insert(2 if model.img_enc is not None else 1, '(audio grid)')
            if model.streams == 3:         # the voice and image streams' token grids
                srcs[len(srcs) - model.K:len(srcs) - model.K] = ['(voice token grid)', '(image token grid)']
            if model.attn is not None:
                srcs[len(srcs) - model.K:len(srcs) - model.K] = ['(recall grid)']
            if len(srcs) > 1:              # (one source: nothing to concatenate)
                out.append(dict(name=', '.join(srcs), op='Concat (channels)',
                                inp=f'{"+".join(map(str, model.in_widths + ([model.att_width] if model.attn else [])))}'
                                    + (f'+{model.K}x{model.n_hidden}' if model.K else '') + f' x{S}x{S}',
                                out=r['inp'], tr=0, fr=0))
        m = re.match(r'up\.(\d+)\.ctx_cat$', r['name'])
        if m:
            L = int(m.group(1)) + 2
            ur = [f'L{L} DFF_{k + 1}[t-1]' for k in range(model.K)]
            out.append(dict(name=', '.join([f'o (layer {L - 1} output)'] + ur),
                            op='RMSnorm per position (o, registers), Concat (channels)',
                            inp=f'{model.n_hidden}+{model.K}x{model.n_hidden} x{S}x{S}',
                            out=r['inp'], tr=0, fr=0))
        if r['name'].startswith('attn.'):
            a = model.attn
            ring = f'RING[t-1] ({a.W} entries of {a.R}x{S}x{S})'
            if r['name'] == 'attn.out':
                out.append(dict(name='(attention)', op=f'scores over {a.W} slots (unwritten masked) + a '
                                f'sink, softmax, {a.H} heads x {a.dk} sharing one key/value (MQA)',
                                inp=f'{a.H}x{a.dk}', out=f'{a.H * a.dk}', tr=0, fr=0))
            age = f' + age embedding ({a.W}x{a.dk}, {a.age.numel():,})' if a.age is not None else ' (no age embedding)'
            r = dict(r, name={'attn.q': f'attn.q <- (token), newest of {ring}',
                              'attn.k': f'attn.k <- {ring}',
                              'attn.v': f'attn.v <- {ring}',
                              'attn.v_next': f'attn.v_next <- {ring}, shifted one slot',
                              'attn.entry': f'RING[t] <- RING[t-1] less its oldest, + attn.entry',
                              }.get(r['name'], r['name']),
                     op=r['op'] + {'attn.k': age,
                                   'attn.entry': ' of (token grid), linout',
                                   }.get(r['name'], ''))
        if r['name'] == 'text_dec.lmhead' and getattr(model, 'cd_vec', False):   # --cd_vec: the last vector as it is
            pass
        elif r['name'] == 'text_dec.lmhead' and model.text_dec.proj is None:   # --dec_pool: no module to list
            C = model.text_dec.lmhead.in_features
            out.append(dict(name='text_dec (grid average)', op=f'AdaptiveAvgPool2d(1): the mean over the {S}x{S} grid '
                            f'(--dec_pool, no weights' + ('; <NUL> logit masked off)' if model.text_dec.nul_id is not None
                                                           else ')'), inp=f'{C}x{S}x{S}', out=f'{C}', tr=0, fr=0))
        if mq and cd[int(mq.group(1))].res:      # the skip around the convs, before the memory reads u
            out.append(dict(name=f'cd.{mq.group(1)} u = x + mix(x)', op='Add (residual)', inp=r['inp'],
                            out=r['inp'], tr=0, fr=0))
        if mg and cd[int(mg.group(1))].tau is None and not cd[int(mg.group(1))].ceil and not cd[int(mg.group(1))].band:
            r = dict(r, op=r['op'] + (': per head b = sigmoid(g_b), a = sigmoid(g_a + logit(exp(-1/w_h))) '
                                      '(add a constant per head, sigmoid: elementwise)'
                                      if cd[int(mg.group(1))].sig else
                                      ': per head b = sigmoid(g_b), a = exp(-(2/w_h) sigmoid(g_a)) (elementwise)'))
        if getattr(model, 'onehot', False) and r['name'] == 'tok_embed':   # --byte_onehot: fixed identities
            r = dict(r, op=f'one-hot: F.one_hot(byte, {model.vocab}) (a fixed {model.vocab}x{model.vocab} identity, '
                           'no trained weights)', tr=0, fr=0)
        if getattr(model, 'onehot', False) and r['name'] == 'text_dec.lmhead':
            r = dict(r, op=f'identity: the {r["inp"]} channels are the byte logits (a fixed '
                           f'{model.vocab}x{model.vocab} identity, no trained weights)', tr=0, fr=0)
        out.append(r)
        mt = re.match(r'cd\.(\d+)\.mix\.(\d+)$', r['name']) if cd is not None else None
        if mt and cd[int(mt.group(1))].tern and int(mt.group(2)) == len(cd[int(mt.group(1))].mix) - 1:
            b, i_ = cd[int(mt.group(1))], mt.group(1)   # --cd_mem tern: the registers after the convs (u = x + convs)
            C, P_ = b.C, f'{model.S}x{model.S}'
            out.append(dict(name=f"cd.{i_} u = x + convs", op='Add (residual)', inp=r['out'], out=r['out'], tr=0, fr=0))
            out.append(dict(name=f'cd.{i_} (sign proj) z = W u', op=f'{b.H} heads, each w_h . u: a 1x1 conv {C} -> {b.H}, '
                            f'no bias (matrix-vector per position)', inp=f'{C}x{P_}', out=f'{b.H}x{P_}',
                            tr=b.tw.numel(), fr=0))
            out.append(dict(name=f'cd.{i_} (sign register) <- S[t-1]',
                            op=f't = -1 if z < 0 else +1 (compare, elementwise); s = s[t-1] x t (sign flip, elementwise; '
                               f'+1 at each document start); {b.H} bits per position. Training: forward exact, '
                               f'backward tanh\'(z)', inp=f'{b.H}x{P_}', out=f'{b.H}x{P_}', tr=0, fr=0))
            out.append(dict(name=f'cd.{i_} (read) mean_h v_h s_h', op=f'V s / {b.H}: a 1x1 conv {b.H} -> {C}, no bias '
                            f'(each head\'s learned {C}-vector x its bit, averaged over the heads)',
                            inp=f'{b.H}x{P_}', out=f'{C}x{P_}', tr=b.tv.numel(), fr=0))
            out.append(dict(name=f"cd.{i_} x' = u + read", op='Add (residual)', inp=f'{C}x{P_}', out=f'{C}x{P_}',
                            tr=0, fr=0))
        if mb and mb.group(2) == 'out' and cd[int(mb.group(1))].mem_res:   # the skip around the memory
            out.append(dict(name=f"cd.{mb.group(1)} x' = u + out", op='Add (residual)', inp=r['out'],
                            out=r['out'], tr=0, fr=0))
        if model.cd is not None and model.grid_c1 is not None and r['name'] == f'grid_c1.{len(model.grid_c1) - 3}':
            out.append(dict(name='reshape, cd_G, cd_P', op=f'{G} -> {S}x{S} row-major, scale + shift per position',
                            inp=r['out'], out=f'{r["out"].split("x")[0]}x{S}x{S}',
                            tr=model.cd_G.numel() + model.cd_P.numel(), fr=0))
        if r['name'] == 'ctx_cat' and cd is not None and model.cd_G is not None:
            out.append(dict(name='cd_G, cd_P', op='scale + shift per position', inp=r['out'],
                            out=r['out'], tr=model.cd_G.numel() + model.cd_P.numel(), fr=0))
        if r['name'] == 'attn.out':
            out.append(dict(name='(recall grid)', op=f'RMSnorm, replicate 1x1 -> {S}x{S}', inp=r['out'],
                            out=f'{r["out"]}x{S}x{S}', tr=0, fr=0))
        if r['name'] == 'tok_embed' and getattr(model, 'cd_vec', False):   # --cd_vec: no grid until the blocks
            out.append(dict(name='(token vector)', op='RMSnorm', inp=r['out'], out=r['out'], tr=0, fr=0))
        elif r['name'] == 'tok_embed' and getattr(model, 'onehot', False):   # RMSnorm of a one-hot: a constant
            out.append(dict(name='(token grid)', op=f'x {math.sqrt(model.vocab):g}, a constant (RMSnorm of a one-hot: no '
                            f'normalization in effect), expand 1x1 -> {S}x{S}',
                            inp=r['out'], out=f'{r["out"]}x{S}x{S}', tr=0, fr=0))
        elif r['name'] == 'tok_embed':
            out.append(dict(name='(token grid)', op=f'RMSnorm, replicate 1x1 -> {S}x{S}',
                            inp=r['out'], out=f'{r["out"]}x{S}x{S}', tr=0, fr=0))
        mo = re.match(r'cd\.(\d+)\.out$', r['name']) if getattr(model, 'cd_vec', False) else None
        if mo:                                   # --cd_vec: the block's vector out
            C = r['out'].split('x')[0]
            out.append(dict(name=f'cd.{mo.group(1)} (grid average) -> ' +
                            ('text_dec' if int(mo.group(1)) == len(model.cd) - 1 else f'cd.{int(mo.group(1)) + 1}'),
                            op=f'mean over the {S}x{S} grid of the block output (vector in + convs + memory read, '
                               f'residual adds)', inp=r['out'], out=C, tr=0, fr=0))
        m = re.match(r'up\.(\d+)\.linout$', r['name'])
        if m:
            L = int(m.group(1)) + 2
            ur = [f'L{L} DFF_{k + 1}' for k in range(model.K)]
            for k, (g, w) in enumerate(zip(ur, model.up_windows)):
                src = r['name'] + (f' - ({" + ".join(f"{q}[t]" for q in ur[:k])})' if k else '')
                out.append(dict(name=f'{g}[t] <- {src}', op='Write (replace)' if w <= 1 else
                                f'Write (EMA w={w:g})', inp=H, out=H, tr=0, fr=0))
            out.append(dict(name=f'o <- o + {r["name"]} (layer {L} output)', op='Add', inp=H, out=H,
                            tr=0, fr=0))
        if r['name'] == 'linout':
            lmu = {k: (gi, i, ks) for gi, ks in enumerate(model.lmu) for i, k in enumerate(ks)}
            for k, (g, w) in enumerate(zip(regs, model.windows)):
                if model.lmu:              # --lmu: term i of a Legendre memory, or a plain copy
                    if k in lmu:
                        gi, i, ks = lmu[k]
                        src = (f'A{gi}[{i},:] ({regs[ks[0]]}..{regs[ks[-1]]})[t-1] + B{gi}[{i}] linout')
                        op = f'Write (Legendre term {i} of {len(ks)}, w={w:g})'
                    else:
                        src, op = 'linout', 'Write (replace)'
                else:
                    src = 'linout' + (f' - ({" + ".join(f"{q}[t]" for q in regs[:k])})' if k else '')
                    op = 'Write (replace)' if w <= 1 else f'Write (EMA w={w:g})'
                out.append(dict(name=f'{g}[t] <- {src}', op=op, inp=H, out=H, tr=0, fr=0))
    # a long module name or op wraps onto continuation lines, so no line passes _GRAPH_WIDTH
    ws = max(max(len(r['inp']), len(r['out'])) for r in out)
    room = _GRAPH_WIDTH - (3 + 2 + 2 + 2 + ws + 4 + ws + 2 + 12)
    w = min(max(len(r['name']) for r in out), room * 2 // 5)
    wo = min(max(len(r['op']) for r in out), room - w)
    lines = [f'{"#":>3}  {"module":<{w}}  {"op":<{wo}}  {"in":>{ws}}    {"out":<{ws}}  {"params":>12}']
    for n, r in enumerate(out, 1):
        p = r['tr'] + r['fr']
        ps = '' if not p else f'{p:,}' + (' frozen' if r['fr'] and not r['tr'] else '')
        nm = textwrap.wrap(r['name'], w, break_on_hyphens=False) or ['']
        op = textwrap.wrap(r['op'], wo, break_on_hyphens=False) or ['']
        lines.append(f'{n:>3}  {nm[0]:<{w}}  {op[0]:<{wo}}  {r["inp"]:>{ws}} -> '
                     f'{r["out"]:<{ws}}  {ps:>12}'.rstrip())
        for a, b in itertools.zip_longest(nm[1:], op[1:], fillvalue=''):
            lines.append(f'{"":>3}  {a:<{w}}  {b}'.rstrip())
    return lines


_GRAPH_WIDTH = 270                # INFO model-graph lines fit the terminal


def _memory_summary(model):
    """MEMARCH lines: the ConvDelta memories' size and capacity, and the whole fixed state."""
    if model.cd is None:
        return []
    P = model.S * model.S
    total = model.new_state(1, 'cpu').numel()
    mem = fifo = other = heads = 0
    for b in model.cd:
        m_ = P * b.H * b.d * b.d
        q_ = P * b.qc_ch
        mem, fifo, heads = mem + m_, fifo + q_, heads + b.H
        other += P * b.state_ch - m_ - q_
    b = model.cd[0]
    if b.tern:                       # --cd_mem tern
        return [f'MEMARCH {len(model.cd)} blocks x {P} positions ({model.S}x{model.S}): binary sign registers, {b.H} '
                f'heads (s <- s x (-1 if w . u < 0 else +1), read as mean_h v_h s_h); state {total:,} bits, +1 at each '
                f'document start']
    if b.acc:                        # --cd_mem acc
        return [f'MEMARCH {len(model.cd)} blocks x {P} positions ({model.S}x{model.S}): accumulators, {b.H} heads of '
                f'{b.C} (s_h += W_h u, read as their mean: kept as one {b.C}-vector per position); state {total:,} '
                f'values ({total * 4 / 2**20:.2f} MiB at fp32), no decay, zeroed at each document start']
    out = [f'MEMARCH {len(model.cd)} blocks x {P} positions ({model.S}x{model.S}) x {b.H} heads = '
           f'{len(model.cd) * P * b.H:,} memories of {b.d}x{b.d}: {mem:,} values '
           f'({mem // len(model.cd):,} per block), each holding up to {b.d} orthogonal key->value pairs '
           f'({len(model.cd) * P * b.H * b.d:,} in all); per tick {len(model.cd) * P * b.H:,} rank-1 writes and reads']
    win = [w for bl in model.cd for w in (bl.tau_c or bl.tau or (1 / bl.lam.detach().exp()).tolist())]
    out.append(f'MEMARCH windows {min(win):g} .. {max(win):g} ticks over the {heads} heads'
               + (f' (fixed bases; the gate moves each within x/÷{b.band:g}: '
                  f'{min(win) / b.band:g} .. {max(win) * b.band:g})' if b.band and b.tau_c else
                  ' (fixed)' if b.tau else ' (base windows, learned)' if b.lam.requires_grad else ' (base windows)'))
    out.append(f'MEMARCH state {total:,} values ({total * 4 / 2**20:.1f} MiB at fp32): memories {mem:,}'
               + (f', q,k,v FIFO {fifo:,} ({b.qc_t - 1} past ticks x {3 * b.H * b.d} x {P})' if fifo else '')
               + (f', other {total - mem - fifo:,}' if total - mem - fifo else ''))
    return out


def _param_summary(model):
    """Trainable/frozen parameter counts per top-level module, and the total. --byte_onehot: the one-hot embedding
    and the identity lm_head are not counted (fixed identities, no weights in effect)."""
    onehot = getattr(model, 'onehot', False)
    seen, rows = set(id(p) for p in model.pretrained_params()) if onehot else set(), []
    for name, mod in model.named_children():
        tr = fr = 0
        for p in mod.parameters():
            if id(p) not in seen:
                seen.add(id(p))
                tr, fr = (tr + p.numel(), fr) if p.requires_grad else (tr, fr + p.numel())
        if tr or fr:
            rows.append((name, tr, fr))
    for name, p in model.named_parameters(recurse=False):    # the model's own (--convdelta's G, P, ...)
        if id(p) not in seen:
            seen.add(id(p))
            rows.append((name, p.numel(), 0) if p.requires_grad else (name, 0, p.numel()))
    w = max(len(r[0]) for r in rows)
    out = [f'PARAMS  {"module":<{w}}  {"trainable":>13}  {"frozen":>13}  {"total":>13}']
    out += [f'PARAMS  {n:<{w}}  {tr:>13,}  {fr:>13,}  {tr + fr:>13,}' for n, tr, fr in rows]
    t_tr, t_fr = sum(r[1] for r in rows), sum(r[2] for r in rows)
    out.append('PARAMS  ' + '-' * (w + 46))
    out.append(f'PARAMS  {"TOTAL":<{w}}  {t_tr:>13,}  {t_fr:>13,}  {t_tr + t_fr:>13,}')
    out.append(f'PARAMS  total {(t_tr + t_fr) / 1e6:.3f} M ({t_tr / 1e6:.3f} M trainable, '
               f'{t_fr / 1e6:.3f} M frozen), weights {(t_tr + t_fr) * 4 / 2**20:.1f} MiB at fp32')
    if onehot:
        out.append(f'PARAMS  (--byte_onehot: the one-hot embedding and the identity lm_head, {model.vocab}x{model.vocab} '
                   'each, are fixed and not counted)')
    return out


if not _ONESHOT or args.verbose:
    for line in ['── model graph (one token step, execution order) ──'] + _model_graph(model):
        print(line)
        _emit(f'INFO {line}', stdout=False)
    for line in _param_summary(model):
        _emit(line)
    for line in _memory_summary(model):
        _emit(line)

# ── generation helpers ────────────────────────────────────────────────────────


def _prompt_ids(text=''):
    """A prompt as ids, opened with _NULL like every training example."""
    return [_NULL] + (_tokenizer.encode(text) if text else [])


def _reg_rms(h):
    """Each register's RMS per row, every layer's: [b, ...] -> [b, K * layers]."""
    return torch.stack([r.pow(2).mean(dim=(1, 2, 3)).sqrt()
                        for r in model.all_regs(h).chunk(model.K * (1 + len(model.up)), dim=1)], 1)


def _tune_state(P, iters, cap, nat):
    """--prompt_tune: the initial registers h0 [b, ...] optimized by Adam (--prompt_tune_lr),
    BPTT through the prompt ids P [b, T] with the weights frozen, so the model predicts P
    from h0. cap > 0 holds each register's RMS to at most cap x nat [K] (its natural level)
    after every step. --attn: only the registers are tuned; the recall ring starts empty, as at
    every example start. -> (h0, 'iter:nats ...' at log points)."""
    dev = P.device
    full = model.new_state(P.shape[0], dev)
    h0 = torch.zeros_like(model.all_regs(full), requires_grad=True)
    ring = full[:, h0.shape[1]:]                 # empty (zero); no channels without --attn
    opt = torch.optim.Adam([h0], lr=args.prompt_tune_lr)
    log = []
    for it in range(iters + 1):
        h, loss = torch.cat([h0, ring], 1), 0.0
        for t in range(P.shape[1] - 1):
            h, o = model.step(P[:, t], h)
            loss = loss + F.cross_entropy(model.text_dec(o).float(), P[:, t + 1])
        loss = loss / (P.shape[1] - 1)
        if it in (0, 10, 25, 50, 100, 200, 400) or it == iters:
            log.append(f'{it}:{float(loss.detach()):.3f}')
        if it == iters:
            break
        opt.zero_grad()
        loss.backward()
        opt.step()
        if cap:
            with torch.no_grad():
                f = (cap * nat / _reg_rms(h0).clamp(min=1e-8)).clamp(max=1.0)
                h0.mul_(f.repeat_interleave(model.n_hidden, 1)[:, :, None, None])
    h0 = torch.cat([h0.detach(), ring], 1)
    if dev.type == 'cuda':
        torch.cuda.empty_cache()             # BPTT's peak, returned to a GPU shared with a trainer
    return h0, ' '.join(log)


def _rep1(text):
    """Share of the text taken by its most common word or non-space character (the larger):
    a high fluency score next to a high rep1 is a collapsed model, not a fluent one."""
    w = text.split()
    ch = [c for c in text if not c.isspace()]
    return max(max(collections.Counter(w).values()) / len(w) if w else 0.0,
               max(collections.Counter(ch).values()) / len(ch) if ch else 0.0)


class _GenScorer:
    """--gen_score: nats/token of a GEN sample under a frozen reference LM on the CPU,
    placed between anchors computed once from this run's corpus: FLOOR real text (100%),
    CEILING the same text with its words shuffled (0%)."""

    def __init__(self, repo):
        self.repo, self.ref, self.tok = repo, None, None
        self.floor = self.ceil = None
        self.failed = False
        self.pct = None             # the last score()'s fluency (%), None if it had none

    def _load(self):
        if self.ref is not None or self.failed:
            return
        try:
            from transformers import AutoTokenizer, AutoModelForCausalLM
            self.tok = AutoTokenizer.from_pretrained(self.repo)
            self.ref = AutoModelForCausalLM.from_pretrained(self.repo, dtype=torch.float32).to('cpu').eval()
            print(f'--gen_score: reference model {self.repo} loaded on cpu', flush=True)
        except Exception as e:                     # never take the training run down
            print(f'--gen_score: DISABLED, could not load {self.repo}: {e}', flush=True)
            self.failed = True

    @torch.no_grad()
    def _nll(self, text):
        ids = self.tok(text, return_tensors='pt', truncation=True, max_length=512).input_ids
        if ids.shape[1] < 2:
            return None
        v = float(self.ref(ids, labels=ids).loss)
        return v if math.isfinite(v) else None

    def _anchor(self):
        if self.floor is not None:
            return True
        # the first 40 held-out documents (>= 100 words) of the first text eval corpus, a fixed
        # set, so fluency means the same in every run on that corpus (built here if no eval has yet)
        text = [c for c in _eval_corpus_names() if c not in _MEDIA_DATASETS]
        if not text:
            return False
        try:
            ed = _eval_docs(text[0])
        except Exception as e:
            print(f'--gen_score: no anchors, eval set {text[0]}: {e}', flush=True)
            return False
        docs = [t for t in (_decode_plain(_doc_tokens(d)) for d in ed)
                if len(t.split()) >= 100][:40]
        if len(docs) < 4:
            return False
        rng = random.Random(1234)
        lo, hi = [], []
        for d in docs:
            w = d.split()[:256]
            a = self._nll(' '.join(w))
            sw = w[:]
            rng.shuffle(sw)
            b = self._nll(' '.join(sw))
            if a is not None and b is not None:
                lo.append(a)
                hi.append(b)
        if len(lo) < 4 or np.mean(hi) - np.mean(lo) < 1e-6:
            return False
        self.floor, self.ceil = float(np.mean(lo)), float(np.mean(hi))
        print(f'--gen_score: anchors from {len(lo)} corpus documents -- FLOOR {self.floor:.3f} '
              f'(real text) CEILING {self.ceil:.3f} (words shuffled)', flush=True)
        return True

    def score(self, text):
        """-> 'nats 4.812 fluency 63% rep1 0.07', or '' if unavailable."""
        self.pct = None
        self._load()
        text = text.strip()
        if self.failed or len(text) < 16:
            return ''
        words = text.split()
        n = self._nll(' '.join(words[:256]) if words else text[:1024])
        if n is None:
            return ''
        rep1 = _rep1(text)
        if not self._anchor():
            return f'nats {n:.3f} fluency n/a (no anchors yet) rep1 {rep1:.2f}'
        pct = 100.0 * (self.ceil - n) / (self.ceil - self.floor)
        self.pct = pct
        return f'nats {n:.3f} fluency {max(-999.0, min(999.0, pct)):.0f}% rep1 {rep1:.2f}'


_gen_scorer = _GenScorer(args.gen_score) if args.gen_score else None

_image = None                 # --image, as uint8 [3, h, w]
if args.image:
    if model.img_enc is None:
        raise SystemExit('--image needs a model with an image encoder')
    from PIL import Image
    _image = _prep_image(Image.open(args.image))

# ── one-shot: push / generate / vis ───────────────────────────────────────────

if args.push:
    if args.load is None and args.pretrained is None:
        raise SystemExit('--push requires --load (nothing to push but random weights)')
    from safetensors.torch import save_file
    local = args.push_dir or os.path.basename(args.hub_repo)
    os.makedirs(local, exist_ok=True)
    print(f'saving {args.load or args.pretrained} to {local}/ ...')
    save_file({k: v.detach().cpu().clone().contiguous() for k, v in model.state_dict().items()},
              os.path.join(local, 'model.safetensors'))     # clone: the decoders share one lm_head
    for fn in (_HUB_ARGS, _HUB_ARGS_OLD):               # the old name for vla.py from before config.json
        with open(os.path.join(local, fn), 'w') as f:
            json.dump({k: _loaded_ckpt.get(k) for k in ('saved_args', 'step', 'examples', 'examples_by')},
                      f, indent=1, default=str)
    if args.card:
        shutil.copy(args.card, os.path.join(local, 'README.md'))
    if args.hub_repo != '-':
        from huggingface_hub import HfApi
        api = HfApi()
        print(f'pushing to https://huggingface.co/{args.hub_repo} ...')
        api.create_repo(args.hub_repo, private=args.private, exist_ok=True)
        api.upload_folder(repo_id=args.hub_repo, folder_path=local,
                          commit_message=f'{os.path.basename(args.load or args.pretrained)} step {_start_step}')
        if args.hub_tag:
            api.create_tag(args.hub_repo, tag=args.hub_tag)
    print('done')
    raise SystemExit(0)

_LIVE_H = 480                 # --video: display height in px
_LIVE_TICK = 150              # --video: characters per ticker line


def _ff_json(path):
    """ffprobe: (fps, width, height, duration s) of the first video stream; fps 0 if none."""
    r = subprocess.run(['ffprobe', '-v', 'error', '-show_entries',
                        'stream=codec_type,avg_frame_rate,width,height:format=duration',
                        '-of', 'json', path], capture_output=True, text=True,
                       stdin=subprocess.DEVNULL)
    j = json.loads(r.stdout or '{}')
    v = next((st for st in j.get('streams', []) if st.get('codec_type') == 'video'), None)
    dur = float((j.get('format') or {}).get('duration') or 0)
    if v is None:
        return 0.0, 0, 0, dur
    n, d = (v.get('avg_frame_rate') or '0/1').split('/')
    return (float(n) / float(d) if float(d) else 0.0), int(v['width']), int(v['height']), dur


def _ff_audio(path, rate, ch):
    """The soundtrack as float32 [n, ch] at `rate` Hz ([0, ch] if none)."""
    a = subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-i', path, '-vn', '-ac', str(ch),
                        '-ar', str(rate), '-f', 'f32le', '-'], capture_output=True,
                       stdin=subprocess.DEVNULL).stdout
    return np.frombuffer(a, np.float32).reshape(-1, ch)


def _ff_frames2(path, fps=2.0):
    """The model's view of a video file: frames at `fps` (2, as tools/video_prep.py stores
    them, unless --vision_hz), short side 224, centre crops, uint8 [F, 3, 224, 224]."""
    vf = f"fps={fps:g},scale='if(gt(iw,ih),-2,224)':'if(gt(iw,ih),224,-2)'"
    r = subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-i', path, '-an', '-vf', vf,
                        '-q:v', '3', '-f', 'image2pipe', '-c:v', 'mjpeg', '-'],
                       capture_output=True, stdin=subprocess.DEVNULL).stdout
    starts, k = [], r.find(b'\xff\xd8\xff')
    while k >= 0:
        starts.append(k)
        k = r.find(b'\xff\xd8\xff', k + 3)
    jpegs = [r[a:b] for a, b in zip(starts, starts[1:] + [len(r)])]
    return torch.stack([_crop224(im) for im in _decode_jpegs(jpegs, 'cpu')])


def _write_wav(path, a, rate):
    """float32 [n, ch] -> 16-bit PCM wav."""
    import wave
    with wave.open(path, 'wb') as w:
        w.setnchannels(a.shape[1])
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes((np.clip(a, -1, 1) * 32767).astype('<i2').tobytes())


def _eval_video():
    """A random held-out FineVideo video: (local row, original mp4 path or None). The row (2 fps
    frames, Mimi codes, events) is what the model sees, as in training; the original mp4 is read
    from the same hub shard for the window and the sound (None if that fails)."""
    import pyarrow.parquet as pq
    rng = random.Random()
    files = _video_files('finevideo')
    if not files:
        raise SystemExit('--video eval: no FineVideo shards under '
                         f'{_VIDEO_DATASETS["finevideo"]["dir"]}')
    while True:
        f = rng.choice(files)
        pf = pq.ParquetFile(f)
        ids = pf.read(columns=['id']).column('id').to_pylist()
        held = [k for k, v in enumerate(ids) if _id_heldout(v)]
        if not held:
            continue
        k = rng.choice(held)
        bounds = np.cumsum([0] + [pf.metadata.row_group(g).num_rows
                                  for g in range(pf.metadata.num_row_groups)])
        g = int(np.searchsorted(bounds, k, side='right')) - 1
        row = pf.read_row_group(g, columns=_VID_COLS).to_pylist()[k - bounds[g]]
        row['_file'] = f
        if args.fifo3 and args.clock_hz:     # its sidecars, and a reference training would use
            row['vcap'] = _row_vcap('finevideo', f, row['id'])
            row['align'] = _row_align('finevideo', f, row['id']) if args.speech_align else None
            if row['vcap'] is None or (args.speech_align and row['align'] is None) or \
                    _clocked3_example(row, None, math.inf) is None:
                continue
        break
    print(f'--video eval: {row["id"]} ({row.get("category")}, {row["duration"]:.0f} s) '
          f'from {os.path.basename(f)}', flush=True)
    try:
        from huggingface_hub import HfFileSystem
        print('fetching the original mp4 from the hub shard ...', flush=True)
        hub = HfFileSystem()
        with hub.open(f'datasets/HuggingFaceFV/finevideo/data/{os.path.basename(f)}', 'rb') as h:
            up = pq.ParquetFile(h)
            for ug in range(up.metadata.num_row_groups):
                js = up.read_row_group(ug, columns=['json']).column('json').to_pylist()
                hit = [i for i, j in enumerate(js)
                       if os.path.splitext((j or {}).get('original_video_filename') or '')[0]
                       == row['id']]
                if hit:
                    mp4 = up.read_row_group(ug, columns=['mp4']).column('mp4')[hit[0]].as_py()
                    path = f'/dev/shm/vla_live_{os.getpid()}.mp4'
                    with open(path, 'wb') as out:
                        out.write(mp4)
                    return row, path
        print('--video eval: not found in the hub shard; showing the 2 fps frames', flush=True)
    except Exception as e:
        print(f'--video eval: hub fetch failed ({e!r}); showing the 2 fps frames', flush=True)
    return row, None


def _video_live():
    """--generate --video: the live player (see --video)."""
    import atexit
    import matplotlib.pyplot as plt
    dev = next(model.parameters()).device
    if model.img_enc is None or model.aud_enc is None:
        raise SystemExit('--video needs a model with image and audio encoders')
    model.eval()
    tmp = []
    atexit.register(lambda: [os.path.exists(p) and os.remove(p) for p in tmp])
    ref_ids = ref_times = ref3 = None
    if args.video == 'eval':
        row, path = _eval_video()
        if path:
            tmp.append(path)
        jp = row['frames']
        frames = torch.stack([_crop224(im) for im in _decode_jpegs(jp, 'cpu')])
        codes = torch.from_numpy(np.frombuffer(row['codes'], '<i2').reshape(32, -1).copy())
        dur = float(row['duration'])
        if args.clock_hz and args.fifo3:     # each stream's reference as training places it
            ys = [y for _, y in _clocked3_example(row, None, math.inf)[1]['steps']]
            ref3 = {st: ([ys[k][st] for k in range(len(ys)) if ys[k][st] != _SIL],
                         [k / args.clock_hz for k in range(len(ys)) if ys[k][st] != _SIL])
                    for st in range(3)}
            rate = args.clock_hz
        elif args.clock_hz:      # the reference as training places it: tokens on free ticks
            ys = [y for _, y in _clocked_example(row, None, math.inf)[1]['steps']]
            at = [k for k, y in enumerate(ys) if y != _SIL]
            ref_ids, ref_times = [ys[k] for k in at], [k / args.clock_hz for k in at]
            rate = args.clock_hz
        else:
            ref_ids, ref_times = _timed_tokens(_video_events(row), _event_tokens(_video_events(row)))
            rate = len(ref_ids) / max(dur, 1e-3)
        name = f'{row["id"]}  {row.get("category") or ""}  (held-out FineVideo)'
    else:
        path = args.video
        if not os.path.exists(path):
            raise SystemExit(f'--video: no such file {path}')
        print(f'--video: preparing {path} (2 fps frames, Mimi codes) ...', flush=True)
        vfps = args.vision_hz or 2.0
        frames = _ff_frames2(path, vfps)
        codes = (torch.zeros(32, 0, dtype=torch.short) if model.audio_encoder in _WAV_ENCODERS
                 else model.aud_enc.codes(_ff_audio(path, 24000, 1)[:, 0], dev))
        dur, rate, name = _ff_json(path)[3], args.clock_hz or args.video_rate, os.path.basename(path)
    if len(frames) == 0:
        raise SystemExit('--video: no frames')
    w16 = None                   # quartznet: the clean 16 kHz sound it hears
    if model.audio_encoder in _WAV_ENCODERS:
        w16 = _row_wav('finevideo', row['_file'], row['id']) if args.video == 'eval' else None
        if w16 is None:
            w16 = (np.clip(_ff_audio(path, _QN_SR, 1)[:, 0], -1, 1) * 32767).astype(np.int16) \
                if path else np.zeros(0, np.int16)
        lat = torch.from_numpy(_qn_buffer(w16, 0, len(w16) // _QN_HOP)).to(dev)
    else:
        lat = model.aud_enc.latents(codes, dev)
    clip = _VideoClip(frames, lat, codes, [0], [0], 2.0 if args.video == 'eval' else vfps, 0.0,
                      rate, (name, '', ''))
    # what the window shows and plays: the original file, else the 2 fps frames and the sound
    # Mimi decodes from the codes
    wav = f'/dev/shm/vla_live_{os.getpid()}.wav'
    tmp.append(wav)
    if path and args.video_sound == 'original':
        _write_wav(wav, _ff_audio(path, 48000, 2), 48000)
    elif w16 is not None:       # what the model hears: the clean 16 kHz sound
        _write_wav(wav, (w16.astype(np.float32) / 32768.0)[:, None], _QN_SR)
    else:       # what the model hears: its Mimi codes decoded back to 24 kHz sound
        _write_wav(wav, model.aud_enc.audio(codes, dev)[:, None], 24000)
    if path:
        fps, w, h, d2 = _ff_json(path)
        dur = dur or d2
        W = max(2, round(w * _LIVE_H / max(h, 1) / 2) * 2)
    else:
        fps, W = 2.0, round(frames.shape[3] * _LIVE_H / frames.shape[2])
        raw = [im.permute(1, 2, 0).numpy() for im in _decode_jpegs(row['frames'], 'cpu')]
    has_sound = os.path.getsize(wav) > 1000 and (codes.shape[-1] > 0 or
                                                 (w16 is not None and len(w16) > 0))
    dur = dur or len(frames) / 2.0
    print(f'--video: {name}: {dur:.1f} s at {fps:.2f} fps, '
          f'{"one step per tick at %g Hz" % rate if args.clock_hz else "captioned at %.2f tokens/s" % rate}'
          f'{"" if has_sound else " (no sound)"}; x closes', flush=True)

    plt.style.use('dark_background')
    fig = plt.figure(figsize=(12.8, 9.0), dpi=100)
    fig.canvas.manager.set_window_title(f'vla --video  {name}')
    ax = fig.add_axes([0.01, 0.20, 0.98, 0.74])
    ax.set_axis_off()
    im = ax.imshow(np.zeros((_LIVE_H, W, 3), np.uint8), interpolation='bilinear')
    hud = ax.text(0.995, 0.99, '', transform=ax.transAxes, ha='right', va='top', fontsize=12,
                  family='monospace', color='white',
                  bbox=dict(facecolor='black', alpha=0.6, pad=3, edgecolor='none'))
    snd = ('original' if path and args.video_sound == 'original' else
           'clean 16 kHz (what the model hears)' if w16 is not None else 'Mimi (what the model hears)')
    fig.text(0.01, 0.975, f'{name}   {args.load or args.pretrained}   T={args.temperature:g}   '
             f'sound: {snd}',
             fontsize=9, family='monospace', color='0.7', va='top')
    kw = dict(fontsize=10, family='monospace', va='center', ha='left')
    S3 = model.streams == 3          # one line per stream: hears (voice), sees (image), thinks (text)
    tick_ref3 = {}
    if S3 and ref3 is not None:      # --fifo3: each stream's reference above it
        tick3 = {}
        for y_, (lab, st, col) in zip((0.163, 0.103, 0.043), (('HEAR', 1, 'white'), ('SEE', 2, 'white'),
                                                          ('THINK', 0, 'skyblue'))):
            fig.text(0.01, y_ + 0.025, 'REF', color='limegreen', **kw)
            tick_ref3[st] = fig.text(0.07, y_ + 0.025, '', color='limegreen', **kw)
            fig.text(0.01, y_, lab, color=col, **kw)
            tick3[st] = fig.text(0.07, y_, '', color=col, **kw)
        tick_gen = tick3[1]
    elif S3:
        tick3 = {}
        if ref_ids is not None:
            fig.text(0.01, 0.17, 'REF', color='limegreen', **kw)
            tick_ref = fig.text(0.07, 0.17, '', color='limegreen', **kw)
        for y_, (lab, st, col) in zip((0.125, 0.08, 0.035), (('HEAR', 1, 'white'), ('SEE', 2, 'white'),
                                                            ('THINK', 0, 'skyblue'))):
            fig.text(0.01, y_, lab, color=col, **kw)
            tick3[st] = fig.text(0.07, y_, '', color=col, **kw)
        tick_gen = tick3[1]
    elif ref_ids is not None:
        fig.text(0.01, 0.155, 'REF', color='limegreen', **kw)
        tick_ref = fig.text(0.05, 0.155, '', color='limegreen', **kw)
        fig.text(0.01, 0.09, 'VLA', color='white', **kw)
        tick_gen = fig.text(0.05, 0.09, '', color='white', **kw)
    else:
        fig.text(0.01, 0.12, 'VLA', color='white', **kw)
        tick_gen = fig.text(0.05, 0.12, '', color='white', **kw)
    _exit = [False]
    fig.canvas.mpl_connect('key_press_event',
                           lambda e: _exit.__setitem__(0, _exit[0] or e.key in ('x', 'X')))
    fig.canvas.mpl_connect('close_event', lambda e: _exit.__setitem__(0, True))
    plt.show(block=False)

    def clean(t):
        return t.replace('\n', ' / ')

    gen_done, ref_done = '', ''      # earlier plays' text; this play's is decoded whole, so a
    gen_ids, ref_now = [], []        # character split over several tokens renders correctly
    done3, gen3, n3 = {0: '', 1: '', 2: ''}, {0: [], 1: [], 2: []}, {0: -1, 1: -1, 2: -1}
    rdone3, rnow3 = {0: '', 1: '', 2: ''}, {0: [], 1: [], 2: []}    # --fifo3 references
    prompt = _prompt_ids(args.prompt)
    t_all, player, pipe, plays = time.monotonic(), None, None, 0
    try:
        while not _exit[0]:
            # one play of the video: <NUL> + prompt on fresh registers, then live captions
            if plays:
                gen_done += clean(_decode_plain(gen_ids)) + ' <NUL> '
                ref_done += clean(_decode_plain(ref_now)) + ' <NUL> '
                for st in done3:
                    done3[st] += clean(_decode_plain(gen3[st])) + ' <NUL> '
                    rdone3[st] += clean(_decode_plain(rnow3[st])) + ' <NUL> '
            gen3, rnow3, rn3 = {0: [], 1: [], 2: []}, {0: [], 1: [], 2: []}, {0: -1, 1: -1, 2: -1}
            gen_ids, ref_now = list(prompt[1:]), []
            n3 = {0: -1, 1: -1, 2: -1}
            plays += 1
            if path:
                # -nostdin and no stdin: an ffmpeg on the terminal puts the tty in raw mode
                # and, when killed at the end of a play, never restores it
                pipe = subprocess.Popen(['ffmpeg', '-nostdin', '-v', 'error', '-i', path, '-an',
                                         '-vf', f'scale={W}:{_LIVE_H}', '-f', 'rawvideo',
                                         '-pix_fmt', 'rgb24', '-'], stdin=subprocess.DEVNULL,
                                        stdout=subprocess.PIPE, bufsize=10 ** 7)
            player = subprocess.Popen(['pw-play', wav], stdin=subprocess.DEVNULL,
                                      stdout=subprocess.DEVNULL,
                                      stderr=subprocess.DEVNULL) if has_sound else None
            t0 = time.monotonic()
            dff, logits, pos, shown, nref = model.new_state(1, dev), None, 0, -1, 0
            pending = list(prompt)
            n_gen = n_ref = -1
            while not _exit[0]:
                t = time.monotonic() - t0
                if t >= dur or (args.video_seconds and time.monotonic() - t_all
                                >= args.video_seconds):
                    break
                # the model: every token due by now, each at its own media time
                with torch.no_grad():
                    while (pos + clip.phase) / rate <= t:
                        if S3:
                            if pending:
                                xin = model.expand(torch.tensor([pending.pop(0)], device=dev))
                            else:
                                prob = F.softmax(logits[0] / max(args.temperature, 1e-6), dim=-1)
                                b3 = torch.multinomial(_truncate(prob), 1)[:, 0]
                                for st in range(3):
                                    if int(b3[st]) != _NUL_ID:
                                        gen3[st].append(int(b3[st]))
                                xin = torch.where(b3 == _NUL_ID, _PAD, b3)[None]
                            img, aud = clip.grids(model, [clip.at(pos)], dev)
                            dff, o = model.step(xin, dff, img, aud)
                            logits = model.heads(o)
                            pos += 1
                            continue
                        if pending:
                            b = pending.pop(0)
                        else:
                            prob = F.softmax(logits[0] / max(args.temperature, 1e-6), dim=-1)
                            b = torch.multinomial(_truncate(prob), 1).item()
                            if b == _NUL_ID:
                                b = _PAD                # nothing said this tick
                            else:
                                gen_ids.append(b)
                                if (args.inner_voice and args.voice_drop and
                                        random.random() < args.voice_drop):
                                    b = _PAD            # said (shown) but not fed back
                        img, aud = clip.grids(model, [clip.at(pos)], dev)
                        dff, o = model.step(torch.tensor([b], device=dev), dff, img, aud)
                        logits = model.text_dec(o)
                        pos += 1
                if ref_ids is not None:
                    while nref < len(ref_ids) and ref_times[nref] <= t:
                        ref_now.append(ref_ids[nref])
                        nref += 1
                for st, (rids, rts) in (ref3 or {}).items():
                    while len(rnow3[st]) < len(rids) and rts[len(rnow3[st])] <= t:
                        rnow3[st].append(rids[len(rnow3[st])])
                # the picture: the frame due now (frames behind the clock are skipped)
                want = int(t * fps)
                if path:
                    while shown < want:
                        buf = pipe.stdout.read(W * _LIVE_H * 3)
                        if len(buf) < W * _LIVE_H * 3:
                            break
                        shown += 1
                    if shown == want:
                        im.set_data(np.frombuffer(buf, np.uint8).reshape(_LIVE_H, W, 3))
                elif want != shown and want < len(raw):
                    shown = want
                    im.set_data(raw[want])
                hud.set_text(f'{fps:.2f} fps  frame {max(shown, 0):d}\n'
                             f'{t:6.1f} / {dur:.1f} s  play {plays}')
                if S3:
                    for st in range(3):
                        if len(gen3[st]) != n3[st]:
                            n3[st] = len(gen3[st])
                            tick3[st].set_text((done3[st] + clean(_decode_plain(gen3[st])))[-_LIVE_TICK:])
                        if st in tick_ref3 and len(rnow3[st]) != rn3[st]:
                            rn3[st] = len(rnow3[st])
                            tick_ref3[st].set_text((rdone3[st] + clean(_decode_plain(rnow3[st])))[-_LIVE_TICK:])
                elif len(gen_ids) != n_gen:
                    n_gen = len(gen_ids)
                    tick_gen.set_text((gen_done + clean(_decode_plain(gen_ids)))[-_LIVE_TICK:])
                if ref_ids is not None and len(ref_now) != n_ref:
                    n_ref = len(ref_now)
                    tick_ref.set_text((ref_done + clean(_decode_plain(ref_now)))[-_LIVE_TICK:])
                fig.canvas.draw_idle()
                fig.canvas.start_event_loop(0.001)
            for p in (player, pipe):
                if p is not None and p.poll() is None:
                    p.kill()
            if args.video_seconds and time.monotonic() - t_all >= args.video_seconds:
                break
    finally:
        for p in (player, pipe):
            if p is not None and p.poll() is None:
                p.kill()
        if args.video_save:
            fig.savefig(args.video_save, dpi=100)
            print(f'saved {args.video_save}')
    print(f'--video: {plays} play(s)')
    if S3:
        for lab, st in (('HEAR', 1), ('SEE', 2), ('THINK', 0)):
            print(f'{lab}:', (done3[st] + clean(_decode_plain(gen3[st])))[-2000:])
    else:
        print('VLA:', (gen_done + clean(_decode_plain(gen_ids)))[-2000:])
    raise SystemExit(0)


if args.generate and args.video:
    _video_live()

if args.generate:
    if args.load is None and args.pretrained is None:
        print('WARNING: --generate without --load/--pretrained is running an untrained model')
    prompt = _prompt_ids(args.prompt)
    if not args.prompt_tune:
        out = model.generate(prompt, args.n, temperature=args.temperature, image=_image)
        src = args.pretrained or args.load or 'untrained'
        step = f' step {int(_loaded_ckpt["step"]):,}' if (_loaded_ckpt or {}).get('step') is not None else ''
        how = (f'{len(out)} tokens, temperature {args.temperature:g}' +
               (f', min_p {args.min_p:.3f}' if args.min_p else '') + (f', top_k {args.top_k}' if args.top_k else '') +
               (f', EMA {args.use_ema}' if args.use_ema else ', live weights') + f', seed {args.seed}')
        print(_gen_block(f'{os.path.basename(str(src))}{step}', how, prompt, out), flush=True)
        raise SystemExit(0)
    # --prompt_tune: the start state tuned on --prompt (as in --prompt_tune's TUNE), then the
    # prompt read from it; the cold continuation (zero state) with the same seed, to compare
    if len(prompt) < 3:
        raise SystemExit('--generate --prompt_tune needs a --prompt of at least two tokens')
    dev = next(model.parameters()).device
    model.eval()
    for q in model.parameters():
        q.requires_grad_(False)
    P = torch.tensor([prompt], device=dev)
    with torch.no_grad():
        h = model.new_state(1, dev)
        for t in prompt:
            h, _ = model.step(torch.tensor([t], device=dev), h)
    nat = _reg_rms(h)[0]
    seed = random.randrange(2 ** 31)
    for cap in [None] + [float(c) for c in args.prompt_tune_cap.split(',')]:
        if cap is None:
            h0, tag = None, 'cold'
        else:
            h0, log = _tune_state(P, args.prompt_tune, cap, nat)
            tag = f'tuned cap {cap:g}, prompt nats by iter {log}'
        torch.manual_seed(seed)
        out = model.generate(prompt, args.n, temperature=args.temperature, image=_image, h0=h0)
        print(f'===== {tag} =====\n{_render(prompt)} ‖ {_render(out)}\n', flush=True)
    raise SystemExit(0)

if args.vis:
    import matplotlib.pyplot as plt
    _VIS_WIN = 180                                   # ticker width in characters
    plt.style.use('dark_background')
    plt.ion()

    def _vis_keys(fig):
        """--vis keys: x exits, space pauses / resumes. Returns the state [exit, paused]."""
        st = [False, False]

        def key(e):
            if e.key in ('x', 'X'):
                st[0] = True
            elif e.key in (' ', 'space'):
                st[1] = not st[1]
        fig.canvas.mpl_connect('key_press_event', key)
        return st

    def _vis_wait(fig, st):
        """--delay between frames, then hold while paused (the window stays live)."""
        time.sleep(args.delay)
        while st[1] and not st[0] and plt.fignum_exists(fig.number):
            fig.canvas.flush_events()
            time.sleep(0.05)
if args.vis and args.vis_alt == 'default' and model.cd is None:
    print('--vis_alt default needs --convdelta; showing alt1')
if args.vis and args.vis_alt == 'default' and model.cd is not None:
    nb_ = len(model.cd)
    _VIS_ROWS = ('x', 'u', 'y', 'x′')             # vla_v594.svg pane B: in, after the convs, the read's 1x1 out, out
    _bk = [{} for _ in range(nb_)]
    for i, blk in enumerate(model.cd):
        def _blk_keep(x, st, i=i, blk=blk, fn=blk.step, mx=blk._mixed, ro=blk._read_out):
            def _mx(u):
                r = mx(u)
                _bk[i]['u'] = r
                return r

            def _ro(o, M):
                r = ro(o, M)
                _bk[i]['y'] = r
                return r
            _bk[i]['x'] = _bk[i]['u'] = x               # (u = x when the block has no convs before its memory)
            blk._mixed, blk._read_out = _mx, _ro     # the instance attributes shadow the methods
            x, st = fn(x, st)
            del blk._mixed, blk._read_out
            _bk[i]['x′'] = x
            return x, st
        blk.step = _blk_keep
    fig = plt.figure(figsize=(max(7.5, _VIS_WIN * 7 * 0.602 / 72 * 1.05), 7.6))
    _pt = args.vis_ptok
    gs = fig.add_gridspec(4, nb_ + _pt, width_ratios=[1] * nb_ + [2] * _pt, top=0.88, bottom=0.04,
                          left=0.03, right=0.99, hspace=0.30, wspace=0.08)
    axs = [fig.add_subplot(gs[r, i]) for r in range(4) for i in range(nb_)]
    ax_p = fig.add_subplot(gs[:, nb_]) if _pt else None
    for r, nm in enumerate(_VIS_ROWS):
        for i in range(nb_):
            axs[r * nb_ + i].set_title(f'block {i + 1}  {nm}', fontsize=8, pad=2)
    if ax_p is not None:
        ax_p.set_title('P(next token)', fontsize=9, pad=3)
    for ax in axs + [ax_p] * _pt:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.text(0.02, 0.008, (f'maps: std across channels at each of the {model.S}x{model.S} positions'
                           if args.vis_metric == 'std' else
                           f'maps: RMS over channels of the change from a {args.vis_ema:g}-tick running mean, '
                           f'at each of the {model.S}x{model.S} positions') + ', each map on its own min-max scale every tick', fontsize=8, color='0.7', va='bottom')
    header = fig.text(0.01, 0.99, '', family='monospace', fontsize=7, va='top', ha='left')
    PR = int(math.ceil(math.sqrt(model.vocab)))
    PC = int(math.ceil(model.vocab / PR))
    _exit = _vis_keys(fig)
    model.eval()
    dev = next(model.parameters()).device
    prompt = _prompt_ids(args.prompt)
    pending, b = list(prompt[1:]), prompt[0]
    cur = list(prompt)
    dff = model.new_state(1, dev)
    bank = _bank([_image], dev) if _image is not None else None
    imgs, img_p, nstep = [None] * len(axs), None, 0
    ema = [None] * len(axs)                          # --vis_metric dev: each map's running mean [C, S, S]
    while not _exit[0] and plt.fignum_exists(fig.number):
        with torch.no_grad():
            img = model.image_grid(_views(*bank)) if bank is not None else None
            dff, o = model.step(torch.tensor([b], device=dev), dff, img)
            prob = F.softmax(model.text_dec(o)[0] / max(args.temperature, 1e-6), dim=-1)
        nstep += 1
        if pending:
            b = pending.pop(0)
        else:
            b = int(torch.multinomial(_truncate(prob), 1).item())
            cur = (cur + [b])[-2 * _VIS_WIN:]
        for r, t in enumerate([_bk[i][nm] for nm in _VIS_ROWS for i in range(nb_)]):
            t = t[0].float()
            if args.vis_metric == 'std':
                m = t.std(dim=0).cpu().numpy()
            else:                                    # the change from the running mean, RMS over channels
                ema[r] = t.clone() if ema[r] is None else ema[r]
                m = (t - ema[r]).pow(2).mean(0).sqrt().cpu().numpy()
                ema[r].lerp_(t, 1.0 / max(args.vis_ema, 1.0))
            if imgs[r] is None:
                imgs[r] = axs[r].matshow(m, cmap=args.cmap)
                axs[r].set_xticks([])
                axs[r].set_yticks([])
            imgs[r].set_data(m)                      # each frame on its own min-max scale
            imgs[r].set_clim(float(m.min()), max(float(m.max()), float(m.min()) + 1e-6))
        pg = np.zeros(PR * PC, dtype=np.float32)
        pg[:model.vocab] = prob.cpu().numpy()
        pg = pg.reshape(PR, PC)
        if ax_p is not None:
            if img_p is None:
                img_p = ax_p.matshow(pg, cmap=args.cmap)
                ax_p.set_xticks([])
                ax_p.set_yticks([])
            img_p.set_data(pg)
            img_p.set_clim(0, float(pg.max()) or 1e-9)
        ticker = ''.join(DOT_TEXT if c in '$\\' else c for c in _render(cur))[-_VIS_WIN:]
        header.set_text(f'step {nstep:8d}  out_std ' + ' '.join(f'{float(b_["x′"].std()):.3f}' for b_ in _bk) +
                        f'  p_max {float(prob.max()):5.3f}  min_p {args.min_p:.4f}  T {args.temperature:.2f}'
                        f'\ngen: {ticker}')
        fig.canvas.draw()
        fig.canvas.flush_events()
        _vis_wait(fig, _exit)
    raise SystemExit(0)
if args.vis:
    nup = len(model.up)
    gated = list(model.gated) if model.wgate is not None else []
    nr = 1 + model.K * (1 + nup)                    # output and register rows
    rows = nr + len(gated)                           # --write_gate: a rate map per gated register
    cdv = model.cd is not None                       # --convdelta: input grid, memories, (input map)
    ci = rows                                        # its first row
    rows += (2 + bool(model.grid_hist and model.grid_a is not None)) if cdv else 0
    _cd_last = {}
    if cdv:
        _cd_fn = model._cd_in

        def _cd_keep(*a, **k):
            x = _cd_fn(*a, **k)
            _cd_last['x'] = x
            return x
        model._cd_in = _cd_keep                      # the instance attribute shadows the method

    def _mosaic(ms, ncol):
        """Equal [S, S] maps -> one array, ncol per row, NaN gaps between them."""
        S_ = ms[0].shape[0]
        nrow = -(-len(ms) // ncol)
        out = np.full((nrow * (S_ + 1) - 1, ncol * (S_ + 1) - 1), np.nan, dtype=np.float32)
        for j, m in enumerate(ms):
            r_, c_ = divmod(j, ncol)
            out[r_ * (S_ + 1):r_ * (S_ + 1) + S_, c_ * (S_ + 1):c_ * (S_ + 1) + S_] = m
        return out
    _gate_last = {}
    if gated:
        _gate_fn = model._gate

        def _gate_keep(h):
            out = _gate_fn(h)
            _gate_last.update(out)
            return out
        model._gate = _gate_keep                     # the instance attribute shadows the method
    at = model.attn
    nb = 2 if at is not None else 0                  # --attn: ring and attention strips below
    fig = plt.figure(figsize=(max(7.5, _VIS_WIN * 7 * 0.602 / 72 * 1.05), 2.6 * rows + 1.8 * nb + 1.2))
    _pt = args.vis_ptok
    _rc = 1 if (_pt or _image is not None) else 0    # the right column: the image and / or P(next token)
    gs = fig.add_gridspec(rows + nb, 1 + _rc, width_ratios=[1] + [1.5] * _rc, height_ratios=[1] * rows + [0.8] * nb,
                          top=0.84 if not nb else 0.88, bottom=0.04, left=0.03, right=0.98,
                          hspace=0.35, wspace=0.10)
    axes = [fig.add_subplot(gs[r, 0]) for r in range(rows)]
    if _image is not None:                           # the prompt image above P(next token)
        ki = max(1, rows // 3)
        ax_i = fig.add_subplot(gs[:ki if _pt else rows, 1])
        ax_i.imshow(_image.permute(1, 2, 0).numpy())
        ax_i.set_axis_off()
        ax_i.set_title(f'image  {os.path.basename(args.image)}  '
                       f'({_image.shape[2]}x{_image.shape[1]})', fontsize=9, pad=3)
        ax_p = fig.add_subplot(gs[ki:rows, 1]) if _pt else None
    else:
        ax_p = fig.add_subplot(gs[:rows, 1]) if _pt else None
    for r, ax in enumerate(axes):
        if cdv and r >= ci:
            ax.set_title(['ctx_cat grid (std over channels)',
                          f'memories: |S| per cell, blocks 1-{len(model.cd)} (3 per row)',
                          ('learned' if isinstance(getattr(model, 'grid_a', None), nn.Parameter) else 'fixed') +
                          f' input map a[j, p]: tokens t .. t-{model.grid_hist - 1} '
                          f'(4 per row; red +, blue -)'][r - ci], fontsize=9, pad=3)
            continue
        if r >= nr:
            k = gated[r - nr]
            ax.set_title(f'write gate: DFF {k + 1} rate (mean over channels; '
                         f'fixed rate 1/{model.windows[k]:g} = {1 / model.windows[k]:.4f})', fontsize=9, pad=3)
            continue
        L, k = divmod(r - 1, model.K) if r else (0, 0)
        w = (model.up_windows if L else model.windows)[k] if r else None
        ax.set_title('output' if r == 0 else
                     (f'L{L + 1} ' if nup else '') + f'DFF {k + 1}: ' +
                     ('copy (residual of the others)' if w == 1 and model.K > 1 else
                      f'{w:g}-token window'), fontsize=9, pad=3)
    if ax_p is not None:
        ax_p.set_title('P(next token)', fontsize=9, pad=3)
    ax_ring = ax_att = None
    if at is not None:
        at.keep = True
        ax_ring = fig.add_subplot(gs[rows, :])
        ax_ring.set_title(f'recall ring: {at.W} entries of {at.R}x{model.S}x{model.S} '
                          f'(oldest left, newest right; empty slots are 0)', fontsize=9, pad=3)
        ax_att = fig.add_subplot(gs[rows + 1, :])
        ax_att.set_title(f'recall attention this tick: {at.H} heads over the {at.W} slots, '
                         f'sink at the far right', fontsize=9, pad=3)
    for ax in axes + [ax_p] * _pt + [x for x in (ax_ring, ax_att) if x is not None]:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.text(0.03, 0.008, f'maps: std across the {model.n_hidden} channels at each of the '
             f'{model.S}x{model.S} positions' + ('; gate maps: mean rate, running min-max scale' if gated else ''),
             fontsize=8, color='0.7', va='bottom')
    header = fig.text(0.01, 0.99, '', family='monospace', fontsize=7, va='top', ha='left')
    PR = int(math.ceil(math.sqrt(model.vocab)))
    PC = int(math.ceil(model.vocab / PR))
    _exit = _vis_keys(fig)

    model.eval()
    dev = next(model.parameters()).device
    prompt = _prompt_ids(args.prompt)
    pending, b = list(prompt[1:]), prompt[0]
    cur = list(prompt)                               # ids so far (the ticker's tail)
    dff = model.new_state(1, dev)
    bank = _bank([_image], dev) if _image is not None else None
    imgs, vmax, vmin, img_p, nstep = [None] * rows, [None] * rows, [None] * rows, None, 0
    img_ring = img_att = None
    rmax = None
    while not _exit[0] and plt.fignum_exists(fig.number):
        with torch.no_grad():
            img = model.image_grid(_views(*bank)) if bank is not None else None
            dff, o = model.step(torch.tensor([b], device=dev), dff, img)
            prob = F.softmax(model.text_dec(o)[0] / max(args.temperature, 1e-6), dim=-1)
        nstep += 1
        if pending:
            b = pending.pop(0)
        else:
            b = int(torch.multinomial(_truncate(prob), 1).item())
            cur = (cur + [b])[-2 * _VIS_WIN:]
        regs = model.all_regs(dff)
        maps = [o] + (list(regs.chunk(model.K * (1 + nup), dim=1)) if model.K else [])
        maps += [_gate_last[k] for k in gated]
        for r, t in enumerate(maps):
            m = (t[0].mean(dim=0) if r >= nr else t[0].std(dim=0)).float().cpu().numpy()
            vmax[r] = float(m.max()) if vmax[r] is None else max(float(m.max()), 0.98 * vmax[r])
            if imgs[r] is None:
                imgs[r] = axes[r].matshow(m, cmap=args.cmap)
                axes[r].set_xticks([])
                axes[r].set_yticks([])
            imgs[r].set_data(m)
            if r >= nr:                              # gate rates: a running min-max scale
                vmin[r] = float(m.min()) if vmin[r] is None else min(float(m.min()), vmin[r] + 0.02 * (vmax[r] - vmin[r]))
                imgs[r].set_clim(vmin[r], max(vmax[r], vmin[r] + 1e-6))
            else:
                imgs[r].set_clim(0.0, vmax[r] or 1e-9)
        if cdv:                                      # --convdelta rows
            mos = [_cd_last['x'][0].float().std(dim=0).cpu().numpy()]   # the ctx_cat grid, std over channels
            off = model.hist_ch
            mem = []
            for blk in model.cd:
                nm = blk.H * blk.d * blk.d
                mem.append(dff[0, off:off + nm].float().pow(2).sum(0).sqrt().cpu().numpy())
                off += blk.state_ch
            mos.append(_mosaic(mem, 3))
            if model.grid_hist and model.grid_a is not None:
                mos.append(_mosaic(list(model.grid_a.detach().float().cpu().numpy()), 4))
            for j, m in enumerate(mos):
                r = ci + j
                sym = j == 2
                hi = float(np.nanmax(np.abs(m))) if sym else float(np.nanmax(m))
                vmax[r] = hi if vmax[r] is None or sym else max(hi, 0.98 * vmax[r])
                if imgs[r] is None:
                    imgs[r] = axes[r].matshow(m, cmap='RdBu_r' if sym else args.cmap)
                    axes[r].set_xticks([])
                    axes[r].set_yticks([])
                imgs[r].set_data(m)
                imgs[r].set_clim(-vmax[r] if sym else 0.0, vmax[r] or 1e-9)
        pg = np.zeros(PR * PC, dtype=np.float32)
        pg[:model.vocab] = prob.cpu().numpy()
        pg = pg.reshape(PR, PC)
        if ax_p is not None:
            if img_p is None:
                img_p = ax_p.matshow(pg, cmap=args.cmap)
                ax_p.set_xticks([])
                ax_p.set_yticks([])
            img_p.set_data(pg)
            img_p.set_clim(0, float(pg.max()) or 1e-9)
        extra = ''
        if at is not None:
            ring = dff[0, model.ring_off:].reshape(at.W, at.E).T.float().cpu().numpy()
            a = float(np.abs(ring).max())
            rmax = a if rmax is None else max(a, 0.98 * rmax)
            if img_ring is None:
                img_ring = ax_ring.imshow(ring, cmap='RdBu_r', aspect='auto', interpolation='nearest')
            img_ring.set_data(ring)
            img_ring.set_clim(-(rmax or 1e-9), rmax or 1e-9)
            p = at.last_p[0].float().cpu()                     # [H, W+1]
            if img_att is None:
                img_att = ax_att.imshow(p.numpy(), cmap=args.cmap, aspect='auto', interpolation='nearest')
            img_att.set_data(p.numpy())
            img_att.set_clim(0.0, float(p.max()) or 1e-9)
            eff = float((-(p * p.clamp(min=1e-30).log()).sum(-1)).exp().mean())
            nfill = int((dff[0, model.ring_off:].reshape(at.W, at.E).abs().amax(-1) > 0).sum())
            extra = (f'  ring {nfill:4d}/{at.W}  sink {float(p[:, -1].mean()):5.3f}  '
                     f'slots read {eff:6.1f}')
        if gated:
            extra += '  gate ' + ' '.join(f'{float(_gate_last[k].mean()):.4f}/{float(_gate_last[k].std()):.4f}'
                                          for k in gated)
        ticker = ''.join(DOT_TEXT if c in '$\\' else c for c in _render(cur))[-_VIS_WIN:]
        header.set_text(f'step {nstep:8d}  reg_std {float(regs.std()) if model.K or cdv else 0:6.4f}  reg_max '
                        f'{float(regs.abs().max()) if model.K or cdv else 0:7.3f}  p_max {float(prob.max()):5.3f}  '
                        f'min_p {args.min_p:.4f}  T {args.temperature:.2f}{extra}\ngen: {ticker}')
        fig.canvas.draw()
        fig.canvas.flush_events()
        _vis_wait(fig, _exit)
    raise SystemExit(0)

def _stream_xy(x, y, kin, kout, video):
    """--streams 3: one-stream inputs / targets x, y [B], the kinds of their ticks kin (x's)
    and kout (y's; 0 silent, 1 speech, 2 activity), and video [B] bool -> X, Y [B, 3] for the
    text, voice and image streams. A text row's word is the text stream's: voice and image read
    _PAD and target <NUL>. A video row's caption word is voice's (speech) or image's (activity):
    the other stream reads _PAD and targets <NUL>, and text reads _PAD with no target (-100; the
    caller feeds it the inner voice, the model's own last text word). _NULL blinks all three."""
    st_in = torch.where(video, torch.where(kin > 0, kin, -1), 0)
    st_out = torch.where(video, torch.where(kout > 0, kout, -1), 0)
    X = torch.stack([torch.where(st_in == k, x, _PAD) for k in range(3)], dim=1)
    X = torch.where((x == _NULL)[:, None], _NULL, X)
    Y = torch.stack([torch.where(st_out == 0, y, -100)] +
                    [torch.where(st_out == k, y, _NUL_ID) for k in (1, 2)], dim=1)
    return X, Y


# ── held-out eval ─────────────────────────────────────────────────────────────
# Each held-out set is built once and reused, so successive EVAL lines differ only by the
# weights. Every eval runs on a fresh state and restores the training state afterwards.

_eval_docs_cache = {}        # corpus -> [[(x, y), ...], ...]
_eval_imgs = {}              # image corpus -> [uint8 image] aligned with its eval docs
_eval_meta = {}              # image corpus -> [(id, class, caption)] aligned likewise
_eval_vids = {}              # video corpus -> [_VideoClip] aligned with its eval docs
_eval_results = {}           # corpus[~kind] -> last result, for --eval's table / JSON
_eval_failed = {}            # corpus -> True once it has raised


def _eval_corpus_names():
    names = args.eval_corpora.split(',') if args.eval_corpora else dict.fromkeys(n for n, _ in _MIX)
    return [c.strip() for c in names if c.strip()]


def _eval_source(name):
    """(repo, config, split, column) of a corpus's held-out set; a name not in the table is
    taken as a hub repo id with a 'validation' split."""
    if name not in _TEXT_DATASETS:
        return name, None, 'validation', 'text'
    hf, cfg, split, col = _TEXT_DATASETS[name]
    held = _EVAL_SPLITS.get(name, split)
    if isinstance(held, tuple):
        hf, cfg, split = held
    else:
        split = held
    return hf, cfg, split, col


def _build_image_eval(corpus):
    """--eval_docs held-out captions of an image corpus with their images, sorted by length:
    the first held-out row of each of --eval_docs files spread over the (sorted) shards, or,
    when there are fewer files, the first ceil(--eval_docs / files) of every file.
    eval_group0 corpora look only in row group 0 (their eval set as first defined)."""
    import pyarrow.parquet as pq
    cfg = _IMAGE_DATASETS[corpus]
    files = sorted(glob.glob(os.path.join(cfg['dir'], '*.parquet')))
    items = []
    per = max(1, math.ceil(args.eval_docs / max(1, len(files))))
    for f in files[::max(1, len(files) // max(1, args.eval_docs))]:
        pf, got = pq.ParquetFile(f), 0
        for g in range(1 if cfg.get('eval_group0') else pf.metadata.num_row_groups):
            for r in pf.read_row_group(g, columns=['image', 'id', 'class',
                                                   *_caption_cols(cfg)]).to_pylist():
                cap = _caption_of(r, cfg)
                if cap and _id_heldout(r['id']) and got < per:
                    items.append((clip_text(cap)[:_EVAL_MAXLEN], _decode_image(r),
                                  (r['id'], r['class'], cap)))
                    got += 1
            if got >= per or len(items) >= args.eval_docs:
                break
        if len(items) >= args.eval_docs:
            break
    items.sort(key=lambda it: len(it[0]))
    _eval_imgs[corpus] = [it[1] for it in items]
    _eval_meta[corpus] = [it[2] for it in items]
    docs = [it[0] for it in items]
    print(f'eval set: {corpus} {len(docs)} held-out captions with images from {len(files)} '
          f'files, {sum(len(d) for d in docs)} tokens', flush=True)
    return docs


def _clip_of(r, m, dev):
    """A video row and its example's media (see _video_example) -> a _VideoClip: centre-crop
    frames on the CPU, the sound on dev."""
    frames = torch.stack([_crop224(im) for im in _decode_jpegs(m['jpegs'], 'cpu')])
    if model.audio_encoder in _WAV_ENCODERS:
        lat = torch.from_numpy(m['wav']).to(dev)
    elif model.aud_enc is not None:
        lat = model.aud_enc.latents(m['codes'], dev)
    else:
        lat = torch.zeros(_AUD_DIM, m['codes'].shape[1], device=dev)
    span = max(m['t1'] - m['t0'], 1e-3)
    ref = ' '.join(t for _, _, _, t in json.loads(r['events']))
    clip = _VideoClip(frames, lat, m['codes'], m['fi'], m['ai'], m['fps'], m['t0'],
                      args.clock_hz or m['n'] / span, (r['id'], r.get('category') or '', ref))
    clip.kind = m.get('kind')       # --clock_hz: speech / activity per tick (EVALS)
    clip.f0, clip.a0 = m['f0'], m['a0']       # first frame / grid cell kept (the GEN window)
    return clip


def _gen_clip(corpus, rng):
    """A random held-out video of a local video corpus for the GEN window -- a fresh one each
    refresh, not the eval set -- as (steps, clip), its window starting at a random event (a
    fresh state, as training starts one); None if none was found."""
    import pyarrow.parquet as pq
    held = _VIDEO_DATASETS[corpus].get('eval') is None
    files = _video_files(corpus, 'eval')
    if model.audio_encoder in _WAV_ENCODERS:
        files = [f for f in files if os.path.exists(_sidecar_path(corpus, f) or '')]
    if args.fifo3:
        files = [f for f in files if os.path.exists(_vcap_path(corpus, f) or '')]
    if args.speech_align:
        files = [f for f in files if os.path.exists(_align_path(corpus, f) or '')]
    for _ in range(8):
        if not files:
            return None
        f = rng.choice(files)
        pf = pq.ParquetFile(f)
        ids = pf.read(columns=['id']).column('id').to_pylist()
        pick = [k for k, v in enumerate(ids) if not held or _id_heldout(v)]
        if not pick:
            continue
        k = rng.choice(pick)
        bounds = np.cumsum([0] + [pf.metadata.row_group(g).num_rows
                                  for g in range(pf.metadata.num_row_groups)])
        g = int(np.searchsorted(bounds, k, side='right')) - 1
        r = pf.read_row_group(g, columns=_VID_COLS).to_pylist()[k - bounds[g]]
        if model.audio_encoder in _WAV_ENCODERS:
            r['wav'] = _row_wav(corpus, f, r['id'])
            if r['wav'] is None:
                continue
        if args.fifo3:
            r['vcap'] = _row_vcap(corpus, f, r['id'])
            if r['vcap'] is None:
                continue
        if args.speech_align:
            r['align'] = _row_align(corpus, f, r['id'])
            if r['align'] is None:
                continue
        ex = _video_example(r, rng, maxspan=_GENV_SPAN)
        if ex is None or _ntok(ex[1]['steps']) < _VID_EVAL_MINTOK:
            continue
        return ex[1]['steps'], _clip_of(r, ex[1], next(model.parameters()).device)
    return None


def _timed_text(ids, ticks, t0, rate, limit, every=None):
    """Token ids, each at tick k = media time t0 + k / rate -> their text with a [Ns] mark
    before the first token of each `every` seconds, cut once about `limit` characters of text
    (marks not counted) are out."""
    every = every or _GENV_MARK
    segs, n = [], 0
    for y, k in zip(ids, ticks):
        if n >= limit:
            break
        m = int((t0 + k / rate) // every)
        if not segs or segs[-1][0] != m:
            segs.append((m, []))
        segs[-1][1].append(y)
        n += len(_decode_plain([y]))
    return ' '.join(f'[{m * every:.0f}s] ' + _decode_plain(ys).replace(chr(10), ' / ').strip()
                    for m, ys in segs)


def _build_video_eval(corpus):
    """Up to _VID_EVAL_CLIPS held-out videos of a video corpus (its eval files spread evenly,
    else the id-hash held-out rows of the train files in name order, so the set is stable as
    prep adds files), each the opening window of at most _VID_EVAL_MAXLEN tokens (see
    _video_example), with its frames (centre crops) and Mimi latents, sorted by length. Only
    the row groups holding a chosen row are read."""
    import pyarrow.parquet as pq
    cfg = _VIDEO_DATASETS[corpus]
    files = _video_files(corpus, 'eval')
    held = cfg.get('eval') is None
    want = min(args.eval_docs, _VID_EVAL_CLIPS)
    if not held:
        files = files[::max(1, len(files) // want)]
    per = 1 << 30 if held else max(1, math.ceil(want / max(1, len(files))))
    dev = next(model.parameters()).device
    items, no_wav = [], 0
    for f in files:
        if len(items) >= want:
            break
        pf = pq.ParquetFile(f)
        ids = pf.read(columns=['id']).column('id').to_pylist()
        pick = [k for k, v in enumerate(ids) if not held or _id_heldout(v)][:per]
        bounds = np.cumsum([0] + [pf.metadata.row_group(g).num_rows
                                  for g in range(pf.metadata.num_row_groups)])
        for g in sorted({int(np.searchsorted(bounds, k, side='right')) - 1 for k in pick}):
            rows = pf.read_row_group(g, columns=_VID_COLS).to_pylist()
            for k in pick:
                if not bounds[g] <= k < bounds[g + 1] or len(items) >= want:
                    continue
                r = rows[k - bounds[g]]
                if model.audio_encoder in _WAV_ENCODERS:
                    r['wav'] = _row_wav(corpus, f, r['id'])
                    if r['wav'] is None:
                        no_wav += 1
                        continue
                if args.fifo3:
                    r['vcap'] = _row_vcap(corpus, f, r['id'])
                    if r['vcap'] is None:
                        no_wav += 1
                        continue
                if args.speech_align:
                    r['align'] = _row_align(corpus, f, r['id'])
                    if r['align'] is None:
                        no_wav += 1
                        continue
                ex = _video_example(r, None, maxtok=min(_EVAL_MAXLEN, _VID_EVAL_MAXLEN),
                                    maxspan=_VID_EVAL_SPAN if args.clock_hz else _VID_MAXSPAN)
                if ex is None or _ntok(ex[1]['steps']) < _VID_EVAL_MINTOK:
                    continue
                text, m = ex
                clip = _clip_of(r, m, dev)
                if model.audio_encoder in _WAV_ENCODERS:
                    clip.precompute_audio(model, dev)
                items.append((m['steps'], clip))
    items.sort(key=lambda it: len(it[0]))
    _eval_vids[corpus] = [it[1] for it in items]
    docs = [it[0] for it in items]
    print(f'eval set: {corpus} {len(docs)} held-out videos from {len(files)} files, '
          f'{sum(len(d) for d in docs)} tokens', flush=True)
    if no_wav:
        print(f'WARNING: eval set {corpus}: {no_wav} held-out videos skipped, their sidecar '
              f'sound / visual captions are not there yet (the set differs from a full corpus\'s)', flush=True)
    return docs


def _build_eval_docs(corpus):
    """The first --eval_docs held-out documents of `corpus`, framed like training clips,
    clipped to _EVAL_MAXLEN, sorted by length."""
    from datasets import load_dataset
    if corpus in _IMAGE_DATASETS:
        return _build_image_eval(corpus)
    if corpus in _VIDEO_DATASETS:
        return _build_video_eval(corpus)
    hf, cfg, split, col = _eval_source(corpus)
    hashed = corpus in _HASH_HOLDOUT
    if corpus in _LOCAL_PARQUET:
        hf = _LOCAL_PARQUET[corpus]
        rows = load_dataset('parquet', data_files={'train': _local_files(corpus)}, split='train', streaming=True)
    elif hashed and corpus in _HUB_SUBSET:
        files = _hub_subset_files(corpus)
        files = files[:args.shards] if args.shards else files    # the training subset
        rows = load_dataset('parquet', data_files={'train': files}, split='train', streaming=True)
    else:
        if not hashed and corpus not in _EVAL_SPLITS:
            print(f'WARNING: no held-out split configured for "{corpus}"; scoring "{split}"')
        stream = (hashed or args.streaming or corpus in _STREAM_EVAL) and '[' not in split
        rows = load_dataset(hf, cfg, split=split, streaming=stream)
    print(f'eval set: {corpus} ({hf}' + (f' [{cfg}]' if cfg else '') +
          (f', hashed 1/{_HOLDOUT_MOD}' if hashed else f' {split}') + ') ...', flush=True)
    docs, seen = [], 0
    for ex in rows:
        seen += 1
        text = _corpus_text(corpus, ex) if corpus in _TEXT_DATASETS else ex.get(col, '') or ''
        if not text.strip() or (hashed and not _is_heldout(text)):
            continue
        steps = clip_text(text.split(_PIECE_SEP)[0])      # a row of pieces: its first
        if len(steps) >= _eval_minlen(corpus):
            docs.append(steps[:_EVAL_MAXLEN])
        if len(docs) >= args.eval_docs:
            break
    docs.sort(key=len)
    print(f'eval set: {len(docs)} documents, {sum(len(d) for d in docs)} tokens '
          f'(scanned {seen})', flush=True)
    return docs


def _eval_docs(corpus):
    if corpus not in _eval_docs_cache:
        _eval_docs_cache[corpus] = _build_eval_docs(corpus)
    return _eval_docs_cache[corpus]


def _doc_tokens(d):
    """An eval document as its token list, _NULL first."""
    return [x for x, _ in d] + [d[-1][1]]


class _EvalState:
    """Context manager: eval mode on a fresh state, training state and mode restored."""

    def __enter__(self):
        self.dff, self.was = model.dff, model.training
        model.eval()

    def __exit__(self, *exc):
        model.dff = self.dff
        model.train(self.was)


def _batches(rows):
    """[(inputs, targets)] -> padded (X, Y, M) device tensors per _EVAL_BATCH chunk."""
    dev = next(model.parameters()).device
    for c in range(0, len(rows), _EVAL_BATCH):
        chunk = rows[c:c + _EVAL_BATCH]
        B, T = len(chunk), max(len(xs) for xs, _ in chunk)
        shp = (B, T, 3) if isinstance(chunk[0][1][0], tuple) else (B, T)   # --fifo3 clips
        X = torch.zeros(shp, dtype=torch.long)
        Y = torch.zeros(shp, dtype=torch.long)
        M = torch.zeros((B, T), dtype=torch.bool)
        for r, (xs, ys) in enumerate(chunk):
            X[r, :len(xs)] = torch.tensor(xs)
            Y[r, :len(ys)] = torch.tensor(ys)
            M[r, :len(xs)] = True
        yield chunk, X.to(dev), Y.to(dev), M.to(dev)


def _doc_rows(docs):
    return [([x for x, _ in d], [y for _, y in d]) for d in docs]


_band_cache = {}


def _token_bands(dev):
    """[V] long: each token id's --eval_bands band by frequency rank over the held-out
    targets of every eval corpus; ids never seen fall in the rarest band."""
    if 'b' not in _band_cache:
        cnt = collections.Counter()
        for c in _eval_corpus_names():
            for d in _eval_docs(c) or []:
                cnt.update(v for _, y in d for v in (y if isinstance(y, tuple) else (y,)))
        V = max(model.vocab, max(cnt) + 1 if cnt else 1)
        edges = [int(e) for e in args.eval_bands.split(',') if e.strip()]
        band = torch.full((V,), len(edges), dtype=torch.long)
        for r, (tid, _) in enumerate(cnt.most_common()):
            band[tid] = sum(r >= e for e in edges)
        _band_cache['b'] = band
        print(f'--eval_bands: ranks from {sum(cnt.values())} held-out tokens, {len(cnt)} '
              f'distinct; edges {edges}', flush=True)
    return _band_cache['b'].to(dev)


def _score3f_tick(X3, Y3, video, free, own3, img, aud, Mt3, Mnt3, nul3, kce, kn, gen, bands):
    """--fifo3, one eval tick: X3, Y3 [B, 3] the streams' inputs and targets (the dataset's),
    Mt3 / Mnt3 [B, 3] bool their word / <NUL> targets; own3 [B, 3] each stream's sample at the
    last tick. free (EVALF): every stream reads its own last sample instead (no word after its
    own <NUL>), as in the live demo. -> (summed word loss [B], words [B], largest word loss
    [B], this tick's samples [B, 3] or None). Per-stream word loss (kce / kn: 1 voice, 2 image,
    3 text), <NUL> statistics (nul3 by stream) and bands = (band_of, bsum, bcnt) accumulate."""
    B = X3.shape[0]
    if free and own3 is not None and video:
        X3 = torch.where(X3 == _NULL, X3, torch.where(own3 == _NUL_ID, _PAD, own3))
    logits, _ = model(X3, img=img, aud=aud)                       # [B, 3, V]
    V = logits.shape[-1]
    samp = None
    if free and video:
        samp = torch.multinomial(_truncate(F.softmax(logits.float().view(-1, V), dim=-1)), 1,
                                 generator=gen).view(B, 3)
    ce3 = F.cross_entropy(logits.view(-1, V), Y3.clamp(min=0).view(-1), reduction='none').view(B, 3)
    ce3 = torch.where(torch.isfinite(ce3), ce3, torch.full_like(ce3, 1e30))
    w = Mt3.float()
    if video:
        pn = F.softmax(logits.float(), dim=-1)[:, :, _NUL_ID]     # [B, 3]
        for kk, st in ((1, 1), (2, 2), (3, 0)):
            kce[kk] += float((ce3[:, st].clamp(max=30) * Mt3[:, st]).sum())
            kn[kk] += int(Mt3[:, st].sum())
            d = nul3[st]
            d['ce'] += float((ce3[:, st].clamp(max=30) * Mnt3[:, st]).sum())
            d['n'] += int(Mnt3[:, st].sum())
            d['p_nul'] += float((pn[:, st] * Mnt3[:, st]).sum())
            d['p_tok'] += float((pn[:, st] * Mt3[:, st]).sum())
            d['n_tok'] += int(Mt3[:, st].sum())
    if bands is not None:
        band_of, bsum, bcnt = bands
        oh = F.one_hot(band_of[Y3.clamp(0, band_of.numel() - 1)], bsum.shape[1]).float() * w[..., None]
        bsum += (oh * ce3[..., None]).sum(1)
        bcnt += oh.sum(1)
    return (ce3 * w).sum(1), w.sum(1), (ce3 * w).max(1).values, samp


def _score3_tick(x, y, Kd, t, video, free, own3, img, aud, Mt, Mnt, nul3, gen):
    """--streams 3, one eval tick: x, y [B] one-stream input / target, Kd [B, T] tick kinds
    (None: text docs), video: the rows are clips, own3 [B, 3] each stream's sample at the last
    tick (None at the first). Training's streams (see _stream_xy); a clip's text stream reads its
    own word, and free (EVALF) every stream reads its own (no word after a <NUL>). -> (loss [B]
    of the word y in the stream that owns it, this tick's samples [B, 3]); the voice / image
    <NUL> statistics of clips accumulate in nul3."""
    B = x.shape[0]
    z = torch.zeros_like(x)
    kout = Kd[:, t] if Kd is not None else z
    kin = Kd[:, t - 1] if Kd is not None and t else z
    vid = torch.full((B,), bool(video), dtype=torch.bool, device=x.device)
    X3, Y3 = _stream_xy(x, y, kin, kout, vid)
    if own3 is not None and video:
        fed = torch.where(own3 == _NUL_ID, _PAD, own3)
        if free:                       # EVALF: every stream its own
            X3 = torch.where(X3 == _NULL, X3, fed)
        else:                          # the inner voice
            X3[:, 0] = torch.where(X3[:, 0] == _PAD, fed[:, 0], X3[:, 0])
    logits, _ = model(X3, img=img, aud=aud)                       # [B, 3, V]
    V = logits.shape[-1]
    samp = None
    if video:
        samp = torch.multinomial(_truncate(F.softmax(logits.float().view(-1, V), dim=-1)), 1,
                                 generator=gen).view(B, 3)
    ce3 = F.cross_entropy(logits.view(-1, V), Y3.view(-1), reduction='none').view(B, 3)
    st = torch.where(vid, kout.clamp(min=0), 0)                   # the stream y belongs to
    ce = ce3.gather(1, st[:, None])[:, 0]
    if video:
        pn = F.softmax(logits.float(), dim=-1)[:, :, _NUL_ID]     # [B, 3]
        for k in (1, 2):
            isn = (Y3[:, k] == _NUL_ID) & (Mt | Mnt)
            tok = Mt & (kout == k)
            d = nul3[k]
            d['ce'] += float((ce3[:, k].clamp(max=30) * isn).sum())
            d['n'] += int(isn.sum())
            d['p_nul'] += float((pn[:, k] * isn).sum())
            d['p_tok'] += float((pn[:, k] * tok).sum())
            d['n_tok'] += int(tok.sum())
    return ce, samp


def _score(step, corpus, docs, imgs=None, tag=None, clips=None, bands=True, free=False):
    """EVAL (clean / median / runaway%) and EVALB (loss by frequency band) lines, tagged
    `tag` (default corpus). imgs: one image per doc, seen through a fresh random crop every
    token from a fixed-seed generator, so successive evals see the same crops. clips: one
    _VideoClip per doc, its frame and sound at each step (blanked where it is blind / deaf).
    Every row starts from zeroed registers, whatever --continuous says. free (video): every
    input after the first tick is the model's own last word (no word after its own <NUL>), as in
    the live demo;
    only the EVALF line (speech / activity loss) is written."""
    tag = tag or corpus
    t0 = time.time()
    dev = next(model.parameters()).device
    band_of = _token_bands(dev) if args.eval_bands else None
    nb = int(band_of.max()) + 1 if band_of is not None else 0
    per_doc, bad_doc, band_sum, band_cnt = [], [], [], []
    nul = dict(ce=0.0, n=0, p_tok=0.0, n_tok=0, p_nul=0.0)    # --clock_hz: the <NUL> targets
    nul3 = {k: dict(ce=0.0, n=0, p_tok=0.0, n_tok=0, p_nul=0.0) for k in (0, 1, 2)}  # by stream
    # EVALS: loss / count by tick kind (1 speech, 2 activity; --fifo3 by stream: 1 voice,
    # 2 image, 3 text)
    kce, kn = [0.0, 0.0, 0.0, 0.0], [0, 0, 0, 0]
    tv = None                                # --target_vocab: EVALTV sums (GPU tensors)
    f3 = False                               # --fifo3 clips: three targets per tick
    with _EvalState(), torch.no_grad():
        c = 0
        gen = torch.Generator(device=dev).manual_seed(1234)
        for chunk, X, Y, M in _batches(_doc_rows(docs)):
            B, T = X.shape[:2]
            f3 = X.dim() == 3
            if f3:                           # per stream: word targets, <NUL> targets
                M3, Mn3 = M[..., None] & (Y != _NUL_ID), M[..., None] & (Y == _NUL_ID)
                n3 = torch.zeros(B, device=X.device)
                Mn = None
            # every loss below is over caption tokens only; <NUL> targets are summed apart
            Mn = M & (Y == _NUL_ID) if _NUL_ID is not None and not f3 else None
            if Mn is not None:
                M = M & ~Mn
            if not f3:
                M = M & (Y >= 0)             # --inner_voice: a silent tick (-100) has no target
            TM = None                        # --target_vocab: the scored word targets (whole document known)
            if _TV_SRC and not f3 and model.streams == 1:
                TM = _tv_mask(X, Y, model.vocab, tail_cont=False) & M
                if tv is None:
                    tv = {k: torch.zeros((), device=X.device, dtype=torch.float64)
                          for k in ('n_ok', 'ce_ok', 'ce_okr', 'n_rare', 'ce_rare')}
            own = None                       # --inner_voice: the token sampled at the last tick
            own3 = None                      # --streams 3: each stream's sample at the last tick
            bank = _bank(imgs[c:c + B], dev) if imgs is not None else None
            cb = clips[c:c + B] if clips is not None else None
            c += B
            if cb is not None:
                see, hear = cb[0].see and model.img_width, cb[0].hear and model.aud_width
                if hear and model.audio_encoder not in _WAV_ENCODERS:
                    Tm = max(1, max(v.lat.shape[1] for v in cb))
                    lat = torch.zeros(B, _AUD_DIM, Tm, device=dev)
                    for r, v in enumerate(cb):
                        lat[r, :, :v.lat.shape[1]] = v.lat
                heard, agrid = [-1] * B, None    # quartznet: each clip's precomputed grids
                wbuf = None                      # ... or, not precomputed, the sound buffers
                if hear and model.audio_encoder in _WAV_ENCODERS and \
                        any(v._agrid is None for v in cb):
                    wbuf = torch.zeros(B, max(v.lat.shape[0] for v in cb), dtype=torch.int16,
                                       device=dev)
                    for r, v in enumerate(cb):
                        wbuf[r, :v.lat.shape[0]] = v.lat
                last = [len(v.fi) - 1 for v in cb]
                shown, grid = [-1] * B, None     # the encoder runs only when a frame changes
            Kd = None
            if cb is not None and all(getattr(v, 'kind', None) for v in cb):
                Kd = torch.zeros((B, T), dtype=torch.long, device=dev)
                for r, v in enumerate(cb):
                    Kd[r, :len(v.kind)] = torch.tensor(v.kind[:T], device=dev)
            model.dff = None
            rs = torch.zeros(B, device=dev)
            bad = torch.zeros(B, dtype=torch.bool, device=dev)
            if nb:
                bsum = torch.zeros(B, nb, device=dev)
                bcnt = torch.zeros(B, nb, device=dev)
            with (model.replay(X) if bank is None and cb is None and not free and not args.inner_voice
                  else contextlib.nullcontext()):
                for t in range(T):
                    img = model.image_grid(_views(*bank, gen)) if bank is not None else None
                    aud = None
                    if cb is not None:
                        if see:
                            fis = [v.fi[min(t, last[r])] for r, v in enumerate(cb)]
                            ch = [r for r in range(B) if fis[r] != shown[r]]
                            if ch:
                                g = model.image_grid(_norm_u8(torch.stack(
                                    [cb[r].frames[fis[r]] for r in ch]).to(dev)))
                                if grid is None:
                                    grid = g.new_zeros((B,) + tuple(g.shape[1:]))
                                grid[ch] = g
                                for r in ch:
                                    shown[r] = fis[r]
                            img = grid
                        if hear:
                            ais = [v.ai[min(t, last[r])] for r, v in enumerate(cb)]
                            if model.audio_encoder not in _WAV_ENCODERS:
                                aud = model.audio_grid(lat, torch.tensor(ais, device=dev))
                            else:
                                ch = [r for r in range(B) if ais[r] != heard[r]]
                                if ch:
                                    if wbuf is None:
                                        g = torch.cat([cb[r].aud_at(model, ais[r], dev) for r in ch])
                                    else:            # a grid per tick: every changed row at once
                                        g = model.audio_grid(wbuf[ch], torch.tensor(
                                            [float(ais[r]) for r in ch], device=dev))
                                    if agrid is None:
                                        agrid = g.new_zeros((B,) + tuple(g.shape[1:]))
                                    agrid[ch] = g
                                    for r in ch:
                                        heard[r] = ais[r]
                                aud = agrid
                    xt = X[:, t]
                    if f3:
                        ce, nw, cmax, own3 = _score3f_tick(
                            X[:, t], Y[:, t], cb is not None, free, own3, img, aud, M3[:, t],
                            Mn3[:, t], nul3, kce, kn, gen, (band_of, bsum, bcnt) if nb else None)
                        rs += ce
                        n3 += nw
                        bad |= cmax > _EVAL_THRESH
                        continue
                    if model.streams == 3:
                        ce = _score3_tick(X[:, t], Y[:, t], Kd, t, cb is not None, free, own3,
                                          img, aud, M[:, t], Mn[:, t], nul3, gen)
                        own3 = ce[1]
                        ce = ce[0]
                    elif free and own is not None:     # EVALF: every word is the model's own
                        xt = torch.where((xt >= 0) | (xt == _PAD), own, xt)
                        if _NUL_ID is not None:      # ... and after its own <NUL>, no word
                            xt = torch.where(xt == _NUL_ID, _PAD, xt)
                    elif args.inner_voice and own is not None:   # after a silent tick: its own token
                        fb = xt == _PAD
                        if args.voice_drop:
                            fb &= torch.rand(xt.shape, device=dev, generator=gen) >= args.voice_drop
                        xt = torch.where(fb, own, xt)
                    if model.streams == 1:
                        logits, _ = model(xt, img=img, aud=aud)
                        if args.inner_voice or free:
                            own = torch.multinomial(_truncate(F.softmax(logits.float(), dim=-1)), 1,
                                                    generator=gen)[:, 0]
                        ce = F.cross_entropy(logits, Y[:, t], reduction='none')
                    if TM is not None:       # EVALTV: full and scored-token softmax on scored targets, the rest
                        tm, rm = TM[:, t], M[:, t] & ~TM[:, t]
                        lg = logits.float()
                        okm = _tv_sets(lg.shape[-1], lg.device)['ok']
                        cer = ce.float() - (torch.logsumexp(lg, -1) - torch.logsumexp(
                            lg.masked_fill(~okm, float('-inf')), -1))
                        cec = torch.nan_to_num(ce.float(), nan=30.0, posinf=30.0).clamp(max=30)
                        cer = torch.nan_to_num(cer, nan=30.0, posinf=30.0).clamp(max=30)
                        tv['n_ok'] += tm.sum()
                        tv['ce_ok'] += (cec * tm).sum()
                        tv['ce_okr'] += (cer * tm).sum()
                        tv['n_rare'] += rm.sum()
                        tv['ce_rare'] += (cec * rm).sum()
                    # a diverged row is counted as runaway rather than poisoning the sums
                    ce = torch.where(torch.isfinite(ce), ce, torch.full_like(ce, 1e30))
                    if Mn is not None and model.streams == 1:
                        pn = F.softmax(logits.float(), dim=-1)[:, _NUL_ID]
                        nul['ce'] += float((ce.clamp(max=30) * Mn[:, t]).sum())
                        nul['n'] += int(Mn[:, t].sum())
                        nul['p_nul'] += float((pn * Mn[:, t]).sum())
                        nul['p_tok'] += float((pn * M[:, t]).sum())
                        nul['n_tok'] += int(M[:, t].sum())
                    if nb:
                        oh = F.one_hot(band_of[Y[:, t].clamp(0, band_of.numel() - 1)],
                                       nb).float() * M[:, t, None]
                        bsum += oh * ce[:, None]
                        bcnt += oh
                    rs += ce * M[:, t]
                    if Kd is not None:
                        for kk in (1, 2):
                            mk = M[:, t] & (Kd[:, t] == kk)
                            kce[kk] += float((ce.clamp(max=30) * mk).sum())
                            kn[kk] += int(mk.sum())
                    bad |= M[:, t] & (ce > _EVAL_THRESH)     # ANY token over: tools/score.py's rule
            per_doc.append((rs / (n3 if f3 else M.sum(dim=1)).clamp(min=1)).cpu().numpy())
            bad_doc.append(bad.cpu().numpy())
            if nb:
                band_sum.append(bsum.cpu().numpy())
                band_cnt.append(bcnt.cpu().numpy())
    per, bad = np.concatenate(per_doc), np.concatenate(bad_doc)
    # word loss by kind: speech / activity lines, or (--fifo3) by stream: hear / see / think
    kinds = ((1, 'speech'), (2, 'see'), (3, 'think')) if f3 else ((1, 'speech'), (2, 'activity'))
    if free:
        f = lambda kk: f'{kce[kk] / kn[kk]:.4f}' if kn[kk] else 'n/a'
        _eval_results[f'{tag}~free'] = dict(**{lab: kce[kk] / max(1, kn[kk]) for kk, lab in kinds},
                                            median=float(np.median(per)))
        _emit(f'EVALF step {step:10} corpus {tag:8} '
              + ' '.join(f'{lab} {f(kk)}' for kk, lab in kinds)
              + f' median {float(np.median(per)):.4f} wall {time.time() - t0:5.1f}s')
        return
    clean = float(per[~bad].mean()) if (~bad).any() else float('nan')
    # nats per character over the clean documents: comparable across tokenizers
    nt = np.array([_ntok(d) for d in docs], dtype=np.float64)
    nc = np.array([max(1, sum(len(_decode_plain([y[st] for _, y in d if y[st] != _SIL]))
                              for st in range(3)) if f3 else len(_decode_plain(_doc_tokens(d))))
                   for d in docs], dtype=np.float64)
    npc = float((per * nt)[~bad].sum() / nc[~bad].sum()) if (~bad).any() else float('nan')
    ppl = math.exp(min(clean, 700)) if clean == clean else float('nan')
    _eval_results[tag] = dict(corpus=tag, step=int(step), clean=clean,
                                 median=float(np.median(per)), ppl=ppl,
                                 runaway_pct=100.0 * float(bad.mean()), nrun=int(bad.sum()),
                                 docs=int(len(per)), tokens=int(nt.sum()))
    _emit(f'EVAL step {step:10} corpus {tag:8} clean {clean:11.6f} ppl {ppl:12.4f} '
          f'median {float(np.median(per)):11.6f} runaway {100.0 * float(bad.mean()):6.2f}% '
          f'nrun {int(bad.sum()):4d} docs {len(per):5d} wall {time.time() - t0:7.1f}s '
          f'nats/char {npc:.4f}')
    if tv is not None:
        # EVALTV (--target_vocab): token means (each clamped to 30 nats) over every document. ok: the scored
        # targets' share; ce_ok: their loss under the full softmax; ce_okr: under the softmax over the scored
        # tokens (comparable across models whatever their softmax); rare: the other word targets
        t_ = {k: float(v) for k, v in tv.items()}
        n_ok, n_r = max(1.0, t_['n_ok']), max(1.0, t_['n_rare'])
        r_ = dict(ok_pct=100 * t_['n_ok'] / max(1.0, t_['n_ok'] + t_['n_rare']), ce_ok=t_['ce_ok'] / n_ok,
                  ce_okr=t_['ce_okr'] / n_ok, ce_rare=t_['ce_rare'] / n_r,
                  ce_all=(t_['ce_ok'] + t_['ce_rare']) / max(1.0, t_['n_ok'] + t_['n_rare']))
        _eval_results[f'{tag}~tv'] = r_
        _emit(f'EVALTV step {step:10} corpus {tag:8} ok {r_["ok_pct"]:5.1f}% ce_ok {r_["ce_ok"]:.4f} '
              f'ce_okr {r_["ce_okr"]:.4f} ce_rare {r_["ce_rare"]:.4f} ce_all {r_["ce_all"]:.4f} '
              f'aoa {_TV_SRC["max_aoa"]:g}')
    if sum(kn):
        # EVALS: token-mean loss (each clamped to 30 nats) on speech words and on activity lines
        # (--fifo3: on each stream's words)
        f = lambda kk: f'{kce[kk] / kn[kk]:.4f} ({100 * kn[kk] / sum(kn):.0f}%)' if kn[kk] else 'n/a'
        _eval_results[f'{tag}~kinds'] = {lab: kce[kk] / max(1, kn[kk]) for kk, lab in kinds}
        _emit(f'EVALS step {step:10} corpus {tag:8} ' + ' '.join(f'{lab} {f(kk)}' for kk, lab in kinds))
    if f3 and nul3[1]['n']:
        # EVALN (--fifo3): as below, for all three streams (text says <NUL> between activities)
        g = lambda d, a, b: d[a] / max(1, d[b])
        sts = ((1, 'voice'), (2, 'image'), (0, 'text'))
        nn_ = sum(nul3[k]['n'] for k, _ in sts)
        _eval_results[f'{tag}~nul'] = {
            'ce': sum(nul3[k]['ce'] for k, _ in sts) / max(1, nn_),
            **{f'{lab}_{q}': g(nul3[k], 'p_' + q, 'n' if q == 'nul' else 'n_tok')
               for k, lab in sts for q in ('nul', 'tok')}}
        _emit(f'EVALN step {step:10} corpus {tag:8} nul_ce {_eval_results[f"{tag}~nul"]["ce"]:9.6f} '
              + ' '.join(f'{lab} P(nul|nul) {g(nul3[k], "p_nul", "n"):.4f} P(nul|tok) '
                         f'{g(nul3[k], "p_tok", "n_tok"):.4f}' for k, lab in sts))
    elif nul3[1]['n']:
        # EVALN (--streams 3): per stream, the mean P(<NUL>) on its <NUL> targets (want ~1) and
        # on its caption words (want ~0); nul_ce over both streams' <NUL> targets
        g = lambda d, a, b: d[a] / max(1, d[b])
        nn_ = nul3[1]['n'] + nul3[2]['n']
        _eval_results[f'{tag}~nul'] = {
            'ce': (nul3[1]['ce'] + nul3[2]['ce']) / max(1, nn_),
            **{f'{lab}_{q}': g(nul3[k], 'p_' + q, 'n' if q == 'nul' else 'n_tok')
               for k, lab in ((1, 'voice'), (2, 'image')) for q in ('nul', 'tok')}}
        _emit(f'EVALN step {step:10} corpus {tag:8} nul_ce {_eval_results[f"{tag}~nul"]["ce"]:9.6f} '
              + ' '.join(f'{lab} P(nul|nul) {g(nul3[k], "p_nul", "n"):.4f} P(nul|tok) '
                         f'{g(nul3[k], "p_tok", "n_tok"):.4f}'
                         for k, lab in ((1, 'voice'), (2, 'image'))))
    if nul['n']:
        # EVALN: the <NUL> targets' loss, and the mean P(<NUL>) the model gives on ticks whose
        # target is <NUL> (want ~1) and on ticks whose target is a caption token (want ~0)
        _eval_results[f'{tag}~nul'] = dict(ce=nul['ce'] / nul['n'], p_nul=nul['p_nul'] / nul['n'],
                                           p_tok=nul['p_tok'] / max(1, nul['n_tok']),
                                           nul_frac=nul['n'] / (nul['n'] + nul['n_tok']))
        _emit(f'EVALN step {step:10} corpus {tag:8} nul_ce {nul["ce"] / nul["n"]:9.6f} '
              f'P(nul|nul) {nul["p_nul"] / nul["n"]:.4f} P(nul|tok) '
              f'{nul["p_tok"] / max(1, nul["n_tok"]):.4f} nul {100 * nul["n"] / (nul["n"] + nul["n_tok"]):.1f}%')
    if nb and bands and (~bad).any():
        bs = np.concatenate(band_sum)[~bad].sum(0)
        bc = np.concatenate(band_cnt)[~bad].sum(0)
        edges = [0] + [int(e) for e in args.eval_bands.split(',') if e.strip()]
        lbl = [f'r{a}-{b}' for a, b in zip(edges, edges[1:])] + [f'r{edges[-1]}+']
        _eval_results[f'{tag}~bands'] = dict(zip(lbl, (bs / np.maximum(bc, 1)).tolist()))
        _emit(f'EVALB step {step:10} corpus {tag:8} ' + ' '.join(
            f'{l} {bs[k] / bc[k]:.4f} ({100.0 * bc[k] / bc.sum():.0f}%)' if bc[k] else f'{l} n/a'
            for k, l in enumerate(lbl)))


def _ce_pairs(rows):
    """Per-position loss for rows of (inputs, targets), each from a fresh state; losses
    clamped to 30 nats."""
    out = []
    with _EvalState(), torch.no_grad():
        for chunk, X, Y, M in _batches(rows):
            model.dff = None
            ce = torch.zeros(X.shape, device=X.device)
            for t in range(X.shape[1]):
                logits, _ = model(X[:, t])
                v = F.cross_entropy(logits, Y[:, t], reduction='none')
                ce[:, t] = torch.where(torch.isfinite(v), v, torch.full_like(v, 30.0)).clamp(max=30.0)
            ce = ce.cpu().numpy()
            out += [ce[r, :len(xs)] for r, (xs, _) in enumerate(chunk)]
    return out


_reach_plan = {}             # corpus -> fixed splice plan, so every eval is paired
_REACH_CHUNKS = 4            # chunks per spliced row; the first is warm-up and not scored


def _reach_eval(step, corpus, docs):
    """EVALX: rows of _REACH_CHUNKS chunks of P tokens cut from random held-out documents,
    one reset per row. At offset c into a chunk only c+1 tokens of history belong to its
    document, so excess(c) = loss(spliced) - loss(same token, whole document) is the value
    of history older than c. Runaway tokens (>= 20 nats on either side) are dropped."""
    t0 = time.time()
    P, K = args.eval_reach_period, _REACH_CHUNKS
    pool = [_doc_tokens(d) for d in docs]
    elig = [i for i, q in enumerate(pool) if len(q) >= P + 2]
    if not elig:
        return
    if corpus not in _reach_plan:
        rng = random.Random(4321)
        _reach_plan[corpus] = [[(i, rng.randint(1, len(pool[i]) - 1 - P))
                                for i in (rng.choice(elig) for _ in range(K))]
                               for _ in range(args.eval_reach)]
    plan = _reach_plan[corpus]
    need = sorted({i for row in plan for i, _ in row[1:]})
    full = dict(zip(need, _ce_pairs([(pool[i][:-1], pool[i][1:]) for i in need])))
    spl = _ce_pairs([([t for i, st in row for t in pool[i][st:st + P]],
                      [t for i, st in row for t in pool[i][st + 1:st + P + 1]]) for row in plan])
    exc, cnt, bad = np.zeros(P), np.zeros(P), 0
    for r, row in enumerate(plan):
        for k in range(1, K):
            i, st = row[k]
            a, b = spl[r][k * P:(k + 1) * P], full[i][st:st + P]
            ok = (a < 20.0) & (b < 20.0)
            exc[ok] += (a - b)[ok]
            cnt[ok] += 1
            bad += int((~ok).sum())
    edges = [e for e in (0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024) if e < P] + [P]
    parts, buckets = [], {}
    for lo, hi in zip(edges, edges[1:]):
        lbl = f'c{lo}' if hi == lo + 1 else f'c{lo}-{hi - 1}'
        buckets[lbl] = float(exc[lo:hi].sum() / max(cnt[lo:hi].sum(), 1))
        parts.append(f'{lbl} {buckets[lbl]:+.3f}')
    mean = float(exc.sum() / max(cnt.sum(), 1))
    tail = float(exc[64:].sum() / max(cnt[64:].sum(), 1)) if P > 64 else float('nan')
    rate = 100.0 * bad / max(bad + cnt.sum(), 1)
    _eval_results[f'{corpus}~reach'] = dict(mean=mean, tail64=tail, runaway=rate, **buckets)
    _emit(f'EVALX step {step:10} corpus {corpus:8} P {P} rows {len(plan)} runaway {rate:.1f}% '
          f'| mean {mean:+.4f} tail64 {tail:+.4f} | ' + ' '.join(parts)
          + f' | wall {time.time() - t0:.1f}s')


def _info_eval(step, corpus, docs):
    """EVALI: how much the K registers overlap and what each is worth, on --eval_info
    documents. Pass 1 accumulates the covariance of the K*C register channels over tokens
    and grid positions (position means removed):
      rms      sqrt(mean channel variance) per register
      rank     participation ratio of each register's eigenvalues; 'cat' for the K
               concatenated at equal total variance, against their sum
      MI ij    Gaussian mutual information (nats) from canonical correlations
      rho1     largest canonical correlation; n>.9 how many exceed 0.9
      TC       Gaussian total correlation
    Then registers are read as their mean instead of their value (each alone, then all; every
    subset when K <= 3) and the loss rise d<set> over the base is reported; red ij = d ij -
    d i - d j is positive when i and j carry the same useful information."""
    K, C, S = model.K, model.n_hidden, model.S
    if not K:                         # --ctx_tau none: no registers to measure
        return
    D = K * C
    dev = next(model.parameters()).device
    t0 = time.time()
    sel = docs[:args.eval_info]

    def run(stats):
        tot, ntok = torch.zeros((), dtype=torch.float64, device=dev), 0
        if stats:
            s2 = torch.zeros(D, D, dtype=torch.float64, device=dev)
            ps = torch.zeros(S * S, D, dtype=torch.float64, device=dev)
        for chunk, X, Y, M in _batches(_doc_rows(sel)):
            model.dff = None
            for t in range(X.shape[1]):
                logits, _ = model(X[:, t])
                m = M[:, t]
                ce = F.cross_entropy(logits, Y[:, t], reduction='none')
                ce = torch.where(torch.isfinite(ce), ce, torch.full_like(ce, 30.0)).clamp(max=30.0)
                tot += (ce * m).sum().double()
                ntok += int(m.sum())
                if stats and m.any():
                    z = model.regs(model.dff[m]).permute(0, 2, 3, 1).float()   # [b, S, S, D]
                    ps += z.sum(0).reshape(S * S, D).double()
                    z = z.reshape(-1, D)
                    s2 += (z.T @ z).double()
        out = {'loss': float(tot) / max(ntok, 1), 'ntok': ntok}
        if stats:
            mu = ps / max(ntok, 1)
            out['cov'] = s2 / max(ntok * S * S, 1) - mu.T @ mu / (S * S)
            out['mean'] = mu.float().T.reshape(1, D, S, S)
        return out

    try:
        with _EvalState(), torch.no_grad():
            base = run(True)
            cov = base['cov']
            cov = (cov + cov.T) / 2
            blk = [cov[i * C:(i + 1) * C, i * C:(i + 1) * C] for i in range(K)]
            ridge = [1e-4 * float(torch.trace(b)) / C + 1e-30 for b in blk]
            rms = [math.sqrt(max(float(torch.trace(b)) / C, 0.0)) for b in blk]

            def pr(m):
                l = torch.linalg.eigvalsh(m).clamp(min=0)
                return float(l.sum() ** 2 / (l.pow(2).sum() + 1e-300))
            rank = [pr(b) for b in blk]
            sc = torch.cat([torch.full((C,), 1.0 / math.sqrt(max(float(torch.trace(b)), 1e-300)),
                                       dtype=torch.float64, device=dev) for b in blk])
            rank_cat = pr(cov * sc[:, None] * sc[None, :])

            def isqrt(m, r):
                l, v = torch.linalg.eigh(m + r * torch.eye(C, dtype=m.dtype, device=m.device))
                return (v * l.clamp(min=r).rsqrt()) @ v.T
            W = [isqrt(b, r) for b, r in zip(blk, ridge)]
            mi, rho1, n9 = {}, {}, {}
            for i in range(K):
                for j in range(i + 1, K):
                    rho = torch.linalg.svdvals(W[i] @ cov[i * C:(i + 1) * C, j * C:(j + 1) * C] @ W[j])
                    rho = rho.clamp(max=1 - 1e-9)
                    mi[(i, j)] = float(-0.5 * torch.log1p(-rho.pow(2)).sum())
                    rho1[(i, j)], n9[(i, j)] = float(rho[0]), int((rho > 0.9).sum())
            rI = torch.cat([torch.full((C,), r, dtype=torch.float64, device=dev) for r in ridge])
            ld = lambda m: float(torch.linalg.slogdet(m)[1])
            tc = 0.5 * (sum(ld(b + r * torch.eye(C, dtype=b.dtype, device=dev))
                            for b, r in zip(blk, ridge)) - ld(cov + torch.diag(rI)))
            model._read_mean = base['mean'].to(dev)
            dl = {}
            for r in range(1, K + 1):
                if K > 3 and 1 < r < K:              # 2^K passes is too many: singles and all
                    continue
                for sub in itertools.combinations(range(K), r):
                    model._ablate = set(sub)
                    dl[sub] = run(False)['loss'] - base['loss']
    finally:
        model._ablate = model._read_mean = None

    n = lambda sub: ''.join(str(k + 1) for k in sub)
    pairs = [(i, j) for i in range(K) for j in range(i + 1, K)]
    line = (f'EVALI step {step:10} corpus {corpus:8} docs {len(sel)} tokens {base["ntok"]} | '
            'win ' + '/'.join(f'{w:.1f}' for w in model.windows) +
            ' | rms ' + '/'.join(f'{v:.4f}' for v in rms) +
            ' | rank ' + '/'.join(f'{v:.1f}' for v in rank))
    if pairs:
        line += (f' cat {rank_cat:.1f} (sum {sum(rank):.1f}) | MI ' +
                 ' '.join(f'{n(p)} {mi[p]:.1f}' for p in pairs) + f' TC {tc:.1f} | rho1 ' +
                 ' '.join(f'{n(p)} {rho1[p]:.3f}' for p in pairs) + ' n>.9 ' +
                 ' '.join(f'{n(p)} {n9[p]}' for p in pairs))
    line += (f' | base {base["loss"]:.4f} d ' + ' '.join(f'{n(s)} {v:+.4f}' for s, v in dl.items()))
    if pairs:
        line += ' | red ' + ' '.join(f'{n(p)} {dl[p] - dl[(p[0],)] - dl[(p[1],)]:+.4f}'
                                     for p in pairs if p in dl)
    line += f' | wall {time.time() - t0:.1f}s'
    _eval_results[f'{corpus}~info'] = dict(rms=rms, rank=rank, rank_cat=rank_cat,
                                           mi={n(p): v for p, v in mi.items()}, tc=tc,
                                           base=base['loss'], d={n(k): v for k, v in dl.items()})
    _emit(line)


class _Judge:
    """EVALG's frozen judge LM: bf16 on the training GPU, else fp32 on the CPU."""

    def __init__(self, repo):
        from transformers import AutoTokenizer, AutoModelForCausalLM
        md = next(model.parameters()).device
        self.dev = md if md.type == 'cuda' else torch.device('cpu')
        dt = torch.bfloat16 if self.dev.type == 'cuda' else torch.float32
        self.tok = AutoTokenizer.from_pretrained(repo)
        self.lm = AutoModelForCausalLM.from_pretrained(repo, dtype=dt).to(self.dev).eval()
        for p in self.lm.parameters():
            p.requires_grad_(False)
        print(f'--eval_gen: judge {repo} loaded on {self.dev} ({dt})', flush=True)

    def park(self):
        """Between uses on the GPU: the judge's weights wait on the CPU (cond_nll brings them
        back), so training gets its memory."""
        if self.dev.type == 'cuda' and next(self.lm.parameters()).device.type == 'cuda':
            self.lm.to('cpu')
            torch.cuda.empty_cache()

    @torch.no_grad()
    def cond_nll(self, prompt, cont):
        """Mean nats/token of cont after prompt (prompt tokens not scored)."""
        if next(self.lm.parameters()).device != self.dev:
            self.lm.to(self.dev)
        p = self.tok(prompt).input_ids
        full = self.tok(prompt + cont, truncation=True, max_length=1024).input_ids
        if len(full) - len(p) < 2:
            return None
        ids = torch.tensor([full], device=self.dev)
        lab = ids.clone()
        lab[0, :len(p)] = -100
        v = float(self.lm(ids, labels=lab).loss.float())
        return v if math.isfinite(v) else None


_judge = None
_gen_anchor = {}             # corpus -> _gen_prompts' list
_NO_PROMPT = '\n'            # the judge's "no prompt": a bare document start


def _gen_prompts(corpus, docs):
    """EVALG's fixed prompts for a corpus, built once: (prompt ids, prompt text, the judge's
    nats on the real continuation, on it shuffled, on it without the prompt, its ids)."""
    P, C = args.eval_gen_prompt, args.eval_gen_len
    if corpus not in _gen_anchor:
        rng, items = random.Random(1234), []
        for d in docs:
            q = _doc_tokens(d)
            if len(q) < 1 + P + C:
                continue
            ptxt, real = _decode_plain(q[:1 + P]), _decode_plain(q[1 + P:1 + P + C])
            sw = real.split()
            rng.shuffle(sw)
            a, b = _judge.cond_nll(ptxt, real), _judge.cond_nll(ptxt, ' ' + ' '.join(sw))
            u = _judge.cond_nll(_NO_PROMPT, real.lstrip())
            if a is not None and b is not None and u is not None:
                items.append((q[:1 + P], ptxt, a, b, u, q[1 + P:1 + P + C]))
            if len(items) >= args.eval_gen:
                break
        _gen_anchor[corpus] = items
    return _gen_anchor[corpus]


def _warm_eval(step, corpus, docs):
    """EVALW: the first --eval_warm documents, each scored cold (zero state) and warm (the state
    after the next document in the list, run through first with no reset: the scored document's
    opening <NUL> is the only sign of the switch). Mean token loss over all scored tokens, then by
    position band after the switch; d = warm - cold (negative: the carried state helps)."""
    t0 = time.time()
    sel = docs[:args.eval_warm]
    n = len(sel)
    bands = ((0, 16), (16, 64), (64, 256), (256, _EVAL_MAXLEN))
    res = {}
    for mode in ('cold', 'warm'):
        rows = []
        for i, d in enumerate(sel):
            q = _doc_tokens(d)
            pre = _doc_tokens(sel[(i + 1) % n]) if mode == 'warm' and n > 1 else []
            seq = pre + q
            rows.append((seq[:-1], seq[1:], len(pre)))
        dev = next(model.parameters()).device
        tot = torch.zeros(len(bands) + 1, dtype=torch.float64, device=dev)    # on the device: no
        cnt = torch.zeros(len(bands) + 1, dtype=torch.float64, device=dev)    # sync per tick
        with _EvalState(), torch.no_grad():
            for c in range(0, n, _EVAL_BATCH):
                chunk = rows[c:c + _EVAL_BATCH]
                dev = next(model.parameters()).device
                B, T = len(chunk), max(len(xs) for xs, _, _ in chunk)
                X = torch.zeros(B, T, dtype=torch.long)
                Y = torch.zeros(B, T, dtype=torch.long)
                P = torch.full((B, T), -1, dtype=torch.long)       # position in the scored document
                for r, (xs, ys, k) in enumerate(chunk):
                    X[r, :len(xs)], Y[r, :len(ys)] = torch.tensor(xs), torch.tensor(ys)
                    P[r, k:len(xs)] = torch.arange(len(xs) - k)
                X, Y, P = X.to(dev), Y.to(dev), P.to(dev)
                model.dff = None
                with model.replay(X):
                    for t in range(T):
                        logits, _ = model(X[:, t])
                        m = P[:, t] >= 0
                        ce = F.cross_entropy(logits.float(), Y[:, t].clamp(min=0), reduction='none')
                        ce = torch.where(torch.isfinite(ce), ce, torch.full_like(ce, 30.0)).clamp(max=30.0)
                        for b, (lo, hi) in enumerate(bands):
                            mb = m & (P[:, t] >= lo) & (P[:, t] < hi)
                            tot[b] += (ce * mb).sum()
                            cnt[b] += mb.sum()
                        tot[-1] += (ce * m).sum()
                        cnt[-1] += m.sum()
        res[mode] = (tot / cnt.clamp(min=1)).cpu().tolist()
    c, w = res['cold'], res['warm']
    _eval_results[f'{corpus}~warm'] = dict(cold=c[-1], warm=w[-1])
    _emit(f'EVALW step {step:10} corpus {corpus:8} docs {n} | cold {c[-1]:.4f} warm {w[-1]:.4f} '
          f'd {w[-1] - c[-1]:+.4f} | ' + ' '.join(f'{lo}-{hi - 1} {c[b]:.3f}/{w[b]:.3f} ({w[b] - c[b]:+.3f})'
                                                  for b, (lo, hi) in enumerate(bands))
          + f' | wall {time.time() - t0:.1f}s')


def _gen_eval(step, corpus, docs):
    """EVALG: continue held-out prompts; the judge scores the continuation given the prompt,
    against the document's real continuation (floor) and its words shuffled (ceiling).
    delta: the judge's nats on the continuation without the prompt minus with it -- how much
    the prompt explains the continuation, i.e. how on-topic it stayed (real_delta: the same for
    the document's own continuation)."""
    global _judge
    t0 = time.time()
    if _judge is None:
        _judge = _Judge(args.eval_gen_judge)
    C = args.eval_gen_len
    g_n, r_n, s_n, gd, rd, reps, d2s = [], [], [], [], [], [], []
    dev = next(model.parameters()).device
    with _EvalState(), torch.random.fork_rng(devices=[dev] if dev.type == 'cuda' else []):
        items = list(_gen_prompts(corpus, docs))
        # --convdelta: all prompts at once (every prompt has the same length)
        outs = (model.generate_batch([it[0] for it in items], C, temperature=args.temperature)
                if model.cd is not None else None)
        for k, (prompt, ptxt, a, b, u, _) in enumerate(items):
            out = outs[k] if outs is not None else model.generate(prompt, C, temperature=args.temperature)
            ctxt = _decode_plain(out)
            n = _judge.cond_nll(ptxt, ctxt) if ctxt.strip() else None
            n0 = _judge.cond_nll(_NO_PROMPT, ctxt.lstrip()) if n is not None else None
            if n0 is None:
                continue
            w = ctxt.split()
            bg = list(zip(w, w[1:]))
            g_n.append(n); r_n.append(a); s_n.append(b); gd.append(n0 - n); rd.append(u - a)
            reps.append(_rep1(ctxt)); d2s.append(len(set(bg)) / len(bg) if bg else 0.0)
    if not g_n:
        return
    g, r, s = float(np.mean(g_n)), float(np.mean(r_n)), float(np.mean(s_n))
    flu = 100.0 * (s - g) / (s - r) if s > r else float('nan')
    d, dr = float(np.mean(gd)), float(np.mean(rd))
    _eval_results[f'{corpus}~gen'] = dict(nats=g, real=r, shuf=s, fluency=flu, delta=d,
                                          real_delta=dr, rep1=float(np.mean(reps)),
                                          distinct2=float(np.mean(d2s)))
    _emit(f'EVALG step {step:10} corpus {corpus:8} prompts {len(g_n)} nats {g:.4f} '
          f'real {r:.4f} shuf {s:.4f} fluency {flu:.1f}% delta {d:+.4f} real_delta {dr:+.4f} '
          f'rep1 {np.mean(reps):.3f} distinct2 {np.mean(d2s):.3f} wall {time.time() - t0:.1f}s')


def _hold_eval(step):
    """EVALH: does the model hold a topic it chose itself? N samples of 2C tokens from <NUL>
    (seed k for sample k, so evals are paired), split into halves A, B. The judge's nats on B:
      self   = nats(B | no prompt) - nats(B | A)       its own topic, carried in its state
      cross  = nats(B | no prompt) - nats(B | A of the next sample)   generic priming only
      own    = the same as self for B', a fresh state's continuation of A fed back as a prompt
               (its own text re-read; compare EVALG delta, a human prompt re-read)
    self - cross is the topic-specific part; rep1 of B guards against a loop scoring high."""
    global _judge
    t0 = time.time()
    if _judge is None:
        _judge = _Judge(args.eval_gen_judge)
    C, N = args.eval_gen_len, args.eval_hold
    dev = next(model.parameters()).device
    halves = []
    with _EvalState(), torch.random.fork_rng(devices=[dev] if dev.type == 'cuda' else []):
        for k in range(N):
            torch.manual_seed(k)
            out = model.generate(_prompt_ids(), 2 * C, temperature=args.temperature)
            if len(out) < 2 * C:
                continue
            a = out[:C]
            torch.manual_seed(k)
            b2 = model.generate(_prompt_ids() + a, C, temperature=args.temperature)
            halves.append((_decode_plain(a), _decode_plain(out[C:]), _decode_plain(b2)))
    sd, xd, od, reps = [], [], [], []
    for k, (a, b, b2) in enumerate(halves):
        ax = halves[(k + 1) % len(halves)][0]
        if not (a.strip() and b.strip() and b2.strip() and ax.strip()):
            continue
        n0, n1, nx = (_judge.cond_nll(_NO_PROMPT, b.lstrip()), _judge.cond_nll(a, b),
                      _judge.cond_nll(ax, b))
        m0, m1 = _judge.cond_nll(_NO_PROMPT, b2.lstrip()), _judge.cond_nll(a, b2)
        if None in (n0, n1, nx, m0, m1):
            continue
        sd.append(n0 - n1); xd.append(n0 - nx); od.append(m0 - m1); reps.append(_rep1(b))
    if not sd:
        return
    s, x, o = float(np.mean(sd)), float(np.mean(xd)), float(np.mean(od))
    _eval_results['hold'] = dict(self=s, cross=x, own=o, topic=s - x, rep1=float(np.mean(reps)),
                                 samples=len(sd))
    _emit(f'EVALH step {step:10} samples {len(sd)} self {s:+.4f} cross {x:+.4f} topic {s - x:+.4f} '
          f'own {o:+.4f} rep1 {np.mean(reps):.3f} wall {time.time() - t0:.1f}s')


_RECENT_BANDS = (0, 2000, 10000, 50000, 200000, 1000000)   # EVALR age bands, lower edges
_DOC_BRIEF = 10000           # the others stay in memory while younger than this (steps)
_doc_records = None          # [(start step, end step, ids, kept)]; --doc_log_file, read once


def _doc_file():
    return args.doc_log_file or args.log + '.docs'


def _load_doc_records():
    global _doc_records
    if _doc_records is None:
        _doc_records = []
        if os.path.exists(_doc_file()):
            with open(_doc_file()) as f:
                for line in f:
                    try:
                        r = json.loads(line)
                    except ValueError:
                        continue
                    _doc_records.append((r['step'], r['end'], np.array(r['ids'], dtype=np.int32),
                                         True))
    return _doc_records


def _recent_eval(step, corpus, docs):
    """EVALR: training documents by how long ago they were read (age = step - the step the
    record ended), against held-out ones cut the same way. Per band: ce, the model's nats per
    token over the record; cont, over the tokens after the --eval_gen_prompt prefix; gain,
    held-out minus band (how much better it knows what it read); delta, EVALG's delta when
    continuing that prefix; ovl, the share of the continuation's word bigrams in the real one."""
    global _judge
    t0 = time.time()
    _load_doc_records()
    if _judge is None:
        _judge = _Judge(args.eval_gen_judge)
    P, C, K, T = args.eval_gen_prompt, args.eval_gen_len, args.eval_recent, args.doc_log_len
    need = 1 + P + C
    rng = random.Random(step)
    groups = []
    for b, lo in enumerate(_RECENT_BANDS):
        hi = _RECENT_BANDS[b + 1] if b + 1 < len(_RECENT_BANDS) else float('inf')
        pool = [q for s0, e, q, _ in _doc_records
                if lo <= step - e < hi and e <= step and len(q) >= need]
        if pool:
            groups.append((f'{lo // 1000}K+' if lo else '0+',
                           [q.tolist() for q in rng.sample(pool, min(K, len(pool)))]))
    held = [q[:T] for q in (_doc_tokens(d) for d in docs) if len(q) >= need][:K]
    groups.append(('heldout', held))
    rows = [(q[:-1], q[1:]) for _, g in groups for q in g]
    if not rows or not groups[:-1]:
        return
    ce = iter(_ce_pairs(rows))
    res = []
    dev = next(model.parameters()).device
    for name, g in groups:
        cs, cc, dl, ov = [], [], [], []
        for q in g:
            c = next(ce)
            cs.append(float(c.mean())); cc.append(float(c[P:].mean()))
        with _EvalState(), torch.random.fork_rng(devices=[dev] if dev.type == 'cuda' else []):
            torch.manual_seed(step)
            for q in g:
                ptxt, real = _decode_plain(q[:1 + P]), _decode_plain(q[1 + P:1 + P + C])
                gen = _decode_plain(model.generate(q[:1 + P], C, temperature=args.temperature))
                n = _judge.cond_nll(ptxt, gen) if gen.strip() else None
                n0 = _judge.cond_nll(_NO_PROMPT, gen.lstrip()) if n is not None else None
                if n0 is None:
                    continue
                dl.append(n0 - n)
                w, rw = gen.split(), real.split()
                bg, rb = list(zip(w, w[1:])), set(zip(rw, rw[1:]))
                ov.append(sum(x in rb for x in bg) / len(bg) if bg else 0.0)
        res.append((name, len(g), np.mean(cs), np.mean(cc), np.mean(dl) if dl else float('nan'),
                    np.mean(ov) if ov else float('nan')))
    h = res[-1]
    _eval_results['recent'] = {r[0]: dict(n=r[1], ce=r[2], cont=r[3], delta=r[4], ovl=r[5])
                               for r in res}
    _emit(f'EVALR step {step:10} corpus {corpus:8} records {len(_doc_records)} | ' +
          ' | '.join(f'{r[0]} n{r[1]} ce {r[2]:.3f} cont {r[3]:.3f} gain {h[3] - r[3]:+.3f} '
                     f'delta {r[4]:+.3f} ovl {r[5]:.3f}' for r in res) +
          f' | wall {time.time() - t0:.1f}s')


_CLOZE_SRC = ('juletxara/xstory_cloze', 'en', 'eval')
_cloze_set = []              # [(story token ids, right ending ids, wrong ending ids)]


def _cloze_eval(step):
    """EVALC: Story Cloze. Each story's four sentences, then each of its two endings, from a
    fresh state; acc: the right ending has the lower summed nats (lm-eval's acc), acc_tok: the
    lower nats per token (length-normalized). margin: wrong minus right, nats per token."""
    t0 = time.time()
    if not _cloze_set:
        from datasets import load_dataset
        rows = load_dataset(*_CLOZE_SRC[:2], split=_CLOZE_SRC[2])
        for ex in rows.select(range(min(args.eval_cloze, len(rows)))):
            story = ' '.join(ex[f'input_sentence_{k}'] for k in range(1, 5))
            ends = [ex['sentence_quiz1'], ex['sentence_quiz2']]
            r = int(ex['answer_right_ending']) - 1
            _cloze_set.append((_prompt_ids(story), _tokenizer.encode(' ' + ends[r]),
                               _tokenizer.encode(' ' + ends[1 - r])))
        print(f'--eval_cloze: {len(_cloze_set)} stories from {"/".join(_CLOZE_SRC)}', flush=True)
    rows = [(s + e[:-1], s[1:] + e) for s, R, W in _cloze_set for e in (R, W)]
    ce = _ce_pairs(rows)
    right, tok, marg = [], [], []
    for k, (s, R, W) in enumerate(_cloze_set):
        a, b = ce[2 * k][len(s) - 1:], ce[2 * k + 1][len(s) - 1:]
        right.append(a.sum() < b.sum())
        tok.append(a.mean() < b.mean())
        marg.append(b.mean() - a.mean())
    acc, acc_t, m = 100.0 * np.mean(right), 100.0 * np.mean(tok), float(np.mean(marg))
    _eval_results['cloze'] = dict(acc=acc, acc_tok=acc_t, margin=m, stories=len(_cloze_set))
    _emit(f'EVALC step {step:10} stories {len(_cloze_set)} acc {acc:.1f}% acc_tok {acc_t:.1f}% '
          f'margin {m:+.4f} wall {time.time() - t0:.1f}s')


_pair_sets = {}              # name -> [(ids a, ids b, group)], a the acceptable one


def _sentence(t):
    """A ComVE statement in one form: stripped, capitalized, closed by one period (its pairs
    differ in final punctuation about a third of the time, which would score as sense)."""
    t = t.strip().rstrip('.').strip()
    return t[:1].upper() + t[1:] + '.'


def _load_pairs():
    from datasets import get_dataset_config_names, load_dataset
    N = args.eval_pairs
    bl = []
    cfgs = get_dataset_config_names('nyu-mll/blimp')
    for c in cfgs:
        for ex in load_dataset('nyu-mll/blimp', c, split='train').select(range(-(-N // len(cfgs)))):
            bl.append((_prompt_ids(ex['sentence_good']), _prompt_ids(ex['sentence_bad']), ex['field']))
    cv = []
    for ex in load_dataset('tasksource/ComVE', split='test').select(range(min(N, 999))):
        ch = [_sentence(t) for t in ex['choices_list']]
        cv.append((_prompt_ids(ch[ex['labels']]), _prompt_ids(ch[1 - ex['labels']]), 'comve'))
    _pair_sets.update(blimp=bl, comve=cv)
    print(f'--eval_pairs: BLiMP {len(bl)}, ComVE {len(cv)} pairs', flush=True)


_qa_rows = []                # EVALQ: (open inputs, targets, answer mask), then the closed-book row
_QA_MAXLEN = 1024            # EVALQ: tokens per row; a pair that would not fit is left out


def _qa_tokens(page, pairs):
    """[_NULL] + page + its pairs as one row of (inputs, targets, mask over answer targets);
    page None: the pairs alone (closed book)."""
    ids, mask = [_NULL], [0]
    if page is not None:
        ids += _tokenizer.encode(page)
        mask += [0] * (len(ids) - 1)
    for k, (q, a) in enumerate(pairs):
        head = _tokenizer.encode(('' if page is None and k == 0 else '\n\n') + f'Q: {q}\nA:')
        ans = _tokenizer.encode(' ' + a)
        if len(ids) + len(head) + len(ans) > _QA_MAXLEN:
            break
        ids += head + ans
        mask += [0] * len(head) + [1] * len(ans)
    return ids[:-1], ids[1:], mask[1:]


def _load_qa():
    """The first --eval_qa held-out qaipt pages (with at least one pair that fits)."""
    import pyarrow.parquet as pq
    for f in _local_files('qaipt'):
        for text in pq.read_table(f, columns=['text']).column(0).to_pylist():
            if not _is_heldout(text):
                continue
            page, sep, rest = text.partition('\n\nQ: ')
            pairs = [tuple(x.split('\nA: ', 1)) for x in rest.split('\n\nQ: ')] if sep else []
            pairs = [qa for qa in pairs if len(qa) == 2]
            o, c = _qa_tokens(page, pairs), _qa_tokens(None, pairs)
            if sum(o[2]) and sum(c[2]) and sum(o[2]) == sum(c[2]):
                _qa_rows.append((o, c))
            if len(_qa_rows) >= args.eval_qa:
                break
        if len(_qa_rows) >= args.eval_qa:
            break
    print(f'--eval_qa: {len(_qa_rows)} held-out qaipt pages, '
          f'{sum(sum(o[2]) for o, _ in _qa_rows)} answer tokens', flush=True)


def _qa_eval(step):
    """EVALQ: answer tokens of held-out Q/A pages, open book and closed book (see --eval_qa)."""
    t0 = time.time()
    if not _qa_rows:
        _load_qa()
    ce = _ce_pairs([(x, y) for o, c in _qa_rows for x, y, _ in (o, c)])
    res = {}
    for j, name in enumerate(('open', 'closed')):
        v = np.concatenate([ce[2 * k + j][np.array(r[j][2], dtype=bool)] for k, r in enumerate(_qa_rows)])
        res[name] = float(v.mean())
    res['gain'] = res['closed'] - res['open']
    _eval_results['qa'] = res
    _emit(f'EVALQ step {step:10} pages {len(_qa_rows)} | answer nats open {res["open"]:.4f} '
          f'closed {res["closed"]:.4f} gain {res["gain"]:+.4f} | wall {time.time() - t0:.1f}s')


def _pairs_eval(step):
    """EVALM: minimal pairs from a zero state, the model's own regime: the only context is the
    sentence itself. acc: the acceptable one has the lower summed nats; acc_tok: per token;
    margin: unacceptable minus acceptable, nats per token. BLiMP is also split by field."""
    t0 = time.time()
    if not _pair_sets:
        _load_pairs()
    out, res = [], {}
    for name, pairs in _pair_sets.items():
        rows = [(q[:-1], q[1:]) for a, b, _ in pairs for q in (a, b)]
        ce = _ce_pairs(rows)
        right, tok, marg, grp = [], [], [], collections.defaultdict(list)
        for k, (a, b, g) in enumerate(pairs):
            ca, cb = ce[2 * k], ce[2 * k + 1]
            right.append(ca.sum() < cb.sum())
            tok.append(ca.mean() < cb.mean())
            marg.append(cb.mean() - ca.mean())
            grp[g].append(right[-1])
        res[name] = dict(n=len(pairs), acc=100.0 * np.mean(right), acc_tok=100.0 * np.mean(tok),
                         margin=float(np.mean(marg)))
        out.append(f'{name} n{len(pairs)} acc {res[name]["acc"]:.1f}% acc_tok '
                   f'{res[name]["acc_tok"]:.1f}% margin {res[name]["margin"]:+.4f}')
        if name == 'blimp':
            out[-1] += ' (' + ' '.join(f'{g} {100.0 * np.mean(v):.1f}'
                                       for g, v in sorted(grp.items())) + ')'
    _eval_results['pairs'] = res
    _emit(f'EVALM step {step:10} ' + ' | '.join(out) + f' | wall {time.time() - t0:.1f}s')


_bl_tasks = {}               # EVALBL: task -> [(uid, group, [(ids, k), ...])], candidate 0 the right one
_BL_EWOK = {'agent-properties': 'agent', 'material-dynamics': 'matdyn', 'material-properties': 'matprop',
            'physical-dynamics': 'physdyn', 'physical-interactions': 'physint', 'physical-relations': 'physrel',
            'quantitative-properties': 'quant', 'social-interactions': 'socint', 'social-properties': 'socprop',
            'social-relations': 'socrel', 'spatial-relations': 'spatial'}
_BL_SUPP = {'hypernym': 'hypernym', 'qa_congruence_easy': 'qa_easy', 'qa_congruence_tricky': 'qa_tricky',
            'subject_aux_inversion': 'sai', 'turn_taking': 'turns'}


def _bl_cand(sentence, completion):
    """A candidate as (ids with <NUL> first, k): its log probability sums the targets ids[k+1:],
    the tokens that overlap the completion (the sentence's last len(completion) characters)."""
    cut = len(sentence) - len(completion)
    if isinstance(_tokenizer, HFTokenizer):
        enc = _tokenizer.tok(sentence, add_special_tokens=False, return_offsets_mapping=True)
        ids, offs = enc['input_ids'], enc['offset_mapping']
        k = next((i for i, (a, b) in enumerate(offs) if b > cut), len(ids))
    else:
        ids = _tokenizer.encode(sentence)
        k = len(_tokenizer.encode(sentence[:cut])) if cut else 0
    return [_NULL] + ids, k


def _bl_load():
    import json as _json
    snap = sorted(glob.glob(os.environ.get('HF_HOME', _DATA + '/huggingface') +
                            '/hub/datasets--BabyLM-community--BabyLM-2026-Strict-Evals/snapshots/*/evaluation_data/fast_eval'))
    if not snap:
        raise RuntimeError('BabyLM-community/BabyLM-2026-Strict-Evals is not in the HF cache')
    root = snap[-1]
    rows = lambda f: [_json.loads(l) for l in open(f) if l.strip()]
    T = {}
    T['blimp'] = [(d['UID'], d['field'].replace('syntax_semantics', 'syntax/semantics'),
                   [_bl_cand(d['sentence_good'], d['sentence_good']), _bl_cand(d['sentence_bad'], d['sentence_bad'])])
                  for f in sorted(glob.glob(root + '/blimp_fast/*.jsonl')) for d in rows(f)]
    T['supplement'] = [(os.path.basename(f)[:-6], None,
                        [_bl_cand(d['sentence_good'], d['sentence_good']), _bl_cand(d['sentence_bad'], d['sentence_bad'])])
                       for f in sorted(glob.glob(root + '/supplement_fast/*.jsonl')) for d in rows(f)]
    ew = sorted(glob.glob(_DATA + '/babylm2026_evals/evaluation_data/fast_eval/ewok_fast/*.jsonl'))
    if ew:
        T['ewok'] = [(d['Domain'], None, [_bl_cand(d['Context1'] + ' ' + d['Target1'], ' ' + d['Target1']),
                                          _bl_cand(d['Context1'] + ' ' + d['Target2'], ' ' + d['Target2'])])
                     for f in ew for d in rows(f)]
    T['entity'] = [(f'ops{d["numops"]}', None, [_bl_cand(d['input_prefix'] + o, o) for o in d['options']])
                   for f in sorted(glob.glob(root + '/entity_tracking_fast/*.jsonl')) for d in rows(f)]
    _bl_tasks.update(T)
    print('--eval_babylm: ' + ', '.join(f'{k} {len(v)}' for k, v in T.items()) +
          ('' if ew else ' (EWoK not unzipped: skipped)'), flush=True)


def _bl_nats(cands, B=64, W=32):
    """Summed nats of each candidate's completion tokens, each from a zero state. Candidates that
    share their unscored prefix (entity tracking's box list, EWoK's context) share its state: the
    prefixes run once, left-padded with a reset at each one's first token so they all end on the
    same tick, then the state is copied to each candidate's completion (--convdelta's seq_forward,
    W ticks at a time; else tick by tick)."""
    groups = collections.defaultdict(list)                 # unscored prefix -> candidate indices
    for i, (ids, k) in enumerate(cands):
        groups[tuple(ids[:k])].append(i)
    keys = sorted(groups, key=len)
    chunks, cur, n = [], [], 0                             # [(prefix, [cand idx])] of about B rows
    for p in keys:
        idx = sorted(groups[p], key=lambda i: len(cands[i][0]))
        for c in range(0, len(idx), B):
            part = idx[c:c + B]
            if n + len(part) > B and cur:
                chunks.append(cur)
                cur, n = [], 0
            cur.append((p, part))
            n += len(part)
    if cur:
        chunks.append(cur)
    out = np.zeros(len(cands))
    dev = next(model.parameters()).device

    def run(X, R, dff, Y=None, M=None):
        """X [b, T] from state dff (resets R) -> (summed masked nats [b] or None, end state)."""
        tot = torch.zeros(X.shape[0], dtype=torch.float64, device=dev)
        if model.cd is not None and model.streams == 1:
            for t0 in range(0, X.shape[1], W):
                t1 = min(X.shape[1], t0 + W)
                o, dff = model.seq_forward(X[:, t0:t1], R[:, t0:t1], dff)
                if Y is not None:
                    ce = F.cross_entropy(model.heads(o).float(), Y[:, t0:t1].reshape(-1), reduction='none')
                    tot += (ce.view(X.shape[0], -1) * M[:, t0:t1]).sum(1).double()
        else:
            model.dff = dff
            for t in range(X.shape[1]):
                if R[:, t].any():
                    model.dff = model.dff.clone()
                    model.dff[R[:, t]] = 0
                logits, _ = model(X[:, t])
                if Y is not None:
                    ce = F.cross_entropy(logits.float(), Y[:, t], reduction='none')
                    tot += (ce * M[:, t]).double()
            dff = model.dff
        return tot, dff

    with _EvalState(), torch.no_grad():
        for ch in chunks:
            G = len(ch)
            Lp = max(len(p) for p, _ in ch)
            dff = model.new_state(G, dev)
            if Lp:
                Xp = torch.zeros(G, Lp, dtype=torch.long)
                Rp = torch.zeros(G, Lp, dtype=torch.bool)
                for g, (p, _) in enumerate(ch):
                    if p:
                        Xp[g, Lp - len(p):] = torch.tensor(p)
                        Rp[g, Lp - len(p)] = True
                _, dff = run(Xp.to(dev), Rp.to(dev), dff)
                empty = torch.tensor([not p for p, _ in ch], device=dev)
                if empty.any():
                    dff = dff.clone()
                    dff[empty] = model.new_state(int(empty.sum()), dev)
            rows = [(g, i) for g, (_, part) in enumerate(ch) for i in part]
            Lc = max(len(cands[i][0]) - cands[i][1] - 1 for _, i in rows)
            X = torch.zeros(len(rows), Lc, dtype=torch.long)
            Y = torch.zeros(len(rows), Lc, dtype=torch.long)
            M = torch.zeros(len(rows), Lc)
            for r, (_, i) in enumerate(rows):
                ids, k = cands[i]
                x, y = ids[k:-1], ids[k + 1:]
                X[r, :len(x)], Y[r, :len(y)], M[r, :len(y)] = torch.tensor(x), torch.tensor(y), 1.0
            st = dff[torch.tensor([g for g, _ in rows], device=dev)]
            tot, _ = run(X.to(dev), torch.zeros(len(rows), Lc, dtype=torch.bool, device=dev), st, Y.to(dev), M.to(dev))
            out[[i for _, i in rows]] = tot.cpu().numpy()
    return out


def _bl_report(step, tag):
    """EVALBL lines for the weights in place, one per task."""
    for name, items in _bl_tasks.items():
        t0 = time.time()
        cands = [c for _, _, cs in items for c in cs]
        nats = _bl_nats(cands)
        acc, grp, off = collections.defaultdict(list), collections.defaultdict(set), 0
        for uid, g, cs in items:
            acc[uid].append(int(np.argmin(nats[off:off + len(cs)]) == 0))
            if g:
                grp[g].add(uid)
            off += len(cs)
        u = {k: 100.0 * np.mean(v) for k, v in acc.items()}
        macro = float(np.mean(list(u.values())))
        _eval_results.setdefault('babylm', {}).setdefault(tag, {})[name] = dict(
            macro=macro, uid=u, n=len(items), chance=100.0 * float(np.mean([1.0 / len(cs) for _, _, cs in items])))
        if name == 'blimp':
            parts = [f'{g} {np.mean([u[x] for x in sorted(v)]):.1f}' for g, v in sorted(grp.items())]
        elif name == 'ewok':
            parts = [f'{_BL_EWOK.get(k, k)} {u[k]:.1f}' for k in sorted(u)]
        elif name == 'supplement':
            parts = [f'{_BL_SUPP.get(k, k)} {u[k]:.1f}' for k in sorted(u)]
        else:
            parts = [f'{k} {u[k]:.1f}' for k in sorted(u)]
        _emit(f'EVALBL step {step:10} {tag:6} {name:10} n{len(items):6} macro {macro:5.1f}% '
              f'chance {_eval_results["babylm"][tag][name]["chance"]:4.1f}% | ' + ' '.join(parts) +
              f' | wall {time.time() - t0:.1f}s')


def _babylm_eval(step):
    """EVALBL: the BabyLM zero-shot fast eval (see --eval_babylm) on the first --weight_ema average,
    the weights a release ships (live weights without one, and under --eval)."""
    if not _bl_tasks:
        _bl_load()
    T = next(iter(globals().get('_wema') or {}), None)   # (--eval runs before _wema is set up)
    if T is None:
        _bl_report(step, 'live')
        return
    _wema_swap(T)
    try:
        _bl_report(step, f'ema{T // 1000}K' if T % 1000 == 0 else f'ema{T}')
    finally:
        _wema_swap(T)


_sb_tasks = {}               # EVALSB: benchmark -> [(gold, [(ids, k), ...], [completion chars, ...])]


def _sb_hellaswag_pre(t):
    """lm-evaluation-harness's HellaSwag text cleanup."""
    t = t.strip().replace(' [title]', '. ')
    return re.sub(r'\[.*?\]', '', t).replace('  ', ' ')


def _sb_load(N):
    """The --eval_bench items, zero-shot, prompts as lm-evaluation-harness writes them. Each item is
    (gold index, candidates, completion lengths): a candidate is the prompt plus one choice, scored on
    the choice's tokens only (_bl_cand)."""
    from datasets import load_dataset

    def mc(prompt, choices, gold):
        conts = [' ' + c for c in choices]
        return gold, [_bl_cand(prompt + c, c) for c in conts], [len(c) for c in conts]

    def wino(d):                                         # partial scoring: the option sets the context,
        i = d['sentence'].index('_')                     # the shared rest of the sentence is scored
        rest = ' ' + d['sentence'][i + 1:].strip()
        opts = [d['option1'], d['option2']]
        return int(d['answer']) - 1, [_bl_cand(d['sentence'][:i] + o + rest, rest) for o in opts], [len(rest)] * 2

    src = {
        'hellaswag': (('Rowan/hellaswag',), 'validation', lambda d: mc(
            _sb_hellaswag_pre(d['activity_label'] + ': ' + d['ctx_a'] + ' ' + d['ctx_b'].capitalize()),
            [_sb_hellaswag_pre(e) for e in d['endings']], int(d['label']))),
        'arc_easy': (('allenai/ai2_arc', 'ARC-Easy'), 'test', lambda d: mc(
            f'Question: {d["question"]}\nAnswer:', d['choices']['text'], d['choices']['label'].index(d['answerKey']))),
        'arc_challenge': (('allenai/ai2_arc', 'ARC-Challenge'), 'test', lambda d: mc(
            f'Question: {d["question"]}\nAnswer:', d['choices']['text'], d['choices']['label'].index(d['answerKey']))),
        'piqa': (('baber/piqa',), 'validation', lambda d: mc(
            f'Question: {d["goal"]}\nAnswer:', [d['sol1'], d['sol2']], int(d['label']))),
        'winogrande': (('allenai/winogrande', 'winogrande_xl'), 'validation', wino),
        # MMLU in the cloze form (the answer text scored, as ARC): the lettered form (" A".." D") only measures a
        # small model's favourite letter (it read a constant 24.4 % at every step)
        'mmlu': (('cais/mmlu', 'all'), 'test', lambda d: mc(
            f'The following are questions (with answers) about {d["subject"].replace("_", " ")}.'
            f'\n\nQuestion: {d["question"].strip()}\nAnswer:', [str(c) for c in d['choices']], int(d['answer']))),
    }
    for name, (ds, split, fmt) in src.items():
        try:
            rows = load_dataset(*ds, split=split)
        except Exception as e:                           # noqa: BLE001
            print(f'--eval_bench: {name} not loaded ({e!r}); skipped', flush=True)
            continue
        idx = list(range(len(rows)))
        if 0 < N < len(idx):
            idx = sorted(random.Random(1234).sample(idx, N))     # the same subset at every eval
        _sb_tasks[name] = [fmt(rows[i]) for i in idx]
    print('--eval_bench: ' + ', '.join(f'{k} {len(v)}' for k, v in _sb_tasks.items()), flush=True)


def _sb_report(step, tag):
    """EVALSB lines for the weights in place, one per benchmark."""
    res = _eval_results.setdefault('bench', {}).setdefault(tag, {})
    for name, items in _sb_tasks.items():
        t0 = time.time()
        nats = _bl_nats([c for _, cs, _ in items for c in cs])
        hit, hitn, chance, off = 0, 0, 0.0, 0
        for gold, cs, ln in items:
            v = nats[off:off + len(cs)]
            hit += int(np.argmin(v) == gold)
            hitn += int(np.argmin(v / np.asarray(ln)) == gold)
            chance += 1.0 / len(cs)
            off += len(cs)
        n = len(items)
        res[name] = dict(acc=100.0 * hit / n, acc_norm=100.0 * hitn / n, n=n, chance=100.0 * chance / n)
        _emit(f'EVALSB step {step:10} {tag:6} {name:13} n{n:6} acc {res[name]["acc"]:5.1f}% '
              f'norm {res[name]["acc_norm"]:5.1f}% chance {res[name]["chance"]:4.1f}% | wall {time.time() - t0:.1f}s')


def _bench_eval(step):
    """EVALSB (see --eval_bench) on the first --weight_ema average (live weights without one, and
    under --eval), like EVALBL."""
    if not _sb_tasks:
        _sb_load(args.eval_bench)
    T = next(iter(globals().get('_wema') or {}), None)
    if T is None:
        _sb_report(step, 'live')
        return
    _wema_swap(T)
    try:
        _sb_report(step, f'ema{T // 1000}K' if T % 1000 == 0 else f'ema{T}')
    finally:
        _wema_swap(T)


_WP_SRC = ('euclaise/writingprompts', 'test')
_wp_prompts = []             # fixed prompt texts, the same at every eval


def _wp_clean(t):
    """A WritingPrompts prompt, its tag and the dataset's tokenized spacing undone."""
    t = re.sub(r'^\s*\[\s*\w+\s*\]\s*', '', t).replace('``', '"').replace("''", '"')
    t = re.sub(r' ([.,!?;:%)\]])', r'\1', t)
    t = re.sub(r" (n't|'s|'re|'ve|'ll|'d|'m)\b", r'\1', t)
    return re.sub(r'([(\[]) ', r'\1', t).strip()


def _wp_samples(step):
    """GENW: the --eval_wp fixed WritingPrompts prompts, each continued for --eval_wp_len
    tokens, one log line each, for reading across evals."""
    if not _wp_prompts:
        from datasets import load_dataset
        for ex in load_dataset(*_WP_SRC[:1], split=_WP_SRC[1], streaming=True):
            p = _wp_clean(ex['prompt'])
            if 40 <= len(p) <= 300:
                _wp_prompts.append(p)
            if len(_wp_prompts) >= args.eval_wp:
                break
    dev = next(model.parameters()).device
    with _EvalState(), torch.random.fork_rng(devices=[dev] if dev.type == 'cuda' else []):
        torch.manual_seed(step)
        for k, p in enumerate(_wp_prompts):
            prompt = _prompt_ids(p + '\n')
            out = model.generate(prompt, args.eval_wp_len, temperature=args.temperature)
            # the prompt in bold (ANSI, for a terminal) and closed by ‖, so the continuation's
            # start shows in any viewer
            _emit(f'GENW step {step:10} [{k}]: \033[1m{_render(prompt)}\033[0m ‖ {_render(out)}')


_VIDEO_VARIANTS = ((True, True, ''), (False, True, '-blind'), (True, False, '-deaf'),
                   (False, False, '-off'))


def _kfmt(x):
    """A 7-wide number: 9999.9, then 26.9K, 9999.9K, 12.3M, ..., 9999.9G, then 1.2e+13 (the MEM tau columns)."""
    if not math.isfinite(x) or x >= 1e13:
        return f'{x:7.1e}' if math.isfinite(x) else f'{x:>7}'
    for d, u in ((1e9, 'G'), (1e6, 'M'), (1e3, 'K')):
        if x >= 10 * d:
            return f'{x / d:6.1f}{u}'
    return f'{x:7.1f}'


_SAT_G = 4.6                   # SAT lines: |g| beyond which sigmoid'(g) < 0.01 (sigmoid within 1 % of 0 or 1)


def _mem_lines(step):
    """MEM, one line per ConvDelta block and group of heads, per head: w the base window (ticks); hm, p50 and p90
    the effective window tau = -1/log a (ticks), uncapped, over every token, grid position and training call
    since the last MEM line: hm = 1 / mean(1/tau), the harmonic mean (the head's mean forgetting rate per tick,
    robust to the few gates that keep their memory forever), p50 and p90 the median and 90th percentile (each
    call's, from a sample, averaged in log); beta the mean write strength (last training window); S the mean
    Frobenius norm of the memory in the training state. Training only (the statistics come from its windows)."""
    if model.cd is None or model.cd[0].stats is None:
        return
    dff, off, fits = model.dff, 0, []
    if model.cd[0].tern:             # --cd_mem tern: one line per block, the heads summarized
        for bi, b in enumerate(model.cd):
            if b.mem_acc is None:
                continue
            a = (b.mem_acc / max(1, b.mem_n)).float()
            b.mem_acc, b.mem_n = None, 0
            fl, ng, nr, zm = a
            q = torch.tensor([0.1, 0.5, 0.9])
            fq, zq = torch.quantile(fl, q).tolist(), torch.quantile(zm, q).tolist()
            vn = b.tv.detach().float().norm(dim=0)                                  # |v_h| per head
            vq = torch.quantile(vn, q).tolist()
            _emit(f'MEM step {step:10} block {bi:2} tern {b.H} heads: flip% p10/50/90 '
                  + '/'.join(f'{100 * x:.2f}' for x in fq)
                  + f' still {int((fl < 0.001).sum())} always {int((fl > 0.999).sum())}'
                  + f' s=-1% {100 * ng.mean().item():.1f} |z| p10/50/90 ' + '/'.join(f'{x:.3g}' for x in zq)
                  + f' |z|<1 % {100 * nr.mean().item():.1f} |v| p10/50/90 ' + '/'.join(f'{x:.3g}' for x in vq))
        return
    for bi, b in enumerate(model.cd):
        nm = b.H * b.d * b.d
        Sv = None
        if dff is not None and dff.dim() == 4:
            Sm = dff[:, off:off + nm].detach().float().reshape(dff.shape[0], b.H, b.d * b.d, -1)
            Sv = Sm.norm(dim=2).mean((0, 2)).tolist()
        off += b.state_ch
        w = b.tau or (-b.lam.detach().float()).exp().tolist()   # (--cd_tau: the fixed windows)
        be = b.stats[1].tolist()
        if b.mem_acc is not None:
            a = (b.mem_acc / max(1, b.mem_n)).double()
            hm = (1.0 / a[0].clamp_min(1e-300)).tolist()
            p50, p90 = a[1].exp().tolist(), a[2].exp().tolist()
            sat = (b.sat_acc / max(1, b.mem_n)).double() * 100 if b.sat_acc is not None else None
            b.mem_acc, b.mem_n, b.sat_acc = None, 0, None
        else:
            hm = p50 = p90 = [float('nan')] * b.H
            sat = None
        tail = ''                                    # the block's penalties, on its last line
        if args.tau_l2 and getattr(b, 'tau_pen', None) is not None:
            tail += f' L2 {float(b.tau_pen):.2e}'
        if args.tau_pl and getattr(b, 'tau_pl_kl', None) is not None:
            tail += f' PL {b.tau_pl_kl:.3f}'
        if args.tau_ladder and getattr(b, 'lad_pen', None) is not None:
            tail += f' LAD {b.lad_pen:.3f}'
        if getattr(b, 'tg_share', None) is not None:
            tail += ' TG>1e4..8 %' + ''.join(f' {100 * x:.2g}' for x in b.tg_share.tolist())
        G = 4                                        # heads per line: keeps a line under ~230 characters
        for h0 in range(0, b.H, G):
            hs = range(h0, min(b.H, h0 + G))
            grp = f' h{h0:2}-{hs[-1]:<2}' if b.H > G else ''
            _emit(f'MEM step {step:10} block {bi:2}{grp} w' + ''.join(f'{w[h]:6.1f}' if w[h] < 100 else f'{w[h]:6.0f}' for h in hs) +   # fixed widths: columns align; 1 decimal below 100 (p50 / w for the short heads)
                  ' hm' + ''.join(' ' + _kfmt(hm[h]) for h in hs) +
                  ' p50' + ''.join(' ' + _kfmt(p50[h]) for h in hs) +
                  ' p90' + ''.join(' ' + _kfmt(p90[h]) for h in hs) +
                  ' beta' + ''.join(f'{be[h]:5.2f}' for h in hs) +
                  (' S' + ''.join(f'{Sv[h]:8.2f}' for h in hs) if Sv is not None else '') +
                  (tail if hs[-1] == b.H - 1 else ''))
        if sat is not None:          # SAT: per kind, the mean over the heads / the worst head (its index), %
            _emit(f'SAT step {step:10} block {bi:2} % of entries |g| > {_SAT_G}'
                  + (' (a: tau > 65536 / a < 0.01)' if b.sig else '') + ' (mean/max head):' + ''.join(
                f' {nm} {sat[j].mean().item():5.2f}/{sat[j].max().item():5.1f} h{int(sat[j].argmax()):<2}'
                for j, nm in enumerate(('a_hi', 'a_lo', 'b_hi', 'b_lo'))) +
                f' a=0 {sat[4].mean().item():5.2f}/{sat[4].max().item():5.1f}')
        # floor: heads whose median window is within 10 % of the default gate's minimum w/2 (tau = w / 2 sigma(g));
        # only that gate form has one (--cd_ceil, --cd_band and --cd_tau differ)
        fl = (sum(1 for h in range(b.H) if p50[h] < 0.55 * w[h])
              if not (b.ceil or b.band or b.tau is not None or b.zgate is not None or b.sig) else None)
        fits.append(_pl_fit(w, p50) + (fl,))
    # MEMFIT: do the effective windows still follow a power law over the heads (as the base ladder does)?
    fl_on = all(f[3] is not None for f in fits)
    _emit(f'MEMFIT step {step:10} p50 = c w^b, per block: b c rms' + (' floor' if fl_on else '') +
          ''.join(f' | {f[0]:5.3f} {f[1]:5.3f} {f[2]:5.3f}' + (f' {f[3]:2}' if fl_on else '') for f in fits))


def _pl_fit(w, t):
    """The MEMFIT power law of one block: the heads' effective windows t (MEM p50) sorted, against their base
    windows w sorted, fitted in log-log: ln t = ln c + b (ln w - mean ln w) + mean ln w. b the exponent (1: the
    base ladder's shape, < 1: compressed, the long heads shortened more), c the ratio of the geometric means
    (the shortening at the ladder's centre), rms the residual (ln units: 0.1 is ~10 %; small = still a power
    law). nan when fewer than 3 usable heads or the base windows are all equal."""
    pr = sorted((math.log(a), math.log(b)) for a, b in zip(sorted(w), sorted(t))
                if a > 0 and b > 0 and math.isfinite(a) and math.isfinite(b))
    n = len(pr)
    if n < 3:
        return (float('nan'),) * 3
    mx, my = sum(x for x, _ in pr) / n, sum(y for _, y in pr) / n
    sxx = sum((x - mx) ** 2 for x, _ in pr)
    if sxx <= 1e-12:
        return (float('nan'), math.exp(my - mx), float('nan'))
    bb = sum((x - mx) * (y - my) for x, y in pr) / sxx
    rms = math.sqrt(sum((y - my - bb * (x - mx)) ** 2 for x, y in pr) / n)
    return (bb, math.exp(my - mx), rms)


def _heldout_eval(step):
    """Every eval corpus: EVAL/EVALB, then for text corpora EVALX, EVALG and EVALI (first
    text corpus only). An image corpus is scored with its images and again blind (image grid
    zeroed); the gap is what the model takes from the image. Failures are reported and
    never take the training run down."""
    text = [c for c in _eval_corpus_names() if c not in _MEDIA_DATASETS]
    # --eval_rare: the slow / low-value evals only at every Nth eval (all of them under --eval)
    rare = args.eval or not args.eval_rare or not args.eval_interval or \
        (step // args.eval_interval) % args.eval_rare == 0
    _mem_lines(step)
    for corpus in _eval_corpus_names():
        if _eval_failed.get(corpus):
            continue
        try:
            docs = _eval_docs(corpus)
            if not docs:
                print(f'WARNING: no usable held-out documents for "{corpus}"; skipping it')
                continue
            if corpus in _IMAGE_DATASETS:
                _score(step, corpus, docs, _eval_imgs[corpus])
                _score(step, corpus, docs, tag=f'{corpus}-blind')
                continue
            if corpus in _VIDEO_DATASETS:
                # with picture and sound, then each sense removed, then both: the gaps are what
                # the model takes from each
                # --streams 3: no blind passes (without a picture the input looks like a text
                # row and both caption streams say <NUL> -- they measured nothing)
                variants = [v for v in _VIDEO_VARIANTS if v[0] or v[1] is False or
                            model.streams != 3]
                for see, hear, sfx in variants:
                    if (see or hear) or rare:
                        _score(step, corpus, docs, tag=corpus + sfx, bands=rare,
                               clips=[v.variant(see, hear) for v in _eval_vids[corpus]])
                if args.inner_voice or _NUL_ID is not None:   # EVALF: every word its own
                    for see, hear, sfx in variants:
                        if see or hear:
                            _score(step, corpus, docs, tag=corpus + sfx, free=True,
                                   clips=[v.variant(see, hear) for v in _eval_vids[corpus]])
                continue
            _score(step, corpus, docs)
        except Exception as e:
            print(f'WARNING: eval failed at step {step} on "{corpus}": {e!r}; disabling it',
                  flush=True)
            _eval_failed[corpus] = True
            continue
        for fn, on in ((_reach_eval, args.eval_reach and (rare or args.eval_reach_every)), (_gen_eval, args.eval_gen),
                       (_recent_eval, args.eval_recent and corpus == text[0]),
                       (_warm_eval, args.eval_warm and corpus == text[0]),
                       (_info_eval, args.eval_info and rare and corpus == text[0])):
            if on:
                try:
                    fn(step, corpus, docs)
                except Exception as e:
                    print(f'WARNING: {fn.__name__} failed at step {step} on "{corpus}": {e!r}',
                          flush=True)
    for fn, on in ((_cloze_eval, args.eval_cloze), (_pairs_eval, args.eval_pairs), (_qa_eval, args.eval_qa),  # corpus-free
                   (_hold_eval, args.eval_hold), (_free_eval, args.eval_free and rare),
                   (_wp_samples, args.eval_wp),
                   (_babylm_eval, args.eval_babylm and (args.eval or not args.eval_interval or
                                                        (step // args.eval_interval) % args.eval_babylm == 0)),
                   (_bench_eval, args.eval_bench and (args.eval or not args.eval_interval or
                                                      (step // args.eval_interval) % max(1, args.eval_bench_every) == 0))):
        if on and not _eval_failed.get(fn.__name__):
            try:
                fn(step)
            except Exception as e:
                print(f'WARNING: {fn.__name__} failed at step {step}: {e!r}; disabling it',
                      flush=True)
                _eval_failed[fn.__name__] = True


_free_anchor = []            # [real nats, shuffled nats, pairs] on held-out chunk pairs, built once


def _free_anchors(C):
    """--free_run / EVALL fluency anchors: the judge's nats on a held-out chunk of C tokens
    after the chunk before it (real, 100%), and on it with its words shuffled (0%)."""
    global _judge
    if _judge is None:
        _judge = _Judge(args.eval_gen_judge)
    if not _free_anchor:
        rng, real, shuf = random.Random(1234), [], []
        for d in _eval_docs(_eval_corpus_names()[0]):
            q = _doc_tokens(d)
            if len(q) < 1 + 2 * C:
                continue
            p, c = _decode_plain(q[1:1 + C]), _decode_plain(q[1 + C:1 + 2 * C])
            sw = c.split()
            rng.shuffle(sw)
            a, b = _judge.cond_nll(p, c), _judge.cond_nll(p, ' ' + ' '.join(sw))
            if a is not None and b is not None:
                real.append(a); shuf.append(b)
        _free_anchor[:] = [float(np.mean(real)), float(np.mean(shuf)), len(real)]
    return _free_anchor


def _free_streams(R, N, W, C):
    """R streams from one zero state, never reset, for N tokens. Every chunk of C words
    (<NUL> dropped) is judged after the chunk before it: nats, fluency between _free_anchors'
    real (100%) and shuffled (0%), and coh = nats without the previous chunk minus with it
    (does it still follow itself?). -> (one dict per W-token window: those, rep1 / distinct2
    of the window's text, the <NUL> share, each register's RMS (does the state settle, grow
    or die?); each stream's tokens, <NUL> included)."""
    fr, fs, _ = _free_anchors(C)
    dev = next(model.parameters()).device
    model.eval()
    dff = model.new_state(R, dev)
    x = torch.full((R,), _NULL, dtype=torch.long, device=dev)
    toks = [[] for _ in range(R)]           # every sample, <NUL> included
    words = [[] for _ in range(R)]          # <NUL> dropped
    done = [0] * R                          # words already judged (whole chunks)
    prev = [None] * R                       # the last judged chunk's text
    win, out = dict(n=[], n0=[], rms=[]), []
    with torch.no_grad():
        for t in range(N):
            dff, o = model.step(x, dff)
            logits = model.text_dec(o)
            if not (dff.isfinite().all() and logits.isfinite().all()):
                print(f'FREE step {t}: NaN/Inf in the state or logits -- stopping', flush=True)
                break
            prob = F.softmax(logits.float() / max(args.temperature, 1e-6), dim=-1)
            b = torch.multinomial(_truncate(prob), 1)[:, 0]
            x = torch.where(b == _NUL_ID, torch.full_like(b, _PAD), b) if _NUL_ID is not None else b
            win['rms'].append(_reg_rms(dff).mean(0).cpu())
            for r, v in enumerate(b.tolist()):
                toks[r].append(v)
                if v != _NUL_ID:
                    words[r].append(v)
            for r in range(R):              # judge each finished chunk after the one before
                while len(words[r]) - done[r] >= C:
                    txt = _decode_plain(words[r][done[r]:done[r] + C])
                    done[r] += C
                    if prev[r] is not None and txt.strip():
                        n1 = _judge.cond_nll(prev[r], txt)
                        n0 = _judge.cond_nll(_NO_PROMPT, txt.lstrip())
                        if n1 is not None and n0 is not None:
                            win['n'].append(n1); win['n0'].append(n0)
                    prev[r] = txt
            if (t + 1) % W == 0 or t + 1 == N:
                lo = t + 1 - len(win['rms'])
                reps, d2s, nul = [], [], []
                for r in range(R):
                    seg = toks[r][lo:t + 1]
                    nul.append(sum(v == _NUL_ID for v in seg) / len(seg))
                    txt = _decode_plain(seg)
                    if txt.split():
                        w = txt.split()
                        bg = list(zip(w, w[1:]))
                        reps.append(_rep1(txt)); d2s.append(len(set(bg)) / len(bg) if bg else 0.0)
                g = float(np.mean(win['n'])) if win['n'] else float('nan')
                out.append(dict(lo=lo, hi=t + 1, chunks=len(win['n']), nats=g,
                                fluency=100.0 * (fs - g) / (fs - fr) if fs > fr else float('nan'),
                                coh=float(np.mean(np.array(win['n0']) - np.array(win['n'])))
                                if win['n'] else float('nan'),
                                rep1=float(np.mean(reps)) if reps else float('nan'),
                                distinct2=float(np.mean(d2s)) if d2s else float('nan'),
                                nul=100.0 * float(np.mean(nul)),
                                rms=torch.stack(win['rms']).mean(0).tolist()))
                win = dict(n=[], n0=[], rms=[])
                yield out[-1], toks


def _free_run():
    """--free_run: _free_streams over --free_rows streams of N tokens, a FREE line per window."""
    R, N, W, C = args.free_rows, args.free_run, args.free_window, args.free_chunk
    fr, fs, na = _free_anchors(C)
    print(f'FREE anchors: {na} held-out chunk pairs, real {fr:.4f} shuffled {fs:.4f} '
          f'nats/token; {R} streams x {N} tokens, window {W}, chunk {C}', flush=True)
    t0, toks = time.time(), None
    for w, toks in _free_streams(R, N, W, C):
        js = (f'chunks {w["chunks"]:4d} nats {w["nats"]:.4f} fluency {w["fluency"]:5.1f}% '
              f'coh {w["coh"]:+.4f}') if w['chunks'] else 'chunks    0' + ' ' * 37
        print(f'FREE tokens {w["lo"]:8d}-{w["hi"]:<8d} {js} rep1 {w["rep1"]:.3f} distinct2 '
              f'{w["distinct2"]:.3f} nul {w["nul"]:4.1f}% rms '
              f'{"/".join(f"{v:.4f}" for v in w["rms"])} wall {time.time() - t0:.0f}s', flush=True)
    if args.free_save and toks:
        with open(args.free_save, 'w') as f:
            for r in range(R):
                print(f'===== stream {r} ({len(toks[r])} tokens) =====\n{_decode_plain(toks[r])}\n',
                      file=f)
        print(f'FREE: text saved to {args.free_save}')


def _free_eval(step):
    """EVALL: --free_run in short, during training: --free_rows streams of --eval_free tokens
    from one zero state, never reset (the same seed every eval, so evals are paired). Per
    --free_window window, fluency (each chunk judged after the one before; real held-out
    text 100%, shuffled 0%); drift = last window minus first; and over the run coh, rep1,
    the <NUL> share and the slowest register's RMS in the last window."""
    t0 = time.time()
    dev = next(model.parameters()).device
    with _EvalState(), torch.random.fork_rng(devices=[dev] if dev.type == 'cuda' else []):
        torch.manual_seed(1234)
        ws = [w for w, _ in _free_streams(args.free_rows, args.eval_free, args.free_window,
                                          args.free_chunk)]
    ws = [w for w in ws if w['chunks']]
    if not ws:
        return
    fl = [w['fluency'] for w in ws]
    _eval_results['free'] = dict(fluency=fl, drift=fl[-1] - fl[0],
                                 coh=float(np.mean([w['coh'] for w in ws])),
                                 rep1=float(np.mean([w['rep1'] for w in ws])))
    _emit(f'EVALL step {step:10} streams {args.free_rows} tokens {args.eval_free} | fluency '
          f'{"/".join(f"{v:.1f}" for v in fl)} drift {fl[-1] - fl[0]:+.1f} | coh '
          f'{_eval_results["free"]["coh"]:+.4f} rep1 {_eval_results["free"]["rep1"]:.3f} nul '
          f'{np.mean([w["nul"] for w in ws]):.1f}% rms1 {ws[-1]["rms"][0]:.4f} '
          f'wall {time.time() - t0:.0f}s')


def _prompt_tune():
    """--prompt_tune: the EVALG prompts, continued from four kinds of start, all scored alike.
      none   zero state, no prompt (what the continuation costs the model unprompted)
      cold   zero state, read the prompt (EVALG)
      warm   free-run --prompt_warm tokens from zero, then read the prompt
      tune   the initial registers h0 optimized by Adam, BPTT through the prompt, so the model
             predicts the prompt from h0 (weights frozen); then read the prompt from h0. One
             variant per --prompt_tune_cap: each register's RMS held to at most cap x its level
             after reading the prompts cold (0 = no cap)
    Per method: pnll, the model's nats/token on the prompt; cont, on the real continuation
    after it (teacher-forced); then a sampled continuation judged as in EVALG (fluency, delta =
    the judge's nats without the prompt minus with it) and its rep1. rms: the start state's
    per-register RMS."""
    global _judge
    dev = next(model.parameters()).device
    if _judge is None:
        _judge = _Judge(args.eval_gen_judge)
    corpus = _eval_corpus_names()[0]
    items = _gen_prompts(corpus, _eval_docs(corpus))
    C, B = args.eval_gen_len, args.prompt_tune_batch
    caps = [float(c) for c in args.prompt_tune_cap.split(',')]
    model.eval()
    for q in model.parameters():
        q.requires_grad_(False)

    def run(h, ids):
        """Teacher-force ids [b, T] from state h: (nats [b, T-1], end state, last logits)."""
        ce = []
        for t in range(ids.shape[1]):
            h, o = model.step(ids[:, t], h)
            logits = model.text_dec(o).float()
            if t + 1 < ids.shape[1]:
                ce.append(F.cross_entropy(logits, ids[:, t + 1], reduction='none'))
        return (torch.stack(ce, 1) if ce else None), h, logits

    def sample(h, logits, n):
        out = []
        for _ in range(n):
            prob = F.softmax(logits / max(args.temperature, 1e-6), dim=-1)
            b = torch.multinomial(_truncate(prob), 1)[:, 0]
            out.append(b)
            x = torch.where(b == _NUL_ID, torch.full_like(b, _PAD), b) if _NUL_ID is not None else b
            h, o = model.step(x, h)
            logits = model.text_dec(o).float()
        return torch.stack(out, 1).tolist(), h

    methods = ['none', 'cold', f'warm{args.prompt_warm}'] + \
        [f'tune{args.prompt_tune}_cap{c:g}' for c in caps]
    res = {m: dict(pnll=[], cont=[], gen=[], rms=[]) for m in methods}
    nat = None
    t0 = time.time()
    for c0 in range(0, len(items), B):
        chunk = items[c0:c0 + B]
        b = len(chunk)
        P = torch.tensor([it[0] for it in chunk], device=dev)                 # [b, 1+P]
        R = torch.tensor([it[5] for it in chunk], device=dev)                 # [b, C]
        zero = model.new_state(b, dev)

        def score(m, h0, read_prompt=True):
            with torch.no_grad():
                if read_prompt:
                    ce, h, lg = run(h0, torch.cat([P, R], 1))
                    res[m]['pnll'] += ce[:, :P.shape[1] - 1].mean(1).tolist()
                    res[m]['cont'] += ce[:, P.shape[1] - 1:].mean(1).tolist()
                    _, h, lg = run(h0, P)
                else:
                    ce, _, _ = run(h0, torch.cat([P[:, :1], R], 1))
                    res[m]['cont'] += ce.mean(1).tolist()
                    _, h, lg = run(h0, P[:, :1])
                res[m]['rms'].append(_reg_rms(h0).cpu())
                with torch.random.fork_rng(devices=[dev] if dev.type == 'cuda' else []):
                    torch.manual_seed(1234 + c0)
                    res[m]['gen'] += sample(h, lg, C)[0]
            return h

        score('none', zero, read_prompt=False)
        h_cold = score('cold', zero)
        nat_c = _reg_rms(h_cold).mean(0)
        nat = nat_c if nat is None else nat + nat_c
        with torch.no_grad(), torch.random.fork_rng(devices=[dev] if dev.type == 'cuda' else []):
            torch.manual_seed(4321 + c0)
            h = zero
            x = torch.full((b,), _NULL, dtype=torch.long, device=dev)
            lg = None
            for _ in range(args.prompt_warm):
                h, o = model.step(x, h)
                lg = model.text_dec(o).float()
                s_ = torch.multinomial(_truncate(F.softmax(lg / max(args.temperature, 1e-6), -1)), 1)[:, 0]
                x = torch.where(s_ == _NUL_ID, torch.full_like(s_, _PAD), s_) if _NUL_ID is not None else s_
        score(methods[2], h)
        for cap, m in zip(caps, methods[3:]):
            h0, log = _tune_state(P, args.prompt_tune, cap, nat_c)
            print(f'TUNE prompts {c0}-{c0 + b - 1} {m} prompt nats by iter {log} '
                  f'wall {time.time() - t0:.0f}s', flush=True)
            score(m, h0)
    nat = (nat / -(-len(items) // B)).tolist()
    texts = {}
    for m in methods:
        g_n, gd, reps = [], [], []
        texts[m] = []
        for (prompt, ptxt, a, b_, u, _), out in zip(items, res[m]['gen']):
            ctxt = _decode_plain(out)
            texts[m].append(ctxt)
            n = _judge.cond_nll(ptxt, ctxt) if ctxt.strip() else None
            n0 = _judge.cond_nll(_NO_PROMPT, ctxt.lstrip()) if n is not None else None
            if n0 is None:
                continue
            g_n.append(n); gd.append(n0 - n); reps.append(_rep1(ctxt))
        r_, s_ = np.mean([it[2] for it in items]), np.mean([it[3] for it in items])
        g = float(np.mean(g_n))
        rr = torch.cat(res[m]['rms']).mean(0).tolist()
        pn = f'{np.mean(res[m]["pnll"]):.4f}' if res[m]['pnll'] else '     -'
        print(f'TUNE {m:16} prompts {len(g_n)} pnll {pn} cont {np.mean(res[m]["cont"]):.4f} | '
              f'judge {g:.4f} fluency {100.0 * (s_ - g) / (s_ - r_):5.1f}% delta {np.mean(gd):+.4f} '
              f'rep1 {np.mean(reps):.3f} | rms {"/".join(f"{v:.4f}" for v in rr)}', flush=True)
    print(f'TUNE natural register RMS after a cold prompt: {"/".join(f"{v:.4f}" for v in nat)}; '
          f'real-continuation delta {np.mean([it[4] - it[2] for it in items]):+.4f}; '
          f'wall {time.time() - t0:.0f}s', flush=True)
    if args.prompt_tune_save:
        with open(args.prompt_tune_save, 'w') as f:
            for k, it in enumerate(items):
                print(f'===== prompt {k} =====\n{it[1]}\n----- real -----\n{_decode_plain(it[5])}', file=f)
                for m in methods:
                    print(f'----- {m} -----\n{texts[m][k]}', file=f)
                print(file=f)
        print(f'TUNE: texts saved to {args.prompt_tune_save}')


if args.free_run:
    _free_run()
    raise SystemExit(0)

if args.doc_score:
    _recs = _load_doc_records()
    _held = [q[:args.doc_log_len] for q in (_doc_tokens(d) for d in _eval_docs(_eval_corpus_names()[0]))
             if len(q) >= 2]
    _rows = [(list(q[:-1]), list(q[1:])) for _, _, q, _ in _recs] + [(q[:-1], q[1:]) for q in _held]
    if args.doc_ablate:
        # the mean register state over the held-out documents, every position and token
        _dev = next(model.parameters()).device
        _sum, _n = 0.0, 0
        with _EvalState(), torch.no_grad():
            for _c, _X, _Y, _M in _batches([(q[:-1], q[1:]) for q in _held]):
                model.dff = None
                for _t in range(_X.shape[1]):
                    model(_X[:, _t])
                    _m = _M[:, _t].bool()
                    if _m.any():
                        _sum = _sum + model.regs(model.dff[_m]).double().sum(0, keepdim=True)
                        _n += int(_m.sum())
        model._read_mean = (_sum / _n).float().to(_dev)
        model._ablate = {int(k) - 1 for k in args.doc_ablate.split(',')}
        print(f'--doc_ablate: registers {args.doc_ablate} read as their mean state', flush=True)
    _ce = _ce_pairs(_rows)
    with open(args.doc_score, 'w') as f:
        for k, c in enumerate(_ce):
            r = dict(kind='train', start=int(_recs[k][0]), end=int(_recs[k][1])) if k < len(_recs) \
                else dict(kind='heldout', idx=k - len(_recs))
            r.update(n=len(c), nats=float(c.mean()), step=_start_step, ablate=args.doc_ablate)
            if args.doc_tokens:
                r['ce'] = [round(float(x), 4) for x in c]
            print(json.dumps(r), file=f)
    print(f'--doc_score: {len(_recs)} training records, {len(_held)} held-out documents at step '
          f'{_start_step} -> {args.doc_score}')
    raise SystemExit(0)

if args.attn_probe:
    if model.attn is None:
        raise SystemExit('--attn_probe needs an --attn model')
    _at = model.attn
    _docs = [_doc_tokens(d) for d in _eval_docs(_eval_corpus_names()[0])[:args.attn_probe]]
    _rows = [(q[:-1], q[1:]) for q in _docs]
    _dev = next(model.parameters()).device

    def _probe_pass(flags, feats=False):
        """Score _rows from a zero state with model.attn.probe = flags -> (mean token loss, features)."""
        _at.probe = flags
        tot, n, F_e, F_x, T_, D_ = 0.0, 0, [], [], [], []
        try:
            with _EvalState(), torch.no_grad():
                for c0, (_c, X, Y, M) in zip(range(0, len(_rows), _EVAL_BATCH), _batches(_rows)):
                    dff = model.new_state(X.shape[0], _dev)
                    for t in range(X.shape[1]):
                        dff, o = model.step(X[:, t], dff)
                        lg = model.text_dec(o)
                        m = M[:, t]
                        ce = F.cross_entropy(lg.float(), Y[:, t].clamp(min=0), reduction='none')
                        tot += float(ce[m].sum())
                        n += int(m.sum())
                        if feats and m.any():
                            F_e.append(dff[m, -_at.R:].flatten(1).float().cpu())
                            F_x.append(o[m].float().mean(dim=(2, 3)).cpu())
                            T_.append(torch.full((int(m.sum()),), float(t)))
                            D_.append(c0 + m.nonzero()[:, 0].cpu())
        finally:
            _at.probe = None
        return tot / max(n, 1), (F_e, F_x, T_, D_)

    # 1. ATTNAGE: attention mass by age band, per head, against a uniform read of the written slots
    acc = dict(mass=torch.zeros(_at.H, _at.W + 1, device=_dev), unif=torch.zeros(_at.W + 1, device=_dev),
               eff=torch.zeros(_at.H, device=_dev), nvalid=0.0, reads=0)
    base, (F_e, F_x, T_, D_) = _probe_pass(acc, feats=True)
    bands = ((1, 1), (2, 4), (5, 16), (17, 64), (65, 256), (257, _at.W))
    ages = torch.arange(_at.W, 0, -1, device=_dev)                  # slot j holds age W - j
    def _band(v):
        return [float(v[:_at.W][(ages >= lo) & (ages <= hi)].sum()) for lo, hi in bands] + [float(v[_at.W])]
    u = _band(acc['unif'])
    lab = [f'{lo}' if lo == hi else f'{lo}-{hi}' for lo, hi in bands] + ['sink']
    print(f'ATTNAGE step {_start_step} docs {len(_rows)} | mass share by age band (uniform-read share in brackets)')
    print('ATTNAGE uniform ' + ' '.join(f'{l} {x / sum(u):.3f}' for l, x in zip(lab, u)))
    print(f'ATTNAGE sharpness: slots + sink on offer per read {acc["nvalid"] / acc["reads"]:.1f}; effective '
          f'slots read (e^entropy) per head ' + ' '.join(f'{float(x) / acc["reads"]:.1f}' for x in acc['eff']))
    for h in range(_at.H):
        mb = _band(acc['mass'][h])
        print(f'ATTNAGE head {h} ' + ' '.join(f'{l} {x / sum(mb):.3f} (x{(x / sum(mb)) / max(ux / sum(u), 1e-9):.1f})'
                                            for l, x, ux in zip(lab, mb, u)))

    # 2. TIMEPROBE: ridge readout of the position in the document, fitted on half the documents
    T_all, D_all = torch.cat(T_), torch.cat(D_)
    fit = D_all % 2 == 0                                            # even documents fit, odd ones test
    for name, Fs in (('newest entry', F_e), ('pooled layer output', F_x)):
        Xf = torch.cat(Fs).double()
        for tgt_name, tgt in (('t', T_all.double()), ('log(1+t)', torch.log1p(T_all.double()))):
            mu, sd = Xf[fit].mean(0), Xf[fit].std(0) + 1e-6
            Zt = torch.cat([(Xf - mu) / sd, torch.ones(len(Xf), 1, dtype=Xf.dtype)], 1)
            A = Zt[fit]
            w = torch.linalg.solve(A.T @ A + 1e-2 * len(A) * torch.eye(A.shape[1], dtype=A.dtype), A.T @ tgt[fit])
            pred, y = Zt[~fit] @ w, tgt[~fit]
            r2 = 1 - float(((pred - y) ** 2).sum() / ((y - y.mean()) ** 2).sum())
            print(f'TIMEPROBE step {_start_step} {name:20} -> {tgt_name:9} held-out R2 {r2:.3f} '
                  f'(fit {int(fit.sum())} ticks of the even documents, test {int((~fit).sum())} of the odd)')

    # 3. ATTNORDER: what the ring's order is worth (no age table: only "what followed" and the newest)
    ln, _ = _probe_pass(dict(break_next=True))
    lq, _ = _probe_pass(dict(rand_newest=True))
    lb, _ = _probe_pass(dict(break_next=True, rand_newest=True))
    print(f'ATTNORDER step {_start_step} docs {len(_rows)} | base {base:.4f} | "what followed" random '
          f'{ln:.4f} ({ln - base:+.4f}) | query from a random slot {lq:.4f} ({lq - base:+.4f}) | both '
          f'{lb:.4f} ({lb - base:+.4f})')
    raise SystemExit(0)

if args.traj:
    # every layer's output (o_l = o_l-1 + d_l) and addend d_l, and every register: is an upper
    # layer's trajectory slower / lower-dimensional than the first's at the same clock?
    _held = [_doc_tokens(d) for d in _eval_docs(_eval_corpus_names()[0])]
    _held = [q for q in _held if len(q) > 65]
    _K, _C, _S = model.K, model.n_hidden, model.S
    _F, _dev = _C * _S * _S, next(model.parameters()).device
    _lags = [2 ** i for i in range(9)]
    _names = ['L1 out'] + [n for i in range(len(model.up)) for n in (f'L{i + 2} add', f'L{i + 2} out')]
    _names += [f'L{l + 1} DFF {k + 1}' for l in range(1 + len(model.up)) for k in range(_K)]
    _cap = {}
    _hooks = [u.register_forward_hook(
        lambda m, i, o, j=j: _cap.update({j: (i[0], o)})) for j, u in enumerate(model.up)]
    _st = {n: dict(s=torch.zeros(_F, dtype=torch.float64, device=_dev), q=0.0, n=0,
                   s2=torch.zeros(_C, _C, dtype=torch.float64, device=_dev),
                   ps=torch.zeros(_S * _S, _C, dtype=torch.float64, device=_dev),
                   d=[0.0] * len(_lags), dn=[0] * len(_lags), keep=[]) for n in _names}
    _per = args.traj // len(_held) + 1
    _meta = []                                       # (doc, tick) of each kept state
    _RB = 16                                         # rows per pass: the lag ring is 257 x rows x F
    with _EvalState(), torch.no_grad():
        for _c0 in range(0, len(_held), _RB):
            _rows = [(q, q[1:] + [0]) for q in _held[_c0:_c0 + _RB]]
            for _, _X, _Y, _M in _batches(_rows):
                model.dff = None
                _ring = {n: torch.zeros(_lags[-1] + 1, _X.shape[0], _F, dtype=torch.half, device=_dev)
                         for n in _names}
                for _t in range(_X.shape[1]):
                    _cap.clear()
                    model(_X[:, _t])
                    _sig = {}
                    for j in range(len(model.up)):
                        if j == 0:
                            _sig['L1 out'] = _cap[0][0]
                        _sig[f'L{j + 2} add'] = _cap[j][1]
                        _sig[f'L{j + 2} out'] = _cap[j][0] + _cap[j][1]
                    _regs = model.all_regs(model.dff).chunk(_K * (1 + len(model.up)), dim=1)
                    for i, r in enumerate(_regs):
                        _sig[f'L{i // _K + 1} DFF {i % _K + 1}'] = r
                    _m = _M[:, _t].bool()
                    _kp = (_t >= 64 and (_t - 64) % args.state_pca_stride == 0 and
                           (_t - 64) // args.state_pca_stride < _per)
                    if _kp:
                        _meta += [(_c0 + int(r), _t) for r in _m.nonzero()[:, 0]]
                    for n in _names:
                        z = _sig[n].float()
                        f = z.reshape(z.shape[0], -1)
                        _ring[n][_t % len(_ring[n])] = f.half()
                        if _t < 64 or not _m.any():
                            continue
                        st, f = _st[n], f[_m]
                        st['s'] += f.sum(0).double()
                        st['q'] += float((f.double() ** 2).sum())
                        st['n'] += f.shape[0]
                        p = z[_m].permute(0, 2, 3, 1)
                        st['ps'] += p.sum(0).reshape(_S * _S, _C).double()
                        p = p.reshape(-1, _C)
                        st['s2'] += (p.T @ p).double()
                        for li, L in enumerate(_lags):
                            if _t - L >= 64:
                                d = f - _ring[n][(_t - L) % len(_ring[n])][_m].float()
                                st['d'][li] += float((d.double() ** 2).sum())
                                st['dn'][li] += f.shape[0]
                        if _kp:
                            st['keep'].append(f.half().cpu())
    for h in _hooks:
        h.remove()
    _doc = torch.tensor([m[0] for m in _meta], device=_dev)
    _tk = torch.tensor([m[1] for m in _meta], device=_dev)
    _near = (_doc[:, None] == _doc[None, :]) & ((_tk[:, None] - _tk[None, :]).abs() < 128)
    print(f'TRAJ step {_start_step} docs {len(_held)} states {len(_meta)} (every '
          f'{args.state_pca_stride} ticks after 64) | rms, channel PR (of {_C}), state PR, TwoNN dim, '
          f'rho at lags {",".join(map(str, _lags))}, lag where rho < 0.5')
    for n in _names:
        st = _st[n]
        mu = st['s'] / st['n']
        var = st['q'] / st['n'] - float((mu ** 2).sum())           # E|s - mu|^2
        pm = st['ps'] / st['n']                                      # [S*S, C] position means
        cov = st['s2'] / (st['n'] * _S * _S) - pm.T @ pm / (_S * _S)
        cov = (cov + cov.T) / 2
        l = torch.linalg.eigvalsh(cov).clamp(min=0)
        cpr = float(l.sum() ** 2 / (l.pow(2).sum() + 1e-300))
        X = torch.cat(st['keep']).to(_dev).float()
        X = X - X.mean(0, keepdim=True)
        G = (X @ X.T).double()
        l = torch.linalg.eigvalsh(G).clamp(min=0)
        spr = float(l.sum() ** 2 / (l.pow(2).sum() + 1e-300))
        dg = G.diagonal()
        D2 = (dg[:, None] + dg[None, :] - 2 * G).clamp(min=0)
        D2[_near] = float('inf')
        r = D2.topk(2, dim=1, largest=False).values.sqrt()
        ok = (r[:, 0] > 0) & torch.isfinite(r[:, 1])
        dim = float(ok.sum() / (r[ok, 1] / r[ok, 0]).log().sum()) if ok.any() else float('nan')
        rho = [1 - (st['d'][i] / st['dn'][i]) / (2 * var) if st['dn'][i] and var > 0 else float('nan')
               for i in range(len(_lags))]
        half = next((_lags[i - 1] * 2 ** ((rho[i - 1] - 0.5) / (rho[i - 1] - rho[i])) if i else 0.5 / (1 - rho[0])
                     for i in range(len(_lags)) if rho[i] < 0.5), float('inf'))
        print(f'TRAJ {n:10} rms {math.sqrt(max(var, 0) / _F):7.4f} | PR ch {cpr:6.1f} state {spr:6.1f} | '
              f'twonn {dim:5.1f} | rho ' + ' '.join(f'{v:+.3f}' for v in rho) + f' | half {half:6.1f}')
    raise SystemExit(0)

if args.state_pca:
    # states from held-out documents: the first 64 ticks of each skipped, then one every stride
    _held = [_doc_tokens(d) for d in _eval_docs(_eval_corpus_names()[0])]
    _held = [q for q in _held if len(q) > 65]
    _per = args.state_pca // len(_held) + 1
    _cut = 64 + _per * args.state_pca_stride
    _keep, _K, _C = [], model.K, model.n_hidden
    with _EvalState(), torch.no_grad():
        for _c, _X, _Y, _M in _batches([(q[:_cut], q[1:_cut + 1]) for q in _held]):
            model.dff = None
            for _t in range(_X.shape[1]):
                model(_X[:, _t])
                if _t >= 64 and (_t - 64) % args.state_pca_stride == 0:
                    _m = _M[:, _t].bool()
                    if _m.any():
                        _keep.append(model.regs(model.dff[_m]).half().cpu())
    _S = torch.cat(_keep)[:args.state_pca]                       # [N, K*C, S, S]
    _N, _P = _S.shape[0], _S.shape[-1] ** 2
    _dev = next(model.parameters()).device

    def _spec(ev):
        """Eigenvalues (descending) -> participation ratio, components for 90% / 99% of variance."""
        ev = ev.clamp(min=0).double().sort(descending=True).values
        cum = ev.cumsum(0) / ev.sum()
        return (float(ev.sum() ** 2 / (ev ** 2).sum()), int((cum < 0.9).sum()) + 1,
                int((cum < 0.99).sum()) + 1)

    _out, _Gall = [], torch.zeros(_N, _N, dtype=torch.float64)
    for _k in range(_K):
        _R = _S[:, _k * _C:(_k + 1) * _C].float()                 # [N, C, S, S]
        _R = _R - _R.mean(0, keepdim=True)
        _tot = float((_R ** 2).sum() / _N)
        _sp = float((_R.mean((2, 3), keepdim=True) ** 2).sum() * _P / _N) / max(_tot, 1e-30)
        _F = _R.reshape(_N, -1)
        _G = torch.zeros(_N, _N, dtype=torch.float32, device=_dev)
        for _j in range(0, _F.shape[1], 4096):
            _b = _F[:, _j:_j + 4096].to(_dev)
            _G += _b @ _b.T
        _G = _G.double().cpu()
        _Gall += _G
        _full = _spec(torch.linalg.eigvalsh(_G))
        _V = _R.permute(0, 2, 3, 1).reshape(-1, _C).to(_dev)        # every position a sample
        _chan = _spec(torch.linalg.eigvalsh((_V.T @ _V).double().cpu()))
        _o = dict(register=_k + 1, window=model.windows[_k], var=_tot, spatial_mean_frac=_sp,
                  full_pr=_full[0], full_n90=_full[1], full_n99=_full[2], full_dim=_F.shape[1],
                  chan_pr=_chan[0], chan_n90=_chan[1], chan_n99=_chan[2], chan_dim=_C)
        _out.append(_o)
        print(f'STATEPCA step {_start_step:10d} DFF_{_k + 1} w={model.windows[_k]:g} var {_tot:9.3f} '
              f'spatial-mean {_sp * 100:5.1f}% | full {_F.shape[1]}: PR {_full[0]:7.1f} '
              f'n90 {_full[1]:5d} n99 {_full[2]:5d} | channels {_C}: PR {_chan[0]:6.1f} '
              f'n90 {_chan[1]:4d} n99 {_chan[2]:4d}', flush=True)
    _all = _spec(torch.linalg.eigvalsh(_Gall))
    print(f'STATEPCA step {_start_step:10d} ALL {_K * _C * _P} values: PR {_all[0]:7.1f} n90 {_all[1]:5d} '
          f'n99 {_all[2]:5d} | N {_N} states from {len(_held)} documents, stride {args.state_pca_stride} '
          f'(rank <= N)', flush=True)
    raise SystemExit(0)

if args.prompt_tune:
    _prompt_tune()
    raise SystemExit(0)

def _teach_pages(n):
    """The held-out qaipt pages after the first --teach_skip, as (page, [(q, a)])."""
    import pyarrow.parquet as pq
    out, seen = [], 0
    for f in _local_files('qaipt'):
        for text in pq.read_table(f, columns=['text']).column(0).to_pylist():
            if not _is_heldout(text):
                continue
            seen += 1
            if seen <= args.teach_skip:
                continue
            page, sep, rest = text.partition('\n\nQ: ')
            pairs = [tuple(x.split('\nA: ', 1)) for x in rest.split('\n\nQ: ')] if sep else []
            pairs = [qa for qa in pairs if len(qa) == 2 and qa[0].strip() and qa[1].strip()]
            if pairs and len(_tokenizer.encode(page)) < _QA_MAXLEN - 64:
                out.append((page, pairs))
            if len(out) >= n:
                return out
    return out


class _Teacher:
    """--teach_ask model: an instruction-tuned LM answers a question from the page, in a few words."""

    def __init__(self, name):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(name)
        self.lm = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to(args.device).eval()

    @torch.no_grad()
    def answer(self, page, q):
        msgs = [{'role': 'system', 'content': 'Answer the question from the text. Reply with only the answer, '
                                              'a few words, not a sentence.'},
                {'role': 'user', 'content': f'Text:\n{page[:4000]}\n\nQuestion: {q}'}]
        prompt = self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        enc = self.tok(prompt, return_tensors='pt').to(args.device)
        out = self.lm.generate(**enc, max_new_tokens=24, do_sample=False)
        return self.tok.decode(out[0, enc['input_ids'].shape[1]:], skip_special_tokens=True).strip().split('\n')[0]

    @torch.no_grad()
    def paraphrase(self, q):
        """q reworded, same meaning; None when the rewrite is empty or the same question."""
        msgs = [{'role': 'system', 'content': 'Rewrite the question with different words but the same meaning, '
                                              'so it has the same answer. Reply with only the new question.'},
                {'role': 'user', 'content': q}]
        prompt = self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        enc = self.tok(prompt, return_tensors='pt').to(args.device)
        out = self.lm.generate(**enc, max_new_tokens=48, do_sample=False)
        p = self.tok.decode(out[0, enc['input_ids'].shape[1]:], skip_special_tokens=True).strip().split('\n')[0]
        return p if p and _norm_answer(p) != _norm_answer(q) else None


def _norm_answer(s):
    """SQuAD answer normalization: lower case, no punctuation, no articles, single spaces."""
    s = re.sub(r'[^\w\s]', ' ', s.lower())
    return ' '.join(w for w in s.split() if w not in ('a', 'an', 'the'))


def _f1(pred, gold):
    p, g = _norm_answer(pred).split(), _norm_answer(gold).split()
    common = sum((collections.Counter(p) & collections.Counter(g)).values())
    if not p or not g or not common:
        return float(p == g)
    prec, rec = common / len(p), common / len(g)
    return 2 * prec * rec / (prec + rec)


def _quiz(qas):
    """Closed book, from a zero state, for each (q, a): ce, nats per answer token; acc, the share of
    answer tokens that are the top prediction (teacher-forced); em and f1 of the greedy answer (up to the
    first newline) against a, SQuAD-normalized."""
    dev = args.device
    rows = [_qa_tokens(None, [qa]) for qa in qas]
    out = []
    with _EvalState(), torch.no_grad():
        for (q, a), (xs, ys, m) in zip(qas, rows):
            dff = model.new_state(1, dev)
            lg = []
            for b in xs:
                dff, o = model.step(torch.tensor([b], device=dev), dff)
                lg.append(model.text_dec(o))
            lg = torch.cat(lg).float()
            y, mk = torch.tensor(ys, device=dev), torch.tensor(m, device=dev, dtype=torch.bool)
            ce = F.cross_entropy(lg, y, reduction='none')[mk]
            acc = (lg.argmax(-1) == y)[mk].float()
            n_q = len(xs) - int(mk.sum()) + 1            # inputs up to and including the "A:" head
            dff = model.new_state(1, dev)
            for b in xs[:n_q]:
                dff, o = model.step(torch.tensor([b], device=dev), dff)
            gen = []
            for _ in range(int(mk.sum()) + 8):
                t = int(model.text_dec(o)[0].argmax())
                if t == _NUL_ID or '\n' in _tokenizer.decode([t]):
                    break
                gen.append(t)
                dff, o = model.step(torch.tensor([t], device=dev), dff)
            g = _tokenizer.decode(gen).strip()
            out.append(dict(ce=float(ce.clamp(max=30).mean()), acc=float(acc.mean()), gen=g,
                            em=float(_norm_answer(g) == _norm_answer(a)), f1=_f1(g, a)))
    return out


def _teach():
    """--teach: see its help. Episodes run in order on one set of weights, so later quizzes of earlier
    answers measure forgetting."""
    dev = args.device
    model.eval()                                   # BatchNorm and the read scale: inference statistics
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=args.teach_lr)
    pages = _teach_pages(args.teach + args.teach_control)
    eps, ctrl = pages[:args.teach], [prs[0] for _, prs in pages[args.teach:]]
    teacher = _Teacher(args.teach_teacher) if args.teach_ask == 'model' or args.teach_para else None
    ctrl_before = _quiz(ctrl) if ctrl else []

    def feed(ids, dff, grad=False):
        """Step through ids from dff -> (list of logits, final dff)."""
        out = []
        with torch.set_grad_enabled(grad):
            for b in ids:
                dff, o = model.step(torch.tensor([b], device=dev), dff)
                out.append(model.text_dec(o))
                if not grad:
                    dff = dff.detach()
        return out, dff

    rec = []
    for k, (page, pairs) in enumerate(eps):
        t0 = time.time()
        _, page_dff = feed([_NULL] + _tokenizer.encode(page), model.new_state(1, dev))
        if args.teach_ask == 'data':
            q, a = pairs[0]
            q_ids = _tokenizer.encode('\n\nQ: ' + q)
        else:                                      # the model asks: sample after "Q:" until a newline
            q_ids = _tokenizer.encode('\n\nQ:')
            lg, dff = feed(q_ids, page_dff)
            for _ in range(40):
                b = torch.multinomial(_truncate(F.softmax(lg[-1][0].float(), dim=-1)), 1).item()
                if '\n' in _tokenizer.decode([b]):
                    break
                q_ids.append(b)
                lg, dff = feed([b], dff)
            q = _tokenizer.decode(q_ids).replace('Q:', '', 1).strip()
            if len(q) < 3:
                _emit(f'TEACH ep {k:4d} | (no question: {_printable(q)!r}) skipped')
                continue
            a = teacher.answer(page, q)
            if not a:
                _emit(f'TEACH ep {k:4d} | Q: {_printable(q)} | (no answer) skipped')
                continue
        _, dff = feed(q_ids[:-1], page_dff)        # the state before the question's last token
        head, ans = _tokenizer.encode('\nA:'), _tokenizer.encode(' ' + a)
        xs, ys = [q_ids[-1]] + head + ans[:-1], head + ans
        mask = torch.tensor([0.0] * len(head) + [1.0] * len(ans), device=dev)
        y = torch.tensor(ys, device=dev)
        para = teacher.paraphrase(q) if args.teach_para else None
        other = ctrl[k % len(ctrl)][0] if ctrl else None   # an unrelated question: is it the Q -> A link or
        quiz = [(q, a)] + ([(para, a)] if para else []) + ([(other, a)] if other else [])   # just the answer?
        before = _quiz(quiz)
        start = dff.detach()
        open_before = None
        for _ in range(args.teach_steps):
            lg, _ = feed(xs, start, grad=True)
            ce = F.cross_entropy(torch.cat(lg).float(), y, reduction='none')
            loss = (ce * mask).sum() / mask.sum()
            if open_before is None:
                open_before = float(loss)
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            lg, _ = feed(xs, start)
            open_after = float((F.cross_entropy(torch.cat(lg).float(), y, reduction='none') * mask).sum() / mask.sum())
        after = _quiz(quiz)
        rec.append(dict(ep=k, q=q, a=a, para=para, other=other, open_before=open_before, open_after=open_after,
                        orig=dict(before=before[0], after=after[0]),
                        para_quiz=dict(before=before[1], after=after[1]) if para else None,
                        other_quiz=dict(before=before[-1], after=after[-1]) if other else None))
        pq = f' | para {before[1]["ce"]:.2f} -> {after[1]["ce"]:.2f} em {after[1]["em"]:.0f}' if para else ''
        _emit(f'TEACH ep {k:4d} | Q: {_printable(q)[:70]} | A: {_printable(a)[:30]} | open {open_before:.2f} -> '
              f'{open_after:.2f} | closed {before[0]["ce"]:.2f} -> {after[0]["ce"]:.2f} em {after[0]["em"]:.0f} '
              f'({_printable(after[0]["gen"])[:30]}){pq} | {time.time() - t0:.1f}s')
    if not rec:
        raise SystemExit('--teach: no episode ran')
    end = _quiz([(r['q'], r['a']) for r in rec])
    for r, e in zip(rec, end):
        r['orig']['end'] = e
    pr = [r for r in rec if r['para_quiz']]
    for r, e in zip(pr, _quiz([(r['para'], r['a']) for r in pr])):
        r['para_quiz']['end'] = e
    orr = [r for r in rec if r['other_quiz']]
    for r, e in zip(orr, _quiz([(r['other'], r['a']) for r in orr])):
        r['other_quiz']['end'] = e
    ctrl_after = _quiz(ctrl) if ctrl else []

    def row(name, qs, keys=('before', 'after', 'end')):
        cols = []
        for metric, fmt in (('ce', '{:.3f}'), ('acc', '{:.3f}'), ('em', '{:.3f}'), ('f1', '{:.3f}')):
            cols.append(f'{metric} ' + ' / '.join(fmt.format(np.mean([x[k][metric] for x in qs])) for k in keys))
        return f'TEACHSUM {name:8} n {len(qs):4d} | ' + ' | '.join(cols)

    _emit(f'TEACHSUM episodes {len(rec)} ask {args.teach_ask} lr {args.teach_lr:g} steps {args.teach_steps} '
          f'(closed book from a zero state: before / right after its lesson / end of session)')
    _emit(row('original', [r['orig'] for r in rec]))
    if pr:
        _emit(row('paraphr', [r['para_quiz'] for r in pr]))
    if orr:
        _emit(row('unrelatd', [r['other_quiz'] for r in orr]))
    if ctrl:
        _emit(row('control', [dict(before=b, after=a2) for b, a2 in zip(ctrl_before, ctrl_after)], ('before', 'after')))
    if args.teach_json:
        with open(args.teach_json, 'w') as f:
            json.dump(dict(args={k: v for k, v in vars(args).items() if k.startswith('teach')}, episodes=rec,
                           control=[dict(qa=c, before=b, after=a2) for c, b, a2 in zip(ctrl, ctrl_before, ctrl_after)]),
                      f, indent=1)


if args.teach:
    _teach()
    raise SystemExit(0)

if args.eval:
    if args.load is None and args.pretrained is None:
        print('WARNING: --eval without --load/--pretrained is measuring an untrained model')
    _heldout_eval(_start_step)
    ck = args.load or args.pretrained or '(untrained)'
    print(f'\n{"=" * 93}\nPROTOCOL EVAL  {ck}  step {_start_step}\n{"=" * 93}')
    print(f'{"corpus":17} {"clean":>10} {"ppl":>11} {"median":>10} {"runaway%":>9} '
          f'{"nrun":>5} {"docs":>6} {"tokens":>9}')
    print('-' * 93)
    for c in [k for n in _eval_corpus_names()
              for k in ((n, f'{n}-blind') if n in _IMAGE_DATASETS else
                        tuple(n + sfx for see, hear, sfx in _VIDEO_VARIANTS
                              if see or not hear or model.streams != 3) if n in _VIDEO_DATASETS
                        else (n,))]:
        r = _eval_results.get(c)
        if r is None:
            print(f'{c:17} {"(failed or empty -- see WARNING above)":>50}')
        else:
            print(f'{c:17} {r["clean"]:10.4f} {r["ppl"]:11.2f} {r["median"]:10.4f} '
                  f'{r["runaway_pct"]:9.2f} {r["nrun"]:5d} {r["docs"]:6d} {r["tokens"]:9d}')
    print('-' * 93)
    print('note: compare a corpus across checkpoints, never across corpora')
    if args.eval_json:
        with open(args.eval_json, 'w') as f:
            json.dump({'checkpoint': ck, 'step': int(_start_step), 'eval_docs': args.eval_docs,
                       'minlen': _EVAL_MINLEN, 'maxlen': _EVAL_MAXLEN, 'thresh': _EVAL_THRESH,
                       'results': _eval_results}, f, indent=1)
        print(f'wrote {args.eval_json}')
    if args.eval_dump:
        with open(args.eval_dump, 'w') as f:
            json.dump({c: [_doc_tokens(d)[1:] for d in docs] for c, docs in _eval_docs_cache.items()
                       if c not in _MEDIA_DATASETS}, f)
        print(f'wrote {args.eval_dump}')
    raise SystemExit(0)

# ── optimizer / schedule ──────────────────────────────────────────────────────

_trainable = [p for n, p in model.named_parameters() if p.requires_grad and n != 'win_theta']
_win_opt = torch.optim.Adam([model.win_theta], lr=args.win_lr) if model.learn else None
if _win_opt is not None and _loaded_ckpt is not None and _loaded_ckpt.get('win_optimizer'):
    _win_opt.load_state_dict(_loaded_ckpt['win_optimizer'])
_bn_layers = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
_gate_ids = {id(p) for n, p in model.named_parameters() if n.startswith('wgate.')}
_gamma_ids = {id(p) for n, p in model.named_parameters() if re.match(r'cd\.\d+\.gz$', n)}
_mults = [(ids, m) for ids, m in ((_gate_ids, args.gate_lr_mult), (_gamma_ids, args.gamma_lr_mult))
          if ids and m != 1]         # --gate_lr_mult, --gamma_lr_mult: their own groups
# --no-wd_mem: the memory time constants (base windows, gate biases) in a group of their own, no decay
_nowd_re = '|'.join(([] if args.wd_mem else [r'lam', r'fw_lam', r'gates\.bias']) + ([] if args.wd_gates else [r'gates\.weight']))
_nowd_ids = (set() if not _nowd_re or model.cd is None or not args.weight_decay else
             {id(p) for n, p in model.named_parameters() if re.match(rf'cd\.\d+\.({_nowd_re})$', n)}
             - set().union(*[ids for ids, _ in _mults]))
_sep_ids = set().union(*[ids for ids, _ in _mults], _nowd_ids)
_groups = ([{'params': [p for p in _trainable if id(p) not in _sep_ids]}] +
           [{'params': [p for p in _trainable if id(p) in ids], 'lr': args.lr_max * m} for ids, m in _mults] +
           ([{'params': [p for p in _trainable if id(p) in _nowd_ids], 'weight_decay': 0.0}] if _nowd_ids else [])
           if _sep_ids else _trainable)
_MEM_RE = r'cd\.\d+\.(qkv|qc|gates|lam|out)(\.|$)'
if args.mem_momentum is not None and args.optimizer != 'sgd':
    print(f'--mem_momentum ignored: it is for sgd, not {args.optimizer}', flush=True)
    args.mem_momentum = None
if args.mem_momentum is not None:   # split every group into its memory and non-memory parameters
    _mem_ids = {id(p) for n, p in model.named_parameters() if re.match(_MEM_RE, n)}
    _g = _groups if _groups and isinstance(_groups[0], dict) else [{'params': list(_groups)}]
    _groups = ([dict(g, params=[p for p in g['params'] if id(p) not in _mem_ids]) for g in _g] +
               [dict(g, params=[p for p in g['params'] if id(p) in _mem_ids], mem=True) for g in _g])
    _groups = [g for g in _groups if g['params']]
    print(f'--mem_momentum {args.mem_momentum}: {sum(p.numel() for p in _trainable if id(p) in _mem_ids):,} '
          f'memory parameters (qkv, qc, gates, lam, out) in their own group', flush=True)
if _nowd_ids:
    print(f'{"--no-wd_mem " if not args.wd_mem else ""}{"--no-wd_gates " if not args.wd_gates else ""}'
          f'no weight decay on {sum(p.numel() for p in _trainable if id(p) in _nowd_ids):,} parameters ('
          + ', '.join((["the memories' base windows and gate biases"] if not args.wd_mem else []) +
                      (["the gate weights"] if not args.wd_gates else [])) + ')', flush=True)
for _ids, _m in _mults:
    print(f'lr x{_m:g} for {sum(p.numel() for p in _trainable if id(p) in _ids):,} parameters '
          f'({"ladder c" if _ids is _gamma_ids else "write gate"})', flush=True)
if args.optimizer == 'adamw':
    optimizer = torch.optim.AdamW(_groups, lr=args.lr_max, weight_decay=args.weight_decay,
                                  betas=tuple(float(b) for b in args.betas.split(',')))
    _opt_keys = {'step', 'exp_avg', 'exp_avg_sq'}
else:
    if args.mom_schedule in ('steps', 'linear'):   # set per step by _set_momentum; nonzero for --nesterov's check
        args.momentum = max(args.mom_from, args.mom_to)
    optimizer = torch.optim.SGD(_groups, lr=args.lr_max, momentum=args.momentum,
                                nesterov=args.nesterov, weight_decay=args.weight_decay)
    _opt_keys = {'momentum_buffer'}
    if args.mem_momentum is not None:
        for g in optimizer.param_groups:
            if g.get('mem'):
                g['momentum'] = args.mem_momentum
if args.mom_schedule != 'const':
    assert args.optimizer == 'sgd', '--mom_schedule needs sgd'
    assert args.mom_schedule in ('steps', 'linear') or not args.nesterov, '--mom_schedule cos and cycle need no --nesterov'
_pname = {id(p): n for n, p in model.named_parameters()}
_opt_names = lambda: [_pname[id(p)] for g in optimizer.param_groups for p in g['params']]


def _saved_opt_names(ck):
    """The checkpoint optimizer's parameter names in its order: saved since --wd_mem; before that,
    one group of the trainable parameters in model order, which is this model's without its new
    blocks (--convdelta growth), when the count fits."""
    if _loaded_ckpt.get('opt_names'):
        return list(_loaded_ckpt['opt_names'])
    if len(ck['param_groups']) != 1:
        return None
    nm = [n for n, p in model.named_parameters() if p.requires_grad and n != 'win_theta'
          and not any(n.startswith(f'cd.{i}.') for i in _cd_grown)]
    return nm if len(nm) == len(ck['param_groups'][0]['params']) else None


if _loaded_ckpt is not None and _loaded_ckpt.get('optimizer'):
    osd = optimizer.state_dict()
    ck = _loaded_ckpt['optimizer']
    _ck_names = _saved_opt_names(ck)
    if _lm_from is not None:     # --lm narrowed the model: the parameters are not the saved ones
        print('--lm: optimizer state NOT restored (the model was narrowed)', flush=True)
    elif any(set(v) != _opt_keys for v in ck['state'].values()):   # saved by the other optimizer
        print(f'WARNING: optimizer state NOT restored: it is not {args.optimizer} state', flush=True)
    elif _ck_names is not None:  # by parameter name: the groups may differ (--no-wd_mem, new blocks)
        _at = {n: j for j, n in enumerate(_ck_names)}
        _cur = [_pname[id(p)] for g in optimizer.param_groups for p in g['params']]
        _shape = {_pname[id(p)]: p.shape for g in optimizer.param_groups for p in g['params']}
        osd['state'] = {j: ck['state'][_at[n]] for j, n in enumerate(_cur)
                        if n in _at and _at[n] in ck['state'] and
                        all(not torch.is_tensor(v) or v.dim() == 0 or v.shape == _shape[n]
                            for v in ck['state'][_at[n]].values())}
        optimizer.load_state_dict(osd)
        _fresh = len(_cur) - len(osd['state'])
        print(f'optimizer state restored ({len(osd["state"])} tensors' +
              (f'; {_fresh} new, starting fresh)' if _fresh else ')'), flush=True)
    elif [len(g['params']) for g in ck['param_groups']] == [len(g['params']) for g in osd['param_groups']]:
        osd['state'] = ck['state']
        optimizer.load_state_dict(osd)
        print(f'optimizer state restored ({len(osd["state"])} tensors)', flush=True)
    else:
        print('WARNING: optimizer state NOT restored: parameter groups differ', flush=True)

# --weight_ema: slow copies of the trainable weights and the float buffers (BatchNorm stats)
_live = {n: p for n, p in model.named_parameters() if p.requires_grad}
_live.update({n: b for n, b in model.named_buffers() if b.is_floating_point()})
_wema = {}
for _T in [int(float(t)) for t in args.weight_ema.split(',') if t]:
    _c = ((_loaded_ckpt or {}).get('weight_ema') or {}).get(_T)
    _c = _upgrade_state_dict(_c) if _c is not None else None     # (renamed parameters, as the weights)
    if _c is not None:               # (parameters frozen since, e.g. lam under --cd_band, leave the average)
        _c = {n: v for n, v in _c.items() if n in _live}
    # a weight saved in the checkpoint but frozen there (e.g. lam under --cd_fixed_windows, now trainable) is not
    # in its average; frozen, its average is its value, so it starts from the loaded weight like a new one
    _was_frozen = set(_upgrade_state_dict((_loaded_ckpt or {}).get('state_dict') or {}).keys())
    if _c is not None and set(_c) <= set(_live) and \
            all(any(n.startswith(f'cd.{i}.') for i in _cd_grown) or any(re.match(r_, n) for r_ in _new_names)
                or n in _was_frozen for n in set(_live) - set(_c)):
        _wema[_T] = {n: _grow_rows(_c[n] if n in _c else _live[n].detach(), _live[n]).to(_live[n].device).clone()
                     for n in _live}
        print(f'--weight_ema: T={_T} average restored from the checkpoint' +
              (' (the new parameters from their start)' if set(_live) - set(_c) else ''), flush=True)
    else:
        _wema[_T] = {n: t.detach().clone() for n, t in _live.items()}
        print(f'--weight_ema: T={_T} average starts from the loaded weights', flush=True)
_wema_lists = {T: ([e[n] for n in _live], [_live[n] for n in _live]) for T, e in _wema.items()}
if _wema:
    print(f'--weight_ema: {sum(t.numel() for t in _live.values()) / 1e6:.1f}M values per average',
          flush=True)
_loaded_ckpt = None


_DW_GROUPS = (('conv', r'cd\.\d+\.mix\.'), ('qkv', r'cd\.\d+\.(qkv|qc)\.'), ('mout', r'cd\.\d+\.out\.'),
              ('gate', r'cd\.\d+\.(gates|lam)'), ('dec', r''))     # dec: everything else
_dw = None


_dead_fired, _dead_since, _dead_mute = {}, None, False


def _dead_hook(key):
    def hook(mod, inp, out):
        if mod.training and args.dead and not _dead_mute:   # (not the --sharp probe's perturbed forwards)
            f = (out.detach() > 0).flatten(2).any(2).any(0)       # [C]: fired anywhere this call
            _dead_fired[key] = f if key not in _dead_fired else _dead_fired[key] | f
    return hook


if args.dead and model.cd is not None:
    for _bi, _b in enumerate(model.cd):
        for _li, _m in enumerate([m for m in _b.mix if isinstance(m, (nn.ReLU, nn.SiLU, _DWGate))]):
            _m.register_forward_hook(_dead_hook((_bi, _li)))


def _dead_tick(step):
    """--dead: every N steps a DEAD line, the channels of each block's conv ReLUs that never fired."""
    global _dead_since
    if not args.dead:
        return
    if _dead_since is None:
        _dead_since = step
    if step // args.dead == _dead_since // args.dead or not _dead_fired:
        return
    nb = 1 + max(b for b, _ in _dead_fired)
    dead = {k: int(v.numel() - v.sum()) for k, v in _dead_fired.items()}
    tot = sum(v.numel() for v in _dead_fired.values())
    blocks = ' | '.join(f'b{b} ' + ' '.join(str(dead[k]) for k in sorted(dead) if k[0] == b) for b in range(nb))
    C = next(iter(_dead_fired.values())).numel()
    _emit(f'DEAD step {step:10} K {step - _dead_since} | {blocks} | of {C} | all {sum(dead.values()) / tot:.1%}')
    _dead_fired.clear()
    _dead_since = step


def _dw_tick(step):
    """--dw: after each optimizer step, the step's update per group; every N steps a DW line.
    The copies of the weights live in host memory (the GPU has no room to spare): each update
    copies the weights to a host buffer once (one sync per optimizer step, every --bptt steps),
    and the differences are taken there."""
    global _dw
    if not args.dw:
        return
    with torch.no_grad():
        ps = [p for p in _trainable if p.is_floating_point()]
        G = len(_DW_GROUPS)
        if _dw is None:
            names = [_pname[id(p)] for p in ps]
            gi = [next(k for k, (_, r_) in enumerate(_DW_GROUPS) if re.match(r_, n)) for n in names]
            host = lambda: [torch.empty(p.shape, dtype=torch.float32, pin_memory=torch.cuda.is_available()) for p in ps]
            _dw = dict(cur=host(), prev=host(), anchor=host(), names=names, gi=torch.tensor(gi),
                       path=torch.zeros(G + 1, dtype=torch.float64), rel=torch.zeros(G + 1, dtype=torch.float64), n=0)
            for buf in (_dw['prev'], _dw['anchor']):
                for b, p in zip(buf, ps):
                    b.copy_(p.detach())
            return
        D = _dw

        def gnorm(sq):                                  # per-tensor squared norms -> per group, and all
            sq = sq.double()
            g = torch.zeros(G, dtype=torch.float64).index_add_(0, D['gi'], sq)
            return torch.cat([g, sq.sum()[None]]).sqrt()
        sqn = lambda ts: torch.stack(torch._foreach_norm(ts)).double() ** 2
        for b, p in zip(D['cur'], ps):
            b.copy_(p.detach(), non_blocking=True)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        cur = D['cur']
        torch._foreach_sub_(D['prev'], cur)
        d = gnorm(sqn(D['prev']))
        torch._foreach_copy_(D['prev'], cur)
        w = gnorm(sqn(cur))
        D['path'] += d
        D['rel'] += d / w.clamp_min(1e-30)
        D['n'] += 1
        if step - D.setdefault('last', step - D['n'] * max(1, args.bptt)) < args.dw:
            return
        D['last'] = step
        torch._foreach_sub_(D['anchor'], cur)
        net = gnorm(sqn(D['anchor']))
        torch._foreach_copy_(D['anchor'], cur)
        e = None
        if _wema:
            ema = _wema[next(iter(_wema))]                  # the first --weight_ema average (on the GPU)
            sq = torch.tensor([float((ema[n].float() - p.detach().float()).pow(2).sum()) for n, p in zip(D['names'], ps)])
            e = gnorm(sq) / w.clamp_min(1e-30)
        u, r = (D['rel'] / D['n']).tolist(), (net / D['path'].clamp_min(1e-30)).tolist()
        e = e.tolist() if e is not None else None
        labels = [g for g, _ in _DW_GROUPS] + ['all']
        order = [len(labels) - 1] + list(range(len(labels) - 1))      # all first
        _emit(f'DW step {step:10} K {D["n"]}' + ''.join(
            f' | {labels[k]} u {u[k]:.2e} r {r[k]:.3f}' + (f' e {e[k]:.1e}' if e is not None else '') for k in order))
        D['path'].zero_(); D['rel'].zero_(); D['n'] = 0


_sharp_last = None
_sharp_wins = collections.deque()       # --sharp_windows: the last K windows (X, Y, R on the device, start on the CPU)
_sharp_vec = None                       # --sharp_warm: the last probe's top Ritz vector (CPU)


def _sgd_limit():
    """The eta x lam above which SGD diverges on a quadratic: 2 (1 + m) for heavy ball, 2 (1 + m) / (1 + 2m)
    with --nesterov, 2 (1 + m) / (1 - m) with dampening m (--mom_schedule other than const); 2 for AdamW
    (not meaningful there)."""
    if args.optimizer == 'adamw':      # Cohen et al. 2022: Adam's preconditioned sharpness settles at this / lr
        b1 = optimizer.param_groups[0]['betas'][0]
        return 2 * (1 + b1) / (1 - b1)
    if args.optimizer != 'sgd':
        return 2.0
    def lim(g):
        m, d = g.get('momentum', 0.0), g.get('dampening', 0.0)
        if g.get('nesterov'):
            return 2 * (1 + m) / (1 + 2 * m)
        return 2 * (1 + m) / max(1 - m, 1e-12) if d else 2 * (1 + m)
    return min(lim(g) for g in optimizer.param_groups)    # --mem_momentum: the binding (most momentum) group


def _sharp_probe(step, Xb, Yb, Rb, start):
    """--sharp: the top Hessian eigenvalue of this window's training loss (see --sharp), a SHARP line."""
    global _sharp_last, _sharp_vec
    if args.sharp and args.sharp_windows > 1:   # --sharp_windows: keep the last K windows
        _sharp_wins.append((Xb, Yb, Rb, start.detach().to('cpu', copy=True)))
        while len(_sharp_wins) > args.sharp_windows:
            _sharp_wins.popleft()
        if len(_sharp_wins) < args.sharp_windows:
            return                      # (no probe until K windows have run)
    if not args.sharp or (_sharp_last is not None and step // args.sharp == _sharp_last // args.sharp):
        return                          # the first window, then the first after each multiple of N
    _sharp_last = step
    t0 = time.time()
    ps = [p for p in _trainable if p.is_floating_point()]
    grp = {id(p): g for g in optimizer.param_groups for p in g['params']}
    lr0 = optimizer.param_groups[0]['lr']
    b0 = optimizer.param_groups[0].get('initial_lr', lr0)
    pre, dead = False, [0, 0]

    def scale(p):                       # the optimizer's coordinates: x = S^-1 w, so the Hessian there is S H S
        g = grp[id(p)]
        k = math.sqrt(g.get('initial_lr', g['lr']) / b0)   # one schedule factor for all groups (lr may be 0)
        st = optimizer.state.get(p, {})
        if args.optimizer == 'sgd' or 'exp_avg_sq' not in st:
            return torch.full((), k, device=p.device)
        nonlocal pre                    # adamw: S = (sqrt(v_hat) + eps)^-1/2, Adam's own preconditioner
        pre = True
        t = float(st['step'])
        vh = st['exp_avg_sq'].float() / (1 - g['betas'][1] ** t)
        live = vh > g['eps'] ** 2       # no gradient for a long while (dead ReLU units): S would reach ~1e11 and the
        dead[0] += int((~live).sum())   # finite difference would kick them back to life; left out (a measurement)
        dead[1] += vh.numel()
        return vh.sqrt_().add_(g['eps']).rsqrt_().mul_(k).mul_(live)
    with torch.no_grad():
        sc = [scale(p) for p in ps]
        w0 = [p.detach().float().clone() for p in ps]
    wd = [grp[id(p)].get('weight_decay', 0.0) if args.optimizer == 'sgd' else 0.0 for p in ps]
    bufs = {n: b.detach().clone() for n, b in model.named_buffers()}
    keep = [(b, k, getattr(b, k)) for b in model.cd for k in ('stats', 'tau_pl_kl') if hasattr(b, k)]
    was = model.training
    dot = lambda a, b: sum(float(torch.vdot(x.flatten(), y.flatten())) for x, y in zip(a, b))
    eps = args.sharp_eps * math.sqrt(dot(w0, w0))

    def grad_at(v, c):                  # gradient of the window's loss at w0 + c * S v
        with torch.no_grad():
            for p, w, x, k in zip(ps, w0, v, sc):
                p.copy_(w + c * k * x)
        model.train()
        if args.bn_frozen:
            for m in _bn_layers:
                m.eval()
        wins = list(_sharp_wins) if args.sharp_windows > 1 else [(Xb, Yb, Rb, start)]
        acc = None
        for X_, Y_, R_, s_ in wins:     # --sharp_windows: the mean gradient over the windows
            o = model.seq_forward(X_, R_, s_.to(X_.device))[0]
            o = o.view(X_.shape[0], args.bptt, *o.shape[1:])
            tl = [torch.utils.checkpoint.checkpoint(_cd_losses, o[:, a:a + _CD_SLICE], Y_[:, a:a + _CD_SLICE],
                                                    use_reentrant=False)[0] for a in range(0, args.bptt, _CD_SLICE)]
            g = torch.autograd.grad(torch.cat(tl).mean(), ps, allow_unused=True)
            del o, tl
            g = [torch.zeros_like(w) if x is None else x.detach().float() / len(wins) for w, x in zip(w0, g)]
            acc = g if acc is None else [a_ + b_ for a_, b_ in zip(acc, g)]
        return acc

    lam, hist, nfb, warm, top = float('nan'), [], 0, False, ''
    global _dead_mute
    _dead_mute = True
    try:
        with torch.random.fork_rng(devices=[Xb.device] if Xb.device.type == 'cuda' else []):
            torch.manual_seed(step)
            gen = torch.Generator().manual_seed(step)
            v = [torch.randn(w.shape, generator=gen).to(w.device) for w in w0]
            n = math.sqrt(dot(v, v))
            v = [x / n for x in v]
            warm = (args.sharp_warm and _sharp_vec is not None and
                    [x.shape for x in _sharp_vec] == [x.shape for x in v])
            if warm:                    # the last top eigenvector, a quarter of the random one mixed in
                v = [x.to(y.device) + 0.25 * y for x, y in zip(_sharp_vec, v)]
                n = math.sqrt(dot(v, v))
                v = [x / n for x in v]
            vp, al, be, Q = None, [], [], []
            g0 = grad_at(v, 0.0) if args.sharp_fd == 'forward' else None
            nfb += g0 is not None
            iters = args.sharp_iters if warm or not args.sharp_iters0 else args.sharp_iters0   # a cold start converges slower
            for it in range(iters):    # Lanczos (no reorthogonalization: the top Ritz value is sound)
                with torch.no_grad():
                    c = eps / max(math.sqrt(dot([k * x for k, x in zip(sc, v)], [k * x for k, x in zip(sc, v)])), 1e-30)
                gp = grad_at(v, c)
                gm = g0 if g0 is not None else grad_at(v, -c)
                nfb += 1 + (g0 is None)
                d = c if g0 is not None else 2 * c
                with torch.no_grad():
                    w = [k * (a - b) / d + (k * k * dd) * x for a, b, x, k, dd in zip(gp, gm, v, sc, wd)]
                del gp, gm
                if vp is not None:
                    torch._foreach_add_(w, vp, alpha=-be[-1])
                al.append(dot(w, v))
                if args.sharp_warm:
                    Q.append([x.to('cpu', torch.bfloat16) for x in v])   # for the Ritz vector
                torch._foreach_add_(w, v, alpha=-al[-1])
                T = torch.diag(torch.tensor(al, dtype=torch.float64))
                if be:
                    T += torch.diag(torch.tensor(be, dtype=torch.float64), 1) + torch.diag(torch.tensor(be, dtype=torch.float64), -1)
                lam = float(torch.linalg.eigvalsh(T)[-1]) if all(map(math.isfinite, al)) else float('nan')
                hist.append(lam)
                b_ = math.sqrt(dot(w, w))
                if not math.isfinite(lam) or b_ < 1e-12:
                    break
                if (len(hist) >= args.sharp_min_iters and
                        abs(hist[-1] - hist[-2]) <= args.sharp_tol * abs(hist[-1])):
                    break                       # converged: the top Ritz value moved less than --sharp_tol
                be.append(b_)
                vp, v = v, [x / b_ for x in w]
                del w
            if args.sharp_warm and Q and math.isfinite(lam):
                T = torch.diag(torch.tensor(al, dtype=torch.float64))
                if len(al) > 1:
                    bb = torch.tensor(be[:len(al) - 1], dtype=torch.float64)
                    T += torch.diag(bb, 1) + torch.diag(bb, -1)
                y = torch.linalg.eigh(T)[1][:, -1]
                _sharp_vec = [sum(float(y[i]) * Q[i][j].float() for i in range(len(Q))) for j in range(len(w0))]
                del Q
                e = [float(x.pow(2).sum()) for x in _sharp_vec]
                j = max(range(len(e)), key=e.__getitem__)
                top = f' | top {_pname[id(ps[j])]} {e[j] / max(sum(e), 1e-30):.2f}'
    finally:
        with torch.no_grad():
            for p, w in zip(ps, w0):
                p.copy_(w)
            for n, b in model.named_buffers():
                b.copy_(bufs[n])
        for b, k, x in keep:             # the STEP / MEM line statistics of the training forward
            setattr(b, k, x)
        model.train(was)
        _dead_mute = False
        del w0, sc
    conv = abs(hist[-1] - hist[-2]) / max(abs(hist[-1]), 1e-30) if len(hist) > 1 else float('nan')
    lim = _sgd_limit()
    if not warm:                     # a cold probe (the one --sharp_auto sets the lr from): the whole Ritz path
        _emit(f'SHARPPATH step {step:10} iters {len(hist)} | ' + ' '.join(f'{x:.5g}' for x in hist))
    _emit(f'SHARP step {step:10} iters {len(hist)} fb {nfb}{f" win {args.sharp_windows}" if args.sharp_windows > 1 else ""}{" pre" if pre else ""}{f" dead {dead[0] / dead[1]:.0%}" if dead[1] else ""}{" warm" if warm else ""} | lam {lam:9.4f} | 2/lr {lim / lr0 if lr0 else float('inf'):9.4f} | eta*lam '
          f'{lr0 * lam:7.4f} limit {lim:.2f} | conv {conv:.1e} | path ' +
          ' '.join(f'{x:.3g}' for x in hist[::max(1, len(hist) // 5)]) + f' | wall {time.time() - t0:.0f}s'
          + top + _sharp_steer(step, lr0, lam))


_act_last = None
_act_phase = None                       # --actstat: 'fwd' while the probe's own forward runs (hooks record)


def _actstat_probe(step, Xb, Yb, Rb, start):
    """--actstat: an ACTSTAT line, activation-entropy proxies for the SHARP sharpness (see --actstat)."""
    global _act_last, _act_phase, _dead_mute
    if not args.actstat or (_act_last is not None and step // args.actstat == _act_last // args.actstat):
        return                          # the first window, then the first after each multiple of N
    _act_last = step
    t0 = time.time()
    grp = {id(p): g for g in optimizer.param_groups for p in g['params']}
    b0 = optimizer.param_groups[0].get('initial_lr', optimizer.param_groups[0]['lr'])
    ps = [p for p in _trainable if p.is_floating_point()]
    live = {id(p) for p in ps}
    kinds = (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d)
    mods = [(n, m) for n, m in model.named_modules() if isinstance(m, kinds) and id(m.weight) in live and
            (m.in_features if isinstance(m, nn.Linear) else m.in_channels) <= 4096 and
            (m.out_features if isinstance(m, nn.Linear) else m.out_channels) <= 4096]
    st = {n: dict(A=0, a=0, M=0, G=0, MG=0, k=0, kg=0) for n, _ in mods}
    out_st = dict(H=0.0, gini=0.0, N=0)

    def chan(x, lin):                   # [n, C]: every row x position x tick a sample of the channel vector
        return x.reshape(-1, x.shape[-1]) if lin else x.movedim(1, -1).reshape(-1, x.shape[1])

    def fwd_hook(name, lin):
        def hook(mod, inp, out):        # only the probe's forward: a checkpoint's recompute (in the backward) skipped
            if _act_phase != 'fwd' or not out.requires_grad:
                return
            s = st[name]
            with torch.no_grad():
                a = chan(inp[0].detach().float(), lin)
                s['A'] = s['A'] + a.T @ a
                s['a'] = s['a'] + a.sum(0)
                s['M'] += a.shape[0]
                s['k'] += 1

            def ghook(g):
                with torch.no_grad():
                    gg = chan(g.detach().float(), lin)
                    s['G'] = s['G'] + gg.T @ gg
                    s['MG'] += gg.shape[0]
                    s['kg'] += 1
            out.register_hook(ghook)
        return hook

    def losses(o):                      # sampled-target cross-entropy (the Fisher = the Gauss-Newton of CE)
        tot = 0.0
        for j in range(o.shape[1]):
            lg = model.heads(o[:, j]).float()
            lg = lg.reshape(-1, lg.shape[-1])
            with torch.no_grad():
                p = lg.softmax(-1)
                if _act_phase == 'fwd':
                    out_st['H'] += float(-(p * p.clamp_min(1e-30).log()).sum())
                    out_st['gini'] += float((1 - p.pow(2).sum(-1)).sum())
                    out_st['N'] += p.shape[0]
                ys = torch.multinomial(p, 1)[:, 0]
            tot = tot + F.cross_entropy(lg, ys, reduction='sum')
        return tot

    bufs = {n: b.detach().clone() for n, b in model.named_buffers()}
    keep = [(b, k, getattr(b, k)) for b in model.cd for k in ('stats', 'tau_pl_kl') if hasattr(b, k)]
    was = model.training
    hs = [m.register_forward_hook(fwd_hook(n, isinstance(m, nn.Linear))) for n, m in mods]
    _dead_mute = True
    try:
        with torch.random.fork_rng(devices=[Xb.device] if Xb.device.type == 'cuda' else []):
            torch.manual_seed(step)
            model.train()
            if args.bn_frozen:
                for m in _bn_layers:
                    m.eval()
            _act_phase = 'fwd'
            o = model.seq_forward(Xb, Rb, start)[0]
            o = o.view(Xb.shape[0], args.bptt, *o.shape[1:])
            tl = [torch.utils.checkpoint.checkpoint(losses, o[:, a:a + _CD_SLICE], use_reentrant=False)
                  for a in range(0, args.bptt, _CD_SLICE)]
            _act_phase = 'bwd'
            torch.autograd.grad(sum(tl), ps, allow_unused=True)
            del o, tl
    finally:
        _act_phase = None
        for h in hs:
            h.remove()
        with torch.no_grad():
            for n, b in model.named_buffers():
                b.copy_(bufs[n])
        for b, k, x in keep:
            setattr(b, k, x)
        model.train(was)
        _dead_mute = False
    N = max(out_st['N'], 1)
    rows = []
    for name, m in mods:                # K-FAC: the block's Fisher ~ (M / N) E[a a'] (x) E[g g'], top eig = product
                                        # (M: the output samples, the weight's applications; an unpadded conv's input has more)
        s = st[name]
        if not s['M'] or not s['MG']:
            continue
        A, G = s['A'].double() / s['M'], s['G'].double() / s['MG']
        ea = torch.linalg.eigvalsh(A).clamp_min(0)
        lg_ = float(torch.linalg.eigvalsh(G)[-1])
        tr = float(ea.sum())
        q = ea / max(tr, 1e-30)
        erank = math.exp(float(-(q * q.clamp_min(1e-30).log()).sum()))
        mu = s['a'].double() / s['M']
        g_ = grp[id(m.weight)]
        k2 = g_.get('initial_lr', g_['lr']) / b0
        wd = g_.get('weight_decay', 0.0) if args.optimizer == 'sgd' else 0.0
        kf = k2 * (s['MG'] / N) * float(ea[-1]) * lg_ + k2 * wd
        rows.append((kf, name, float(ea[-1]), erank, A.shape[0], float(mu @ mu) / max(tr, 1e-30)))
    rows.sort(reverse=True)
    tot = sum(r[0] for r in rows)
    bad = sum(st[n]['k'] != st[n]['kg'] for n, _ in mods)   # a gradient hook fired twice or never: the stats are off
    lay = ' | '.join(f'{n} {kf:.4g} lamA {la:.3g} erank {er:.1f}/{c} mu {mu:.2f}' for kf, n, la, er, c, mu in rows[:4])
    _emit(f'ACTSTAT step {step:10} | ent {out_st["H"] / N:.4f} gini {out_st["gini"] / N:.4f} | kfac max '
          f'{rows[0][0] if rows else float("nan"):.4f} sum {tot:.4f} of {len(rows)} | {lay} | wall {time.time() - t0:.0f}s' + (f' | MISMATCH {bad}' if bad else ''))


def _wema_step():
    with torch.no_grad():
        for T, (e, live) in _wema_lists.items():
            torch._foreach_lerp_(e, [t.detach() for t in live], 1.0 / T)


def _wema_swap(T):
    """Exchange the live weights with the T average (twice restores them)."""
    with torch.no_grad():
        for e, live in zip(*_wema_lists[T]):
            tmp = live.detach().clone()
            live.copy_(e)
            e.copy_(tmp)


def _wema_eval(step):
    """EVAL (held-out loss) for each --weight_ema average, as corpus <name>~emaTK."""
    for T in _wema:
        _wema_swap(T)
        try:
            for corpus in [c for c in _eval_corpus_names() if c not in _MEDIA_DATASETS][:1]:
                _score(step, corpus, _eval_docs(corpus), tag=f'{corpus}~ema{T // 1000}K' if T % 1000 == 0 else f'{corpus}~ema{T}',
                       bands=False)
        except Exception as e:
            print(f'WARNING: --weight_ema eval failed at step {step}: {e!r}', flush=True)
        finally:
            _wema_swap(T)


# --schedule plateau: the cut so far (scale), the best held-out loss and the evals since it
# (bad), and the step the schedule began (the --plateau_end fall starts there); in the checkpoint
_plateau = dict(scale=1.0, best=float('inf'), best_step=-1, bad=0, begin=None, cuts=0)


def _plateau_tag():
    """The EVAL tag the plateau schedule watches: the first --weight_ema average, else live."""
    c = ([c for c in _eval_corpus_names() if c not in _MEDIA_DATASETS] or [''])[0]
    if not _wema:
        return c
    T = next(iter(_wema))
    return f'{c}~ema{T // 1000}K' if T % 1000 == 0 else f'{c}~ema{T}'


def _plateau_ceiling(step):
    """--plateau_end: the log-linear fall's lr / lr_max at a global step (1 without it)."""
    if not args.plateau_end or _plateau['begin'] is None:
        return 1.0
    b = _plateau['begin']
    u = min(1.0, max(0.0, (step - b) / max(1, args.plateau_end - b)))
    return (args.lr_final / args.lr_max) ** u


def _plateau_lr(step):
    return args.lr_max * max(args.lr_final / args.lr_max, min(_plateau['scale'], _plateau_ceiling(step)))


def _plateau_cut(step):
    """Cut the lr if the evals since the best have reached --plateau_patience (and it is above
    --lr_final); the PLATEAU line's note, or ''."""
    P = _plateau
    if P['bad'] < args.plateau_patience or _plateau_lr(step) <= args.lr_final * (1 + 1e-9):
        return ''
    P['scale'] = min(P['scale'], _plateau_ceiling(step)) * args.plateau_factor
    P['bad'], P['cuts'] = 0, P['cuts'] + 1
    return f' -> cut {P["cuts"]}: x{args.plateau_factor:g}'


def _plateau_see(step, v, emit=True):
    """One held-out loss into the plateau schedule; cut the lr after --plateau_patience evals
    without a new best."""
    P = _plateau
    if v is None or not math.isfinite(v):
        return
    if v < P['best'] - args.plateau_delta:
        P['best'], P['best_step'], P['bad'] = float(v), int(step), 0
    else:
        P['bad'] += 1
    cut = _plateau_cut(step)
    if emit:
        _emit(f'PLATEAU step {step:10} {_plateau_tag()} {v:.6f} best {P["best"]:.6f}@{P["best_step"]} '
              f'bad {P["bad"]}/{args.plateau_patience}{cut} lr {_plateau_lr(step):.3e}')


def _plateau_init():
    """The schedule's state: the checkpoint's, or, the first time (a run switching to plateau),
    seeded from the loaded log's EVAL history of the watched tag, so a plateau already under way
    counts (and may cut at once)."""
    if args.schedule != 'plateau':
        return
    if _ckpt_plateau:
        _plateau.update(_ckpt_plateau)
        print(f'--schedule plateau: resumed {_plateau}', flush=True)
        return
    _plateau['begin'] = int(_start_step)
    hist = []
    if _ckpt_log:
        tag = _plateau_tag()
        for m in re.finditer(r'^EVAL step +(\d+) corpus (\S+) +clean +(\S+)', _ckpt_log, re.M):
            if m.group(2) == tag and int(m.group(1)) <= _start_step:
                hist.append((int(m.group(1)), float(m.group(3))))
    for st, v in hist:                   # the same rule as at each eval, without cuts
        if v < _plateau['best'] - args.plateau_delta:
            _plateau['best'], _plateau['best_step'], _plateau['bad'] = v, st, 0
        else:
            _plateau['bad'] += 1
    print(f'--schedule plateau: from step {_start_step}, {len(hist)} past {_plateau_tag()} evals: best '
          f'{_plateau["best"]:.6f}@{_plateau["best_step"]}, {_plateau["bad"]} evals since'
          + (f'; reaching {args.lr_final:g} by step {args.plateau_end}' if args.plateau_end else ''), flush=True)
    cut = _plateau_cut(_start_step)      # a plateau already under way: cut now
    if cut:
        _emit(f'PLATEAU step {_start_step:10} {_plateau_tag()} (past evals) best {_plateau["best"]:.6f}'
              f'@{_plateau["best_step"]}{cut} lr {_plateau_lr(_start_step):.3e}')


_sharpctl = dict(_ckpt_sharpctl) if args.schedule == 'sharp' and _ckpt_sharpctl else \
    dict(lr_a=args.lr_max, lr_b=args.lr_max, t0=0)
if args.schedule == 'sharp' and args.sharp_median > 1 and 'el' not in _sharpctl and _ckpt_log:
    _sharpctl["el"] = [float(m.group(2)) for m in re.finditer(r'^SHARP step +(\d+) .*?eta\*lam +(\S+)(.*)$', _ckpt_log, re.M)
                       if int(m.group(1)) <= _start_step and 'not steering' not in m.group(3)][-args.sharp_median:]
if args.schedule == 'sharp':
    assert args.sharp and args.optimizer in ('sgd', 'adamw'), '--schedule sharp needs --sharp N and sgd or adamw'
    assert not args.sharp_auto or args.sharp_warmup > 0, '--sharp_auto needs --sharp_warmup N'
    print(f'--schedule sharp: {"resumed " if _ckpt_sharpctl else ""}{_sharpctl}', flush=True)


def _sharp_lr(step):
    """--schedule sharp: the controller's lr at a step (geometric from lr_a to lr_b over --sharp_ramp)."""
    C = _sharpctl
    x = min(max(0, step - C['t0']) / max(1, args.sharp_ramp), 1.0)
    return C['lr_a'] * (C['lr_b'] / C['lr_a']) ** x


def _sharp_steer(step, lr, lam):
    """--schedule sharp: after a probe at lr, the lr to move to; the SHARP line's note."""
    if args.schedule != 'sharp' or not (math.isfinite(lam) and lam > 0):
        return ''
    tgt = args.sharp_target * _sgd_limit() / 2          # --sharp_target is given for plain SGD (limit 2)
    if args.sharp_auto and args.sharp_hold and 'auto' not in _sharpctl and step >= args.sharp_warmup:
        new = tgt / lam                                 # the first probe after the held warmup: the lr from here
        _sharpctl.update(lr_a=new, lr_b=new, t0=int(step), auto=float(lam))
        return f' | --sharp_auto: lr {lr:.4g} -> {tgt:.4g} / lam = {new:.4g} from here'
    if args.sharp_auto and not args.sharp_hold and 'auto' not in _sharpctl:   # on the initial weights: the ramp peak
        peak = tgt / lam
        _sharpctl.update(lr_a=peak, lr_b=peak, t0=0, auto=float(lam))
        return (f' | --sharp_auto: ramp peak {tgt:.4g} / lam = {peak:.4g}, reached at {args.sharp_warmup}, '
                'not steering')
    if step < args.sharp_warmup:
        return (f' | {"held at" if args.sharp_hold else "warmup to"} {_sharpctl["lr_b"]:.4g} to {args.sharp_warmup}, '
                'not steering')
    cur = _sharp_lr(step)
    el = _sharpctl.setdefault('el', [])
    el.append(lr * lam)
    del el[:-max(1, args.sharp_median)]
    m = float(np.median(el))
    r = args.sharp_gain * math.log(tgt / m)             # the move in log lr
    if args.sharp_max_move > 1:                         # smooth bound: at most F x either way
        F = math.log(args.sharp_max_move)
        r = F * math.tanh(r / F)
    new = cur * math.exp(r)
    _sharpctl.update(lr_a=cur, lr_b=new, t0=int(step))
    sc = '' if abs(tgt - args.sharp_target) < 1e-9 else f' = {args.sharp_target:g} x lim/2'
    md = f', median of {len(el)} {m:.4g}' if args.sharp_median > 1 else ''
    return f' | lr {cur:.4g} -> {new:.4g} over {args.sharp_ramp} (target {tgt:.4g}{sc}{md})'


def _lr_factor(step):
    """lr / lr_max at a global step."""
    if args.schedule == 'const':
        return 1.0
    if args.schedule == 'sharp':
        if args.sharp_auto and not args.sharp_hold and 'auto' not in _sharpctl:
            return 0.0                  # --sharp_auto: no step until the first probe has set the ramp peak
        w = 1.0 if args.sharp_warmup <= 0 or args.sharp_hold else min(1.0, max(0, step) / args.sharp_warmup)
        return w * _sharp_lr(step) / args.lr_max
    if args.schedule == 'plateau' and step >= args.lr_period:
        return _plateau_lr(step) / args.lr_max
    if args.schedule == 'decay':
        d0 = _start_step if args.decay_start is None else args.decay_start
        if step >= d0:
            x = min((step - d0) / max(1, args.decay_steps), 1.0)
            f = 1.0 - x if args.lr_shape == 'linear' else (1.0 + math.cos(math.pi * x)) / 2.0
            return (args.lr_final + (args.lr_max - args.lr_final) * f) / args.lr_max
    if args.lr_restart:          # warm up again from this run's first step
        step -= _start_step
    if args.schedule == 'cyclic':
        x = max(0, step) / max(1, args.lr_period)                 # half-cycles: min -> max at x = 1, 3, 5, ...
        f = 1.0 - abs(x % 2.0 - 1.0) if args.lr_shape == 'linear' else (1.0 - math.cos(math.pi * x)) / 2.0
        return (args.lr_min + (args.lr_max - args.lr_min) * f) / args.lr_max
    x = min(max(0, step) / max(1, args.lr_period), 1.0)
    f = x if args.lr_shape == 'linear' else (1.0 - math.cos(math.pi * x)) / 2.0
    return (args.lr_min + (args.lr_max - args.lr_min) * f) / args.lr_max


_plateau_init()
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_factor)
if _start_step:              # resume: fast-forward the schedule to the checkpoint's step
    scheduler.last_epoch = _start_step
    lrs = [base * _lr_factor(_start_step) for base in scheduler.base_lrs]
    for g, lr in zip(optimizer.param_groups, lrs):
        g['lr'] = lr
    scheduler._last_lr = lrs


def _set_momentum(step):
    """--mom_schedule: set the momentum (and for cos and cycle the dampening, the same) for a global step."""
    if args.mom_schedule == 'const':
        return
    s = max(0, step - (_start_step if args.mom_start is None else args.mom_start))
    if args.mom_schedule in ('steps', 'linear'):
        if args.mom_schedule == 'steps':
            n = max(2, args.mom_steps)
            f = min(s // max(1, args.mom_period), n - 1) / (n - 1)
        else:
            f = min(s / max(1, args.mom_period), 1.0)
        m = args.mom_from + (args.mom_to - args.mom_from) * f
        for g in optimizer.param_groups:
            g['momentum'], g['dampening'] = (args.mem_momentum if g.get('mem') else m), 0.0
        return
    if args.mom_schedule == 'cos':
        f = (1.0 - math.cos(math.pi * min(s / max(1, args.mom_period), 1.0))) / 2.0
    else:
        f = (1.0 - math.cos(2.0 * math.pi * s / max(1, args.mom_period))) / 2.0
    m = args.mom_from + (args.mom_to - args.mom_from) * f
    for g in optimizer.param_groups:
        g['momentum'] = g['dampening'] = (args.mem_momentum if g.get('mem') else m)


_set_momentum(_start_step)
if args.mom_schedule != 'const':
    _ms = (f'{args.mom_steps} levels, one every {args.mom_period} steps' if args.mom_schedule == 'steps'
           else f'over {args.mom_period} steps')
    print(f'--mom_schedule {args.mom_schedule}: momentum {args.mom_from} -> {args.mom_to}, {_ms}, now '
          f'{optimizer.param_groups[0]["momentum"]:.4f}', flush=True)

# ── training loop ─────────────────────────────────────────────────────────────

stop = threading.Event()
q = queue.Queue(maxsize=args.batch)
w = threading.Thread(target=worker, args=(stop, q, hf_datasets))
w.start()

# Image rows: each holds its current image in a GPU canvas, and every step a fresh random
# 224x224 crop of it goes through the encoder. Text rows get a zero image grid.
# --imagine rows hold their latest invented picture the same way; until a row's first picture
# of an example arrives it is not live and gets a zero grid, like a plain text row.
_BANK_ROWS = _IMAGE_ROWS + _SYNTH_ROWS
_img_rows = torch.tensor(_BANK_ROWS, dtype=torch.long, device=args.device)
_bank_of = {r: j for j, r in enumerate(_BANK_ROWS)}
img_bank = torch.zeros(len(_BANK_ROWS), 3, _IMG_BANK, _IMG_BANK, dtype=torch.uint8,
                       device=args.device)
img_fit = torch.zeros(len(_BANK_ROWS), 3, _IMG_IN, _IMG_BANK, dtype=torch.uint8,
                      device=args.device)
img_hw = torch.full((len(_BANK_ROWS), 3), float(_IMG_BANK), device=args.device)
img_live = torch.tensor([r in _IMAGE_ROWS for r in _BANK_ROWS], dtype=torch.bool,
                        device=args.device)
if model.streams == 3 and _BANK_ROWS:
    raise SystemExit('--streams 3: image corpora and --imagine are not supported yet')
if _BANK_ROWS and model.img_enc is None:
    raise SystemExit('--mix has an image corpus (or --imagine is on) but the model has no '
                     'image encoder')
# rows of each corpus, for the per-corpus loss columns of a mixed run
_rows_of, _r = {}, 0
for _n, _k in _MIX:
    _rows_of.setdefault(_n, []).extend(range(_r, _r + _k))
    _r += _k
_text_names = [n for n in _rows_of if n not in _MEDIA_DATASETS]
# --continuous: rows whose example kind keeps its registers across example boundaries
_continuous_row = torch.tensor([('image' if n in _IMAGE_DATASETS else 'video' if n in _VIDEO_DATASETS
                                 else 'text') in _continuous
                           for n, k in _MIX for _ in range(k)], device=args.device)
_video_row = torch.tensor([n in _VIDEO_DATASETS for n, k in _MIX for _ in range(k)], device=args.device)
_text_row = torch.tensor([n not in _MEDIA_DATASETS for n, k in _MIX for _ in range(k)], device=args.device)

# Video rows: each holds its example's JPEG frames (decoded on the GPU when the frame on screen
# changes, cropped 224x224 at a random offset per example along the longer side) and the Mimi
# latents of its sound in a fixed-size GPU buffer; every step the current frame goes through
# the image encoder and the last S*S Mimi frames heard make the audio grid.
_vid_rows = torch.tensor(_VIDEO_ROWS, dtype=torch.long, device=args.device)
_vid_of = {r: j for j, r in enumerate(_VIDEO_ROWS)}
_VID_CAP = int(_VID_MAXSPAN * _AUD_RATE) + 256         # Mimi frames a row's buffer holds
vid_cur = torch.zeros(len(_VIDEO_ROWS), 3, _IMG_IN, _IMG_IN, dtype=torch.uint8, device=args.device)
_own = None                  # --inner_voice: each row's token sampled at the last step (its next input
                             # after a silent tick)
vid_grid = None              # the frozen encoder's grid of vid_cur, recomputed only for rows whose
                             # frame changed (frames are held between 2 fps updates)
vid_lat = (torch.zeros(len(_VIDEO_ROWS), _AUD_DIM, _VID_CAP, dtype=torch.float16, device=args.device)
           if _VIDEO_ROWS and model.aud_width and model.audio_encoder not in _WAV_ENCODERS else None)
# quartznet: each video row's int16 sound buffer (see _qn_buffer), its audio grid and the cells
# heard when that was computed (it runs only for rows whose sound refreshed)
vid_wav = (torch.zeros(len(_VIDEO_ROWS), _QN_WIN + _VID_CAP * _QN_HOP, dtype=torch.int16,
                       device=args.device)
           if _VIDEO_ROWS and model.audio_encoder in _WAV_ENCODERS else None)
vid_agrid = None
vid_heard = torch.full((len(_VIDEO_ROWS),), -1.0, device=args.device)
if _VIDEO_ROWS and model.img_enc is None:
    raise SystemExit('--mix has a video corpus but the model has no image encoder')
_vid_rec = False             # --sample_vis: record the next example to start in any video row


def _grad_norm():
    """The global gradient norm, one host sync (not one per parameter tensor: behind a GPU
    shared with another process each sync waits its turn)."""
    g = [p.grad.detach() for p in _trainable if p.grad is not None]
    return float(torch.linalg.vector_norm(torch.stack(torch._foreach_norm(g)))) if g else 0.0


_gn_hist = collections.deque(maxlen=4096)   # --ckpt_guard: recent per-step gradient norms
_guard_skips = 0
_saved_at = [None]                          # the step of the last checkpoint written


def _ckpt_blowing_up(i):
    """--ckpt_guard: True (and a CKPT line) when this step's save should be skipped: the last 32 steps' median
    gradient norm is more than --ckpt_guard times the median of the last 4,096, at most 3 saves in a row."""
    global _guard_skips
    if not args.ckpt_guard or len(_gn_hist) < 1024:
        return False
    h = list(_gn_hist)
    recent, base = statistics.median(h[-32:]), statistics.median(h)
    if recent <= args.ckpt_guard * base:
        _guard_skips = 0
        return False
    if _guard_skips >= 3:
        _emit(f'CKPT step {i:10} grad median {recent:.3g} vs {base:.3g} ({recent / base:.1f}x): saving anyway, '
              f'{_guard_skips} saves skipped in a row (the last good one is {args.save}.prev)')
        _guard_skips = 0
        return False
    _guard_skips += 1
    _emit(f'CKPT step {i:10} grad median {recent:.3g} vs {base:.3g} ({recent / base:.1f}x > {args.ckpt_guard:g}): '
          f'save skipped, {args.save} kept ({_guard_skips} in a row)')
    return True


def _save(i, n_examples, guard=False):
    if guard and _ckpt_blowing_up(i):
        return
    if not all(torch.isfinite(t).all() for t in model.state_dict().values()
               if t.is_floating_point()):
        print(f'WARNING: non-finite params at step {i}; skipping checkpoint save')
        return
    log = open(args.log).read() if os.path.exists(args.log) else ''
    _saved_at[0] = i
    if os.path.exists(args.save):    # the previous checkpoint, kept one save back
        os.replace(args.save, args.save + '.prev')
    torch.save({'saved_args': vars(args), 'state_dict': model.state_dict(), 'log': log,
                'step': i, 'examples': n_examples, 'examples_by': dict(_n_by), 'tokens': n_tokens,
                'lr': optimizer.param_groups[0]['lr'],
                'optimizer': optimizer.state_dict(), 'opt_names': _opt_names(),
                'win_optimizer': _win_opt.state_dict() if _win_opt is not None else None,
                'weight_ema': {T: dict(e) for T, e in _wema.items()},
                'plateau': dict(_plateau) if args.schedule == 'plateau' else None,
                'sharpctl': dict(_sharpctl) if args.schedule == 'sharp' else None}, args.save)


_release = {'t': None, 'proc': None}


def _release_maybe(i):
    """--release_every_h: start a weights release of the checkpoint just saved, at a step whose EVALBL and EVALSB
    are in the log, H hours after the last one (the first at the first such step)."""
    if not args.release_every_h or not args.eval_interval or i % args.eval_interval or i <= _start_step:
        return
    k = i // args.eval_interval
    if not (args.eval_babylm and k % args.eval_babylm == 0 and args.eval_bench and k % max(1, args.eval_bench_every) == 0):
        return
    if _release['t'] is not None and time.time() - _release['t'] < args.release_every_h * 3600:
        return
    p = _release['proc']
    if p is not None and p.poll() is None:
        _emit(f'RELEASE step {i:10} skipped: the release started at step {_release["step"]} is still running')
        return
    if not os.path.exists(args.save):
        return
    try:
        run = os.path.basename(args.save).removesuffix('.pt')
        d = os.path.join(args.release_dir, run, str(i))
        os.makedirs(d, exist_ok=True)
        ck = os.path.join(d, 'ckpt.pt')
        shutil.copyfile(args.save, ck)
        cmd = ['nice', '-n', '19', sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tools',
                                                                  'release_weights.py'),
               '--ckpt', ck, '--log', args.log, '--out', os.path.join(d, 'hf'), '--src', args.release_src]
        cmd += ['--push'] if args.release_push else []
        env = {k_: v for k_, v in os.environ.items() if k_ not in ('HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN')}
        env['CUDA_VISIBLE_DEVICES'] = ''
        _release.update(t=time.time(), step=i, proc=subprocess.Popen(
            cmd, stdout=open(os.path.join(d, 'release.out'), 'w'), stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL, env=env, start_new_session=True))
        _emit(f'RELEASE step {i:10} started ({"push" if args.release_push else "dry run"}): {d}/release.out')
    except Exception as e:
        print(f'WARNING: --release_every_h failed at step {i}: {e!r}', flush=True)


def _gen_lines(i):
    """GEN samples (text-only, from <NUL> and --prompt), captions of --gen_images held-out
    images per image eval corpus for the --gen_vis panel (one GENI/REF pair of them in the
    log), and a recent training text per corpus."""
    lines = []
    for p in dict.fromkeys(['', args.prompt]):
        prompt = _prompt_ids(p)
        out = model.generate(prompt, args.gen_len or _GEN_SAMPLE, temperature=args.temperature)
        lines.append(f'GEN step {i:10} [{p or NUL_TEXT}]: {_render(prompt + out)}')
        sc = _gen_scorer.score(_decode_plain(out)) if _gen_scorer else ''
        if sc:
            if args.fluency_target and not p and _gen_scorer.pct is not None:
                # --fluency_target: integral control of log(min_p) on this sample's fluency
                err = (args.fluency_target - max(-100.0, min(300.0, _gen_scorer.pct))) / 100.0
                args.min_p = min(0.9, max(1e-4, (args.min_p or 0.1) * math.exp(args.fluency_gain * err)))
            if args.min_p:
                sc += f' min_p {args.min_p:.4f}'
            lines.append(f'GENSCORE step {i:10} [{p or NUL_TEXT}]: {sc}')
    panel = []
    for c in _eval_corpus_names():
        if c not in _IMAGE_DATASETS or model.img_enc is None or not args.gen_images:
            continue
        n = len(_eval_docs(c))
        if not n:
            continue
        # a new random set of held-out images at every GEN, keyed by the step alone so a
        # resume redraws the same set and runs see the same images at the same step; the log
        # gets one pair per GEN, the first of the set
        ks = random.Random(f'{c}:{i}').sample(range(n), min(n, args.gen_images))
        logk = ks[0]
        for k in ks if args.gen_vis and _gen_inbox is not None else [logk]:
            prompt = _prompt_ids()
            out = model.generate(prompt, _GENI_LEN, temperature=args.temperature,
                                 image=_eval_imgs[c][k])
            iid, cls, cap = _eval_meta[c][k]
            if k == logk:
                lines.append(f'GENI step {i:10} [{iid}{" " if cls else ""}{cls.split(",")[0]}]: '
                             f'{_render(prompt + out)}')
                lines.append(f'REF  step {i:10} [{iid}]: {_printable(cap[:400])}')
            panel.append((_eval_imgs[c][k].permute(1, 2, 0).numpy(),
                          (f'{cls.split(",")[0]}  ({iid})' if cls else iid), _decode_plain(out), cap))
    if panel and _gen_inbox is not None and args.gen_vis:
        try:
            _gen_inbox.put_nowait(('gen', i, panel))
        except queue.Full:
            pass                                  # viewer busy: skip this panel
    vpanel = []
    for c in _eval_corpus_names():
        if c not in _VIDEO_DATASETS or model.img_enc is None or not args.gen_images:
            continue
        # fresh held-out videos every refresh (the eval set's 64 kept coming back), each
        # from a random event
        rng = random.Random(f'{c}:{i}')
        want = min(_GENV_CLIPS, args.gen_images) if args.gen_vis and _gen_inbox is not None else 1
        try:
            clips = [g for g in (_gen_clip(c, rng) for _ in range(want)) if g is not None]
        except Exception as e:
            print(f'WARNING: GEN video clips: {e!r}', flush=True)
            clips = []
        for n_clip, (steps, v) in enumerate(clips):
            # the caption generated with picture and sound over the media time of the clip's
            # first _GENV_LEN reference tokens; each stream shown up to REF's length, with a
            # mark every _GENV_MARK s of media time
            ys = [y for _, y in steps]
            vid, cat, _ = v.meta
            tick0 = v.t0 + v.phase / v.rate
            if isinstance(ys[0], tuple):     # --fifo3: each stream beside its own reference
                L = min(len(ys), int(_GENV_SECS * v.rate))
                gen3 = model.generate3(L, v, temperature=args.temperature)
                caps = {}
                for lab, st in (('see', 2), ('hear', 1), ('think', 0)):
                    at = [k for k in range(L) if ys[k][st] != _SIL]
                    caps[lab] = _timed_text(gen3[0][st], gen3[1][st], tick0, v.rate, 1 << 30)
                    caps[f'{lab} REF'] = _timed_text([ys[k][st] for k in at], at, tick0, v.rate,
                                                     1 << 30)
                    if n_clip == 0:
                        lines.append(f'GENV step {i:10} [{vid}{" " if cat and lab == "see" else ""}'
                                     f'{cat if lab == "see" else ""}] {lab}: '
                                     f'{_printable(_decode_plain(gen3[0][st]))}')
                        lines.append(f'REF  step {i:10} [{vid}] {lab}: '
                                     f'{_printable(_decode_plain([ys[k][st] for k in at]))}')
                ref_t = None
            else:
                at = [j for j, y in enumerate(ys) if y != _SIL][:_GENV_LEN]
                ref = _decode_plain([ys[j] for j in at])
                n_ref = max(1, len(ref))
                L = at[-1] + 1 if at else len(ys)
                ref_t = _timed_text([ys[j] for j in at], at, tick0, v.rate, n_ref)
            if ref_t is None:
                pass
            elif model.streams == 3:
                (tx, vo, im_), (ttx, tvo, tim) = model.generate3(L, v, temperature=args.temperature)
                caps = {lab: _timed_text(ids, tk, tick0, v.rate, n_ref)
                        for lab, ids, tk in (('see', im_, tim), ('hear', vo, tvo),
                                             ('think', tx, ttx))}
                if n_clip == 0:
                    tag = f'[{vid}{" " if cat else ""}{cat}]'
                    for lab, ids in (('see', im_), ('hear', vo), ('think', tx)):
                        lines.append(f'GENV step {i:10} {tag} {lab}: '
                                     f'{_printable(_decode_plain(ids)[:n_ref])}')
                        tag = f'[{vid}]'
                    lines.append(f'REF  step {i:10} [{vid}]: {_printable(ref)}')
            else:
                cap = model.generate(_prompt_ids(), len(ys), temperature=args.temperature, video=v,
                                     stop_chars=n_ref)
                L = max(1, min(len(ys), len(cap)))
                caps = {'A+V': _decode_plain(cap)[:n_ref]}
                if n_clip == 0:
                    lines.append(f'GENV step {i:10} [{vid}{" " if cat else ""}{cat}]: '
                                 f'{_printable(_decode_plain(cap)[:n_ref])}')
                    lines.append(f'REF  step {i:10} [{vid}]: {_printable(ref)}')
            # the sound from the window's start (a quartznet buffer / the codes begin a0 cells
            # in, up to 64 cells before it) to the last cell heard
            c0 = max(0.0, v.t0 * _AUD_RATE - v.a0)
            c1 = max(c0 + 1, v.ai[L - 1])
            spec = None
            if model.aud_enc is not None:
                spec = (_spectro(None, args.device, v.lat[_QN_WIN + round(c0 * _QN_HOP):
                                                          _QN_WIN + int(c1 * _QN_HOP)])
                        if v.lat.dim() == 1 else
                        _spectro(v.codes[:, int(c0):int(c1)], args.device))
            f1 = v.fi[L - 1]
            sel = np.linspace(v.fi[0], f1, 4).round().astype(int)
            strip = np.concatenate([v.frames[f].permute(1, 2, 0).numpy() for f in sel], axis=1)
            ftimes = [(v.f0 + f) / v.fps for f in sel]
            t1 = v.t0 + (L - 1 + v.phase) / v.rate
            ext = (v.t0, v.t0 + (spec.shape[1] / 100 if spec is not None else t1 - v.t0))
            vpanel.append((strip, spec, f'{vid}  {cat}  {v.t0:.0f}-{t1:.0f}s'.strip(),
                           dict(caps, REF=ref_t) if ref_t is not None else caps, ftimes, ext))
    if vpanel and _gen_inbox is not None and args.gen_vis:
        try:
            _gen_inbox.put_nowait(('genv', i, vpanel))
        except queue.Full:
            pass
    with _text_lock:
        samples = {n: st['sample'] for n, st in _text_stats.items() if st['sample'] and n in _MEDIA_DATASETS}
    for n, smp in samples.items():
        lines.append(f'TXT-{n}: {_printable(_sample_window(smp))}')
    # TXT-SAMPLE: what a random text row has just read (so the draw follows the batch's shares),
    # labelled with its corpus and row
    rows = [r for r, n in enumerate(_ROW_CORPUS) if n not in _MEDIA_DATASETS]
    if rows and len(_ROW_SLOTS) == len(_ROW_CORPUS):
        r = random.Random(i).choice(rows)
        sl = _ROW_SLOTS[r]
        steps, pos = sl.steps, sl.pos
        txt = _decode_plain([y for _, y in steps[max(0, pos - args.txt_len):pos]]) if steps else ''
        lines.append(f'TXT-SAMPLE: [{_ROW_CORPUS[r]} row {r}] {_printable(txt[-args.txt_chars:])}')
    return lines


def _spectro(codes, dev, w16=None):
    """Mimi codes -> log-magnitude spectrogram [freq, time] numpy (0-8 kHz, 100 columns/s),
    from the sound the frozen Mimi decoder renders; or of w16, int16 sound at 16 kHz."""
    if w16 is not None:
        wav = torch.as_tensor(w16).to(dev).float() / 32768.0
        n_fft, hop = 683, 160                    # 342 bins over 0-8 kHz, as below
    else:
        wav = torch.from_numpy(model.aud_enc.audio(codes, dev)).to(dev)
        n_fft, hop = 1024, 240
    if wav.numel() < n_fft:
        return np.zeros((171, 1), np.float32)
    S_ = torch.stft(wav, n_fft=n_fft, hop_length=hop, window=torch.hann_window(n_fft, device=dev),
                    return_complex=True).abs()
    return torch.log10(S_[:342] + 1e-4).cpu().numpy()


def _video_panel(i, m, off):
    """--sample_vis: one training video example as the TRAIN video window shows it: its first
    _VID_PANEL_TOK tokens, up to _VID_PANEL_CELLS frames spread over them (each labelled with
    the tokens read while it was on screen), and the spectrogram of the sound over that span."""
    ys = [y for _, y in m['steps']]
    head = None
    if ys and isinstance(ys[0], tuple):
        # --fifo3: the first _GENV_SECS s, each stream's targets marked every _GENV_MARK s of
        # media time; frames labelled with the speech heard while they were on screen
        W = min(m['n'], int(_GENV_SECS * m['clock']))
        head = []
        for lab, st in (('see', 2), ('hear', 1), ('think', 0)):
            at = [k for k in range(W) if ys[k][st] != _SIL]
            head.append((lab, _timed_text([ys[k][st] for k in at], at, m['t0'], m['clock'],
                                          1 << 30)))
        ys = [y[1] for y in ys]
    elif m.get('clock'):            # ticks: as many as the first _VID_PANEL_TOK tokens span
        at = [k for k, y in enumerate(ys) if y != _SIL]
        W = at[min(_VID_PANEL_TOK, len(at)) - 1] + 1 if at else m['n']
    else:
        W = min(m['n'], _VID_PANEL_TOK)
    fi, ids = m['fi'][:W], ys[:W]
    frames = sorted(set(fi))
    pick = frames[::max(1, math.ceil(len(frames) / _VID_PANEL_CELLS))][:_VID_PANEL_CELLS]
    ims = _decode_jpegs([m['jpegs'][f] for f in pick], 'cpu')
    cells = []
    for f, im in zip(pick, ims):
        ks = [k for k, g in enumerate(fi) if g == f]
        a, b = ks[0], ks[-1] + 1
        cells.append((_thumb(_crop224(im, off), 160), (m['f0'] + f) / m['fps'], a, b,
                      _decode_plain(ids[a:b])))
    a_end = m['ai'][W - 1] if W else 0
    if m.get('wav') is not None:
        spec = _spectro(None, args.device, m['wav'][_QN_WIN:_QN_WIN + int(max(1, a_end) * _QN_HOP)])
    elif model.aud_enc is not None:
        spec = _spectro(m['codes'][:, :int(max(1, a_end))], args.device)
    else:
        spec = np.zeros((1, 1), np.float32)
    ext = (m['a0'] / _AUD_RATE, (m['a0'] + a_end) / _AUD_RATE)
    n = f'{m["n"]} ticks at {m["clock"]:g} Hz' if m.get('clock') else f'{m["n"]} tokens'
    head = head or _decode_plain(ids)
    return ('video', i, m['name'], head, cells, spec, ext, n)


_VID_PANEL_TOK = 400         # TRAIN video window: tokens shown ...
_VID_PANEL_CELLS = 12        # ... and frames
_GENV_CLIPS = 1              # GEN video window: clips per refresh ...
_GENV_SPAN = 60.0            # ... each a window of at most this many seconds from a random event
_GENV_MARK = 5.0             # ... its captions marked every this many seconds of media time
_GENV_SECS = 20.0            # ... --fifo3: each clip's first this many seconds
_GENV_LEN = 80               # ... REF = each clip's first this many reference tokens, and the
                             # generated caption runs until it is as long as REF (characters)


def _thumb(x, side):
    """uint8 [3, h, w] (GPU) -> uint8 HWC numpy with its longer side `side`."""
    s = side / max(x.shape[1:])
    size = (max(1, round(x.shape[1] * s)), max(1, round(x.shape[2] * s)))
    t = F.interpolate(x[None].float(), size=size, mode='area')[0]
    return t.round().clamp(0, 255).byte().permute(1, 2, 0).cpu().numpy()


_sample = None                # --sample_vis: {'row', 'rec'} while recording one example
_img_name = {}                # bank index -> 'class (id)' of the image it holds
_IMG_MEAN_T = torch.tensor(_IMG_MEAN, device=args.device).view(3, 1, 1)
_IMG_STD_T = torch.tensor(_IMG_STD, device=args.device).view(3, 1, 1)


def _record_sample(i, x_list, flag_list, views):
    """--sample_vis: from the next start of an example on the recorded row until the next
    one, keep each step's crop (as the encoder saw it) and the token read with it; then send
    the example to the viewer."""
    global _sample
    r = _sample['row']
    j = _bank_of[r]
    if flag_list[r]:
        if _sample['rec'] is not None:                # the recorded example just ended
            rec = _sample['rec']
            try:
                _gen_inbox.put_nowait(('sample', rec['step'], rec['img'], rec['name'],
                                       rec['crops'], rec['toks']))
            except queue.Full:
                pass
            _sample = None
            return
        h, w = int(img_hw[j, 0]), int(img_hw[j, 1])
        _sample['rec'] = {'step': i, 'img': _thumb(img_bank[j, :, :h, :w], 360),
                          'name': f"{_img_name.get(j, '')}   {h}x{w} px",     # cropped from
                          'crops': [], 'toks': []}
    rec = _sample['rec']
    if rec is not None and len(rec['crops']) < 160:
        crop = ((views[j] * _IMG_STD_T + _IMG_MEAN_T) * 255.0).clamp(0, 255)
        if x_list[r] < 0:                 # <NUL> blinks: the model saw no image, show black
            crop = torch.zeros_like(crop)
        rec['crops'].append(_thumb(crop, 96))
        rec['toks'].append(NUL_TEXT if x_list[r] < 0 else _tokenizer.decode([x_list[r]]))


class _Imaginer:
    """--imagine: a text-to-image pipeline in a thread beside training, inventing the pictures
    of the --imagine rows from their own text. The main loop calls step() once per training
    step BEFORE the step's tokens are recorded, so a picture is always made from tokens the row
    has already read. The thread repeatedly takes the --imagine_batch rows that have read the
    most tokens since their last request (at least --imagine_min) and generates their pictures
    on its own CUDA stream; a picture that arrives after its row started a new example is
    dropped."""

    _CELLS = 12                   # pictures per TRAIN imagine panel

    def __init__(self, rows):
        self.rows = list(rows)
        self.hist = {r: [] for r in self.rows}    # tokens read in the current example
        self.doc = {r: 0 for r in self.rows}      # example counter per row
        self.fresh = {r: 0 for r in self.rows}    # tokens read since the last request
        self.busy = set()                         # rows with a request in flight
        self.lock = threading.Lock()
        self.done = queue.Queue()
        self.made, self.gap, self.t0 = 0, 0, time.time()
        self.rec = None                           # TRAIN imagine panel being recorded
        repo, self.steps, self.guidance = _IMAGINE_MODELS.get(args.imagine, (args.imagine, 1, 0.0))
        cuda = str(args.device).startswith('cuda')
        dtype = (torch.bfloat16 if 'Sana' in repo else torch.float16) if cuda else torch.float32
        from diffusers import AutoPipelineForText2Image
        if 'Sana_Sprint' in repo:
            from diffusers import SanaSprintPipeline
            pipe = SanaSprintPipeline.from_pretrained(repo, torch_dtype=dtype)
        else:
            kw = dict(variant='fp16') if 'stabilityai' in repo else {}
            pipe = AutoPipelineForText2Image.from_pretrained(repo, torch_dtype=dtype, **kw)
        pipe.set_progress_bar_config(disable=True)
        if getattr(pipe, 'safety_checker', None) is not None:
            pipe.safety_checker = None            # a blacked-out picture is no picture
        self.pipe = pipe.to(args.device)
        self.stream = torch.cuda.Stream(args.device) if cuda else None
        self.gen = torch.Generator(args.device).manual_seed(args.seed)
        print(f'--imagine: {repo} on {args.device} for {len(self.rows)} rows, '
              f'{self.steps} step(s), {args.imagine_size}px, window {args.imagine_window}',
              flush=True)
        threading.Thread(target=self._run, daemon=True).start()

    def _pick(self):
        """-> [(row, example counter, prompt)] for the next call, marking those rows busy."""
        with self.lock:
            cand = [r for r in self.rows if r not in self.busy
                    and self.fresh[r] >= args.imagine_min and self.hist[r]]
            cand.sort(key=lambda r: -self.fresh[r])
            out = []
            for r in cand[:args.imagine_batch]:
                self.gap += self.fresh[r]
                self.fresh[r] = 0
                self.busy.add(r)
                out.append((r, self.doc[r], self.hist[r][-args.imagine_window:]))
        return [(r, d, _tokenizer.decode(ids).strip()) for r, d, ids in out]

    def _run(self):
        while not stop.is_set():
            req = self._pick()
            if not req:
                time.sleep(0.005)
                continue
            try:
                # guidance always explicit: the pipeline default (CFG 7.5) burns out a turbo model
                kw = dict(prompt=[p for _, _, p in req], num_inference_steps=self.steps,
                          height=args.imagine_size, width=args.imagine_size,
                          guidance_scale=self.guidance, generator=self.gen, output_type='pt')
                with torch.cuda.stream(self.stream) if self.stream else contextlib.nullcontext():
                    ims = self.pipe(**kw).images
                    ims = (ims.float().clamp(0, 1) * 255).round().to(torch.uint8)
                if self.stream:
                    self.stream.synchronize()   # the main loop reads them on its own stream
            except Exception as e:
                print(f'--imagine: generation failed: {e!r}', flush=True)
                with self.lock:
                    self.busy.difference_update(r for r, _, _ in req)
                time.sleep(1.0)
                continue
            for (r, d, p), im in zip(req, ims):
                self.done.put((r, d, p, im))

    def step(self, i, x_list, flag_list):
        """Install the pictures that arrived (into the bank, marking their rows live), then
        record this step's tokens: a row starting an example forgets its text and picture."""
        while True:
            try:
                r, d, p, im = self.done.get_nowait()
            except queue.Empty:
                break
            with self.lock:
                self.busy.discard(r)
                stale = d != self.doc[r]
            if stale:
                continue
            if im.is_cuda:     # made on the generator's stream: keep its memory from being
                im.record_stream(torch.cuda.current_stream())    # reused before our copies run
            j = _bank_of[r]
            _bank_put(img_bank, img_hw, img_fit, j, im)
            img_live[j] = True
            self.made += 1
            if self.rec is not None and r == self.rec['row'] and self.rec['toks']:
                self.rec['cells'].append([_thumb(im, 128), len(self.rec['toks']), None, p])
        if self.rec is not None:
            self._record(i, x_list, flag_list)
        with self.lock:
            for r in self.rows:
                if flag_list[r]:
                    self.hist[r], self.fresh[r] = [], 0
                    self.doc[r] += 1
                    img_live[_bank_of[r]] = False
                if x_list[r] >= 0:
                    self.hist[r].append(x_list[r])
                    self.fresh[r] += 1

    def record(self, i):
        """--sample_vis: record the next example of the first --imagine row (unless one is
        still being recorded)."""
        if self.rec is None:
            self.rec = {'row': self.rows[0], 'step': i, 'toks': None, 'cells': []}

    def _record(self, i, x_list, flag_list):
        rec, r = self.rec, self.rec['row']
        if rec['toks'] is None:                   # waiting for the next example to start
            if flag_list[r]:
                rec['toks'], rec['step'] = [], i
            else:
                return
        elif flag_list[r] or len(rec['cells']) > self._CELLS or len(rec['toks']) >= 4000:
            n = len(rec['toks'])
            cells = rec['cells'][:self._CELLS]
            for k, c in enumerate(cells):         # each picture is shown until the next one
                c[2] = cells[k + 1][1] if k + 1 < len(cells) else n
            text = _tokenizer.decode([t for t in rec['toks'] if t >= 0])
            if cells and _gen_inbox is not None:
                spans = [(th, a, b, _tokenizer.decode([t for t in rec['toks'][a:b] if t >= 0]), p)
                         for th, a, b, p in cells]
                try:
                    _gen_inbox.put_nowait(('imagine', rec['step'], text, n, spans))
                except queue.Full:
                    pass
            self.rec = None
            return
        rec['toks'].append(x_list[r])

    def stats(self):
        """' img/s .. img_tok .. live ..' since the last call: pictures installed per second,
        tokens a row read between requests, and the share of rows with a picture."""
        now = time.time()
        rate = self.made / max(1e-9, now - self.t0)
        gap = self.gap / max(1, self.made)
        live = float(img_live[[_bank_of[r] for r in self.rows]].float().mean())
        self.made, self.gap, self.t0 = 0, 0, now
        return f' img/s {rate:5.1f} img_tok {gap:5.1f} live {live:4.2f}'


_imaginer = _Imaginer(_SYNTH_ROWS) if _SYNTH_ROWS else None

_mem_first = True                # MEM once at the start (_mem_lines needs a training window's stats)
larr, garr = [], []
_blk, _blk_start = [], None      # --bptt: the current block's (loss, inputs) and its starting state
_cdb = []                        # --convdelta: the current window's (x, y, reset) per tick
_CD_SLICE = 16                   # --convdelta: ticks per checkpointed decoder + loss slice


def _cd_losses(o, y):
    """--convdelta: o [B, Ts, N, S, S], y [B, Ts(, 3)] -> per-tick losses [Ts] and ce [B, Ts(, 3)]
    (detached)."""
    ls, cs = [], []
    for j in range(o.shape[1]):
        loss, ce = _train_loss(model.heads(o[:, j]), y[:, j])
        ls.append(loss)
        cs.append(ce.detach())
    return torch.stack(ls), torch.stack(cs, 1)

_etr_start = None                # --learn_win: the sensitivity traces at that start
_rows_t = {}                 # each corpus's training rows as a device index tensor


def _train_loss(logits, y):
    """One step's training loss of logits [B(, 3), V] against y -> (loss, ce [B(, 3)])."""
    if model.streams == 3:       # <NUL> targets weigh --nul_weight; text on video rows: none
        ce_all = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1),
                                 reduction='none').view(y.shape)
        wt = torch.where(y == _NUL_ID, args.nul_weight, 1.0) * (y != -100)
        return (ce_all * wt).sum() / _loss_den(wt, y), ce_all
    if args.target_softmax:      # --target_vocab: the softmax over the scored tokens only
        logits = logits.masked_fill(~_tv_sets(logits.shape[-1], logits.device)['ok'], float('-inf'))
    ce_all = F.cross_entropy(logits, y, reduction='none')
    if args.target_loss:         # --target_vocab: the mean over the scored targets
        if _NUL_ID is not None:
            wt = torch.where(y == _NUL_ID, args.nul_weight, 1.0) * (y != -100)
            return (ce_all * wt).sum() / _loss_den(wt, y), ce_all
        return ce_all.sum() / (y != -100).sum().clamp(min=1), ce_all
    if args.inner_voice:
        return ce_all.sum() / (y != _SIL).sum().clamp(min=1), ce_all
    if _NUL_ID is not None:      # --clock_hz: <NUL> targets weigh --nul_weight
        wt = torch.where(y == _NUL_ID, args.nul_weight, 1.0)
        return (ce_all * wt).sum() / _loss_den(wt, y), ce_all
    return ce_all.mean(), ce_all


def _ckpt_tick(dff, x, y, flag, img, aud):
    """--ckpt_ticks: one training step from registers dff -> (loss, ce, logits, new registers),
    run under torch.utils.checkpoint (only ce and logits leave detached)."""
    model.dff = dff
    logits, _ = model(x, flag=flag, img=img, aud=aud, keep=args.reset_scale, graph=True)
    loss, ce_all = _train_loss(logits, y)
    return loss, ce_all.detach(), logits.detach(), model.dff


@contextlib.contextmanager
def _bn_hold():
    """--ckpt_ticks: the backward's recompute of a step leaves BatchNorm's running statistics
    where the step's forward moved them (momentum 0 keeps them; the batch statistics, and so
    the recomputed values, are the forward's), and their step counts where they were."""
    saved = [(m.momentum, m.num_batches_tracked.clone()) for m in _bn_layers]
    for m in _bn_layers:
        m.momentum = 0.0
    try:
        yield
    finally:
        for m, (mo, n) in zip(_bn_layers, saved):
            m.momentum = mo
            m.num_batches_tracked.copy_(n)


def _mmean(v, m):
    """Mean of v where m, nan where m is empty -- a GPU tensor, no host sync."""
    m = m.to(v.dtype)
    return (v * m).sum() / m.sum()


carr = {n: [] for n in _rows_of} if len(_rows_of) > 1 else {}
_nul_col = {n: 'nul' if sum(m in _VIDEO_DATASETS for m in _rows_of) == 1 else f'nul_{n}'
            for n in _rows_of if n in _VIDEO_DATASETS}      # STEP column: loss_nul when one
if carr and _NUL_ID is not None:
    carr.update({c: [] for c in _nul_col.values()})
i, n_examples, n_tokens = _start_step, _start_exs, _start_toks
_n_by = {n: int(_start_exs_by.get(n, 0)) for n in _rows_of}     # examples trained per corpus
# STEP columns ex_t/ep_t (text corpora pooled) and ex_i/ep_i (image corpora pooled): examples
# trained and passes over the data (examples / corpus size; a streaming text corpus, whose
# size is unknown, reports its reshuffle count instead)
_kinds = [(k, ns, [_corpus_size(n) for n in ns]) for k, ns in
          (('t', _text_names), ('i', [n for n in _rows_of if n in _IMAGE_DATASETS]),
           ('v', [n for n in _rows_of if n in _VIDEO_DATASETS])) if ns]


def _abbr(n):
    """A count in 6 characters: 9999, 437.4K, 2.544M, 25.44M, 254.4M, 2.544G."""
    if n < 10000:
        return f'{n:6d}'
    for div, unit in ((1e3, 'K'), (1e6, 'M'), (1e9, 'G')):
        v = n / div
        if v < 999.95 or unit == 'G':
            return f'{v:.{3 if v < 9.9995 else 2 if v < 99.995 else 1}f}{unit}'.rjust(6)


def _ex_ep():
    out = ''
    for k, ns, sizes in _kinds:
        ex = sum(_n_by[n] for n in ns)
        ep = (ex / sum(sizes) if all(sizes) else
              float(sum(_epoch[n] for n in ns)) / len(ns))
        out += f' ex_{k} {_abbr(ex)} ep_{k} {ep:6.3f}'
    return out


_prof, _prof_t = collections.defaultdict(float), [0.0]


def _pt(name):
    """--profile: charge the time since the last mark to name."""
    if args.profile:
        if args.device != 'cpu':
            torch.cuda.synchronize()
        t = time.perf_counter()
        _prof[name] += t - _prof_t[0]
        _prof_t[0] = t


_stop_req = False
_doc_rec = {}                # --doc_log: row -> [start step, ids] being recorded
_doc_next = 0                # the step from which the next document start is recorded


def _doc_log_step(i, x_one, flag_list):
    """--doc_log: extend the records in progress by this step's text input; a row's record
    ends at its next document (or --doc_log_len tokens) and is appended to --doc_log_file.
    From every --doc_log-th step on, the next text row starting a document opens one."""
    global _doc_next
    for r in list(_doc_rec):
        s0, ids = _doc_rec[r]
        if flag_list[r] or len(ids) >= args.doc_log_len:
            del _doc_rec[r]
            keep = (s0 // args.doc_log) % args.doc_keep == 0
            recs = _load_doc_records()
            recs.append((s0, i, np.array(ids, dtype=np.int32), keep))
            if not keep:          # drop the brief records that have aged out
                recs[:] = [d for d in recs if d[3] or i - d[1] < _DOC_BRIEF]
            if keep:
                with open(_doc_file(), 'a') as f:
                    print(json.dumps(dict(step=s0, end=i, ids=ids)), file=f)
        else:
            ids.append(int(x_one[r]))
    if i >= _doc_next:
        for n in _text_names:
            r = next((r for r in _rows_of[n] if flag_list[r] and r not in _doc_rec), None)
            if r is not None:
                _doc_rec[r] = [i, [int(x_one[r])]]
                _doc_next = (i // args.doc_log + 1) * args.doc_log
                break


def _on_sigterm(signum, frame):
    """The first SIGTERM asks the loop to save a checkpoint at the next step boundary and
    exit (a restart then loses no steps); a second one exits at once."""
    global _stop_req
    if _stop_req:
        os._exit(143)
    _stop_req = True
    print(f'\nSIGTERM: saving a checkpoint at the next step, then exiting', flush=True)


signal.signal(signal.SIGTERM, _on_sigterm)
_tok_buf = collections.deque(maxlen=args.step_tokens or 1)   # --step_tokens
_tok_gen = torch.Generator(device=args.device).manual_seed(0) if args.step_tokens else None

try:
    while True:
        if args.profile and i - _start_step == 50:
            _prof.clear()
            _pt('-')
            _prof.clear()
        if args.profile and i - _start_step == 50 + args.profile:
            tot = sum(_prof.values())
            print(f'\nPROFILE {args.profile} steps: {args.profile / tot:.2f} steps/s, '
                  f'{1000 * tot / args.profile:.1f} ms/step')
            for k, v in sorted(_prof.items(), key=lambda kv: -kv[1]):
                print(f'PROFILE {k:<12} {1000 * v / args.profile:8.2f} ms  {100 * v / tot:5.1f}%')
            if args.device != 'cpu':
                print(f'PROFILE peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB '
                      f'(--bptt {args.bptt}, batch {args.batch})')
            break
        if _stop_req:                # SIGTERM: save this step's weights and exit cleanly
            _save(i, n_examples)
            _emit(f'STOP step {i:10} SIGTERM: checkpoint saved at this step, exiting')
            break
        # before the save at the same step (same weights), so the checkpoint's copy of the log
        # holds its EVAL lines and a run resumed from it keeps them; not at step 0, where it
        # would only measure ln(vocab), nor at a resumed run's first step (the checkpoint it
        # loaded; --eval_at_start to measure it anyway)
        if _mem_first and model.cd is not None and model.cd[0].stats is not None:
            _mem_lines(_start_step)      # the run's starting windows (stats of its first window, the starting weights)
            _mem_first = False
        if args.eval_interval and i > 0 and ((i % args.eval_interval == 0 and i > _start_step) or
                                             (i == _start_step and args.eval_at_start)):
            _heldout_eval(i)
            if _judge is not None:
                _judge.park()
            _wema_eval(i)
            if args.schedule == 'plateau':
                _plateau_see(i, (_eval_results.get(_plateau_tag()) or {}).get('clean'))

        if i % args.checkpoint == 0:
            _save(i, n_examples, guard=True)
            _release_maybe(i)
            counts = _text_drain()
            te, tt = sum(e for e, _ in counts.values()), sum(t for _, t in counts.values())
            if te:
                ep = ' '.join(f'{n}={_epoch[n]}' for n in _text_names)
                per = (' | ' + ' '.join(f'{n} {e}/{t}' for n, (e, t) in counts.items())
                       if len(counts) > 1 else '')
                _emit(f'TEXT step {i:10} examples {te} tokens {tt} epoch {ep}{per}')

        if args.gen_interval and i % args.gen_interval == 0:
            _emit('\n' + '\n'.join(_gen_lines(i)) + '\n')
            if _judge is not None:
                _judge.park()
            if _gen_inbox is not None and args.sample_vis and _VIDEO_ROWS:
                _vid_rec = True                                     # record the next example
            elif _gen_inbox is not None and args.sample_vis and _IMAGE_ROWS:
                _sample = {'row': _IMAGE_ROWS[0], 'rec': None}     # record the next example
            elif _gen_inbox is not None and args.sample_vis and _imaginer is not None:
                _imaginer.record(i)

        _pt('other')
        x_list, y_list, flag_list, new_imgs, media = q.get()
        _pt('data_wait')
        # the text stream's input per row, for the image-bank tools (--fifo3 rows are triples)
        x_one = [x[0] if isinstance(x, tuple) else x for x in x_list]
        if args.doc_log:
            _doc_log_step(i, x_one, flag_list)
        n_examples += sum(flag_list)
        n_tokens += len(x_list)          # one token per row per step
        for n, rows in _rows_of.items():
            _n_by[n] += sum(flag_list[r] for r in rows)
        x = torch.tensor(x_list, dtype=torch.long).to(args.device)
        y = torch.tensor(y_list, dtype=torch.long).to(args.device)
        flag = torch.tensor(flag_list, dtype=torch.bool).to(args.device)
        if args.reset_prob < 1:      # --reset_prob: a document start without a reset (a discontinuity)
            flag = flag & (torch.rand(flag.shape, device=flag.device) < args.reset_prob)
        img = aud = None
        if _BANK_ROWS or _VIDEO_ROWS:
            img = torch.zeros(len(x_list), model.img_width, model.S, model.S, device=args.device)
        if _VIDEO_ROWS:
            for r, m in new_imgs:
                if r not in _vid_of:
                    continue
                j = _vid_of[r]
                if vid_lat is not None:
                    lat = model.aud_enc.latents(m['codes'][:, :_VID_CAP], args.device)
                    vid_lat[j].zero_()
                    vid_lat[j, :, :lat.shape[1]] = lat.half()
                if vid_wav is not None:
                    snd = torch.from_numpy(m['wav'][:vid_wav.shape[1]])
                    vid_wav[j].zero_()
                    vid_wav[j, :len(snd)] = snd.to(args.device, non_blocking=True)
                    vid_heard[j] = -1
                if _vid_rec:          # any row: one row's examples can run for minutes
                    _vid_rec = False
                    try:
                        _gen_inbox.put_nowait(_video_panel(i, m, m['off']))
                    except queue.Full:
                        pass
            idx, shown = media
            if model.streams == 3:
                kout_v = torch.tensor([t[2] for t in idx], dtype=torch.long, device=args.device)
                kin_v = torch.tensor([t[3] for t in idx], dtype=torch.long, device=args.device)
            for j, im in shown:
                vid_cur[j] = im.to(args.device, non_blocking=True)
            if vid_grid is None:
                vid_grid = model.image_grid(_norm_u8(vid_cur))
            elif shown:
                js = torch.tensor([j for j, _ in shown], device=args.device)
                vid_grid[js] = model.image_grid(_norm_u8(vid_cur[js])).to(vid_grid.dtype)
            img[_vid_rows] = vid_grid
            _pt('image_enc')
            if vid_lat is not None or vid_wav is not None:
                aud = torch.zeros(len(x_list), model.aud_width, model.S, model.S, device=args.device)
                ends = torch.tensor([min(t[1], _VID_CAP) for t in idx], device=args.device)
            if vid_lat is not None:
                aud[_vid_rows] = model.audio_grid(vid_lat, ends).float()
            elif vid_wav is not None:
                ch = (ends != vid_heard).nonzero()[:, 0]
                if vid_agrid is None:
                    vid_agrid = torch.zeros(len(_VIDEO_ROWS), model.aud_width, model.S, model.S,
                                            device=args.device)
                if len(ch):
                    vid_agrid[ch] = model.audio_grid(vid_wav[ch], ends[ch])
                    vid_heard[ch] = ends[ch]
                aud[_vid_rows] = vid_agrid
            _pt('audio_enc')
        if _BANK_ROWS:
            for r, (im, name) in new_imgs:
                if r in _vid_of:
                    continue
                j = _bank_of[r]
                _bank_put(img_bank, img_hw, img_fit, j, im.to(args.device, non_blocking=True))
                _img_name[j] = name
            if _imaginer is not None:
                _imaginer.step(i, x_one, flag_list)
            views = _views(img_bank, img_hw, img_fit)
            grid = model.image_grid(views)
            if _SYNTH_ROWS:              # a row without a picture yet sees a zero grid
                grid = grid * img_live[:, None, None, None]
            img[_img_rows] = grid
            if _sample is not None:
                _record_sample(i, x_one, flag_list, views)

        _pt('inputs')
        dff_prev = model.dff
        model.train()
        if args.bn_frozen:
            for m in _bn_layers:
                m.eval()
        if model.streams == 3 and not args.fifo3:   # one-stream (x, y) -> the three streams
            kin, kout = torch.zeros_like(x), torch.zeros_like(x)
            if _VIDEO_ROWS:
                kin[_vid_rows], kout[_vid_rows] = kin_v, kout_v
            x, y = _stream_xy(x, y, kin, kout, _video_row)
            if _own is not None:     # the inner voice: a video row's text stream reads its own word
                x[:, 0] = torch.where(_video_row & (x[:, 0] == _PAD), _own, x[:, 0])
        if args.inner_voice:         # after a silent tick the input is the model's own token
            if _own is not None:     # (none at a resumed run's first step: _PAD stays)
                fb = x == _PAD
                if args.voice_drop:  # --voice_drop: some silent ticks keep _PAD (no word)
                    fb &= torch.rand(x.shape, device=x.device) >= args.voice_drop
                if args.caption_feed:   # --caption_feed: some caption words -> the model's own
                    fb |= (x >= 0) & _video_row & \
                        (torch.rand(x.shape, device=x.device) < args.caption_feed)
                if args.text_feed:      # --text_feed: some text words -> the model's own
                    fb |= (x >= 0) & _text_row & \
                        (torch.rand(x.shape, device=x.device) < args.text_feed)
                x = torch.where(fb, _own, x)
        if model.cd is not None:     # --convdelta: hold the ticks; a full --bptt window runs at once
            if not _cdb:
                _blk_start = (model.dff if model.dff is not None and model.dff.shape[0] == len(x_list)
                              else model.new_state(len(x_list), x.device)).detach()
            _cdb.append((x, y, flag & ~_continuous_row))
            if len(_cdb) == args.bptt:
                Xb, Yb, Rb = (torch.stack([t[j] for t in _cdb], 1) for j in range(3))
                if args.target_loss:     # --target_vocab: unscored targets out of the loss (ignored, -100)
                    Yb = torch.where(_tv_mask(Xb, Yb, model.vocab), Yb, torch.full_like(Yb, -100))
                model.cd_ckpt = bool(args.ckpt_ticks)
                for _b in model.cd:      # --no-cd_scan_ckpt: only under the block checkpoint
                    _b.scan_ckpt = args.cd_scan_ckpt or not model.cd_ckpt
                o = model.seq_forward(Xb, Rb, _blk_start)[0]   # (the end state is not held through backward)
                o = o.view(len(x_list), args.bptt, *o.shape[1:])
                tl, tce = [], []
                for s0 in range(0, args.bptt, _CD_SLICE):  # decoders + loss, recomputed in backward
                    l_, c_ = torch.utils.checkpoint.checkpoint(_cd_losses, o[:, s0:s0 + _CD_SLICE],
                                                               Yb[:, s0:s0 + _CD_SLICE], use_reentrant=False)
                    tl.append(l_)
                    tce.append(c_)
                tl, tce = torch.cat(tl), torch.cat(tce, 1)
                loss = tl.mean()
                _pt('forward')
                if not torch.isfinite(loss):
                    print(f'\n*** HALT: non-finite loss at step {i}: {loss.item()}')
                    break
                loss.backward()
                del o
                _pt('backward')
                gnorm = _grad_norm()
                garr.append(gnorm)
                _gn_hist.append(gnorm)
                if not math.isfinite(gnorm):
                    print(f'\n*** HALT: non-finite grad at step {i}')
                    break
                if args.clip and gnorm > args.clip:
                    for p in model.parameters():
                        if p.grad is not None:
                            p.grad.mul_(args.clip / gnorm)
                optimizer.step()
                _wema_step()
                _dw_tick(i)
                _ladder_step = i
                _dead_tick(i)
                _pt('optimizer')
                _sharp_probe(i, Xb, Yb, Rb, _blk_start)
                _actstat_probe(i, Xb, Yb, Rb, _blk_start)
                # the state carried on: the window again with the updated weights, eval-mode BN
                model.eval()
                with torch.no_grad():
                    model.dff = model.seq_forward(Xb, Rb, _blk_start)[1]
                _pt('recompute')
                larr.extend(tl.detach().unbind(0))
                for j in range(args.bptt):
                    ce = tce[:, j]
                    for n, rows in _rows_of.items():
                        if n not in carr:
                            continue
                        rt = _rows_t.get(n)
                        if rt is None:
                            rt = _rows_t[n] = torch.tensor(rows, device=ce.device)
                        carr[n].append(ce[rt][:, 0].mean() if model.streams == 3 else ce[rt].mean())
                _cdb = []
        else:
            if args.bptt > 1 and not _blk:            # --bptt: a block starts from a detached state
                _blk_start, _etr_start = model.dff, model.etr
            if args.bptt == 1:
                _etr_start = model.etr
            model.etr_on = bool(model.learn)
            model.etr_inject = model.etr_on and len(_blk) == args.bptt - 1
            if args.ckpt_ticks:
                loss, ce_all, logits, model.dff = torch.utils.checkpoint.checkpoint(
                    _ckpt_tick, model.dff, x, y, flag & ~_continuous_row, img, aud, use_reentrant=False,
                    context_fn=lambda: (contextlib.nullcontext(), _bn_hold()))
            else:
                logits, _ = model(x, flag=flag & ~_continuous_row, img=img, aud=aud, keep=args.reset_scale,
                                  graph=args.bptt > 1)
                loss, ce_all = _train_loss(logits, y)
            model.etr_on = model.etr_inject = False
            if args.step_tokens:         # row 0's text-stream input and argmax prediction, kept on the GPU
                with torch.no_grad():
                    lg = (logits[0, 0] if logits.dim() > 2 else logits[0]).detach().float()[None]
                    pr = _truncate(F.softmax(lg / max(args.temperature, 1e-6), dim=-1))
                    _tok_buf.append(torch.stack([x[0, 0] if x.dim() > 1 else x[0],
                                                 torch.multinomial(pr, 1, generator=_tok_gen)[0, 0]]))
            if model.streams == 3:       # (--fifo3: no sample is ever fed back; _own stays None)
                if not args.fifo3:
                    with torch.no_grad():
                        _own = torch.multinomial(_truncate(F.softmax(logits[:, 0].detach().float(), dim=-1)), 1)[:, 0]
            elif args.inner_voice:
                with torch.no_grad():
                    _own = torch.multinomial(_truncate(F.softmax(logits.detach().float(), dim=-1)), 1)[:, 0]
            _pt('forward')
            if not torch.isfinite(loss):         # keep the last good checkpoint on disk
                print(f'\n*** HALT: non-finite loss at step {i}: {loss.item()} dff_max '
                      f'{float(model.dff.abs().max())} logit_max {float(logits.detach().abs().max())}')
                break
            if args.bptt > 1:            # --bptt: hold the step until its block is complete
                _blk.append((loss, x, flag & ~_continuous_row, img, aud))
            if args.bptt == 1 or len(_blk) == args.bptt:
                if args.bptt > 1:
                    loss_b = sum(t[0] for t in _blk) / len(_blk)
                    loss_b.backward()
                else:
                    loss.backward()
                _pt('backward')
                gnorm = _grad_norm()
                garr.append(gnorm)
                _gn_hist.append(gnorm)
                if not math.isfinite(gnorm):
                    print(f'\n*** HALT: non-finite grad at step {i}')
                    break
                if args.clip and gnorm > args.clip:
                    for p in model.parameters():
                        if p.grad is not None:
                            p.grad.mul_(args.clip / gnorm)
                _pt('grad_norm')
                optimizer.step()
                if _win_opt is not None:
                    _win_opt.step()
                    _win_opt.zero_grad()
                _wema_step()
                _dw_tick(i)
                _ladder_step = i
                _dead_tick(i)
                _pt('optimizer')
                # recompute this step's (--bptt: the block's) states with the updated weights
                # (eval-mode BatchNorm), so the state carried forward is the one the model would
                # compute at inference
                model.dff = _blk_start if args.bptt > 1 else dff_prev
                model.etr = _etr_start
                model.etr_on = bool(model.learn)
                model.eval()
                with torch.no_grad():
                    for _, xb, fb, ib, ab in (_blk or [(None, x, flag & ~_continuous_row, img, aud)]):
                        model(xb, flag=fb, img=ib, aud=ab, keep=args.reset_scale)
                model.etr_on = False
                _blk = []
                _pt('recompute')

            larr.append(loss.detach())   # 0-d GPU tensors, read once per --monitor (no sync per step)
            if carr:
                with torch.no_grad():
                    ce = ce_all.detach()
                    for n, rows in _rows_of.items():
                        rt = _rows_t.get(n)
                        if rt is None:
                            rt = _rows_t[n] = torch.tensor(rows, device=ce.device)
                        if model.streams == 3:
                            yr, cr = y[rt], ce[rt]
                            if n in _VIDEO_DATASETS:     # caption words (voice, image; --fifo3 text
                                c0 = 0 if args.fifo3 else 1   # too); <NUL> apart
                                isn = yr[:, c0:] == _NUL_ID
                                carr[n].append(_mmean(cr[:, c0:], ~isn))
                                carr[_nul_col[n]].append(_mmean(cr[:, c0:], isn))
                            else:                        # the text stream
                                carr[n].append(cr[:, 0].mean())
                        elif _NUL_ID is not None and n in _VIDEO_DATASETS:
                            # caption tokens only, as EVAL; the <NUL> targets get their own column
                            isn = y[rt] == _NUL_ID
                            carr[n].append(_mmean(ce[rt], ~isn))
                            carr[_nul_col[n]].append(_mmean(ce[rt], isn))
                        elif args.inner_voice and n in _VIDEO_DATASETS:   # caption ticks only
                            carr[n].append(_mmean(ce[rt], y[rt] != _SIL))
                        else:
                            carr[n].append(ce[rt].mean())
        if _T0 is not None:          # once, at the first step
            _emit(f'STARTUP step {i:10} wall to first step {time.time() - _T0:6.1f}s (of which datasets '
                  f'{_t_data:6.1f}s)')
            _T0 = None
        if i % args.monitor == 0 and larr:
            _g0 = optimizer.param_groups[0]
            # grad: the last update's grad norm (until 2026-12-27 the mean of the last --monitor updates,
            # with the last one as g1 at the end of the line)
            line = 'STEP {:10} wall {} loss {:12.9f} grad {:12.6f} lr {:10.9f}'.format(
                i, datetime.datetime.now(), torch.stack(larr[-args.monitor:]).mean().item(),
                garr[-1] if garr else float('nan'), _g0['lr'])
            if args.optimizer == 'sgd':
                line += ' mom {:5.3f}'.format(_g0.get('momentum', 0.0))
            if model.cd is not None and model.cd[0].stats is not None:
                # the memories: tau, the geometric mean over every head and block of the head's median window
                # (ticks) over the tokens and grid positions of the last training window, uncapped (every head
                # counts the same in log tau; the median ignores the rare gate that keeps its memory ~forever).
                # Until 2026-12-27 the slowest head's geometric mean seen through a 65,536-tick ceiling, then
                # briefly the harmonic mean (bbab1ad: ruled by the shortest heads, flat). beta, the mean write
                # strength
                _st = torch.stack([b.stats for b in model.cd])
            if model.cd is not None and model.cd[0].stats is not None and model.cd[0].tern:   # --cd_mem tern
                line += ' flip {:6.4f}'.format(_st[:, 0].mean().item())   # the share of ticks a register toggles
            elif model.cd is not None and model.cd[0].stats is not None:
                _gm = math.exp(min(_st[:, 0].mean().item(), 700.0))
                line += ' tau {} beta {:6.4f}'.format(f'{_gm:8.1f}' if _gm < 1e7 else f'{_gm:8.2e}',   # plain: parsers
                                                     _st[:, 1].mean().item())
                if model.cd[0].sig:          # --cd_gate_sig: fgate, the forget gate's dial sigmoid(g_a) as beta is
                    line += ' fgate {:6.4f}'.format(_st[:, 2].mean().item())   # the write gate's: 0.5 = at the base window
            else:
                flat = (model.regs(model.dff) if model.K else model.dff).reshape(-1)
                line += ' dff_mean {:12.5f} dff_std {:12.5f} dff_max {:11.3f}'.format(
                    flat.mean().item(), flat.std().item(), flat.abs().max().item())
                del flat     # a view of this state: holding it would keep it alive past the next window
            line += _ex_ep() + f' tok_t {n_tokens / 1e6:8.2f}M'
            if model.learn:
                line += ' win ' + '/'.join(f'{w:.1f}' for w in model.windows)
            if model.gate_stats is not None:
                line += ' gate {:.4f}/{:.4f}'.format(*model.gate_stats.tolist())
            if model.cd is not None and model.cd[0].gz is not None:   # --cd_gamma: ladder c, mean/max |c|
                _c = 0.99 * torch.tanh(torch.cat([b.gz.detach() for b in model.cd]))
                line += f' lad {_c.mean().item():.4f}/{_c.abs().max().item():.4f}'
            if _imaginer is not None:
                line += _imaginer.stats()
            for n, a in carr.items():
                v = torch.stack(a[-args.monitor:]).float().cpu().numpy()
                line += f' loss_{n} {np.nanmean(v) if np.isfinite(v).any() else float("nan"):6.3f}'
            _emit(line)
            if _tok_buf:
                t = torch.stack(list(_tok_buf)).tolist()
                _emit(f'TOK step {i:10} in: {_printable(_decode_plain([a for a, _ in t]))} || sampled: '
                      f'{_printable(_decode_plain([b for _, b in t]))}')
            del larr[:-args.monitor], garr[:-args.monitor]   # keep host RAM flat
            for a in carr.values():
                del a[:-args.monitor]

        _pt('stats')
        scheduler.step()
        _set_momentum(i + 1)
        optimizer.zero_grad()
        i += 1
        if args.run_steps is not None and i - _start_step >= args.run_steps:
            if _saved_at[0] != i:        # the last step's weights, unless just saved
                _save(i, n_examples)
            break
except KeyboardInterrupt:
    pass
except BaseException:
    stop.set()      # else the non-daemon worker keeps a crashed run alive and longrun waits forever
    # ... and a worker blocked on a full queue never sees stop: exit hard (longrun restarts)
    traceback.print_exc()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(1)

print('\nSTOPPING THREADS')
stop.set()
if _gen_proc is not None:
    _gen_proc.terminate()
while not q.empty():
    q.get()
w.join()
print('EXIT MAIN')
# Hard exit: streaming datasets keep native threads whose teardown can crash Python's
# finalization. Everything is already saved.
sys.stdout.flush()
sys.stderr.flush()
os._exit(0)

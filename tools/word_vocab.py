#!/usr/bin/env python
"""Build the word vocabulary of vla.py --tokenizer aoaw: known words as whole tokens, everything else as bytes.

The words come from one study of people, nothing else: the age-of-acquisition ratings of Kuperman, Stadthagen-
Gonzalez & Brysbaert (2012), "Age-of-acquisition ratings for 30,000 English words", Behavior Research Methods
44(4):978-990, doi:10.3758/s13428-012-0210-4, with the inflected forms of the rated lemmas (51,715 words; en.aoa.csv
from the Hugging Face dataset StephanAkkerman/English-Age-of-Acquisition). A word is a token when the rated age of
its lemma (AoA_Kup_lem, else AoA_Kup) is at most --max_aoa years and it is letters only. No corpus is read: the
vocabulary does not depend on the training data. Order: youngest age first, then alphabetical.

  ids 0..255     the UTF-8 bytes: numbers, punctuation, whitespace, other scripts and every word not in the list
  256 <cap>      the next word starts with a capital (The = <cap> the; ALL CAPS words are spelled in bytes)
  257 <nosp>     the next word has no space before it (a word token is ' word': the space is part of it)
  258..273       the clitics 's 't 're 've 'll 'd 'm n't, with ' and with ’, written right after the word
                 before (do n't, is n't, I 'm; the study rates no contractions)
  274..          the words

  python tools/word_vocab.py --aoa lab/target_vocab/en.aoa.csv --max_aoa 7 --out tools/vocab/aoa7w.json

It also writes <out>_tv.json, the --target_vocab sets for vla.py (EVALTV, --target_loss, --target_softmax): a
target is a known one unless it is a letter (a spelled word's letters, ASCII or UTF-8: é, Greek, CJK...) or the
space byte before one; non-ASCII punctuation (’ “ ” —) is scored. And <out>_tvbasic.json: of the bytes only
period, comma, question mark, exclamation mark, space and newline are scored (no digits, no other punctuation,
nothing non-ASCII), and a space, <nosp> or clitic next to an unscored byte is not scored either, so
--target_softmax writes words and . , ? ! only; <out>_tvdigits.json: the same and the digits 0-9.
"""
import argparse, csv, json, os, re, sys

ap = argparse.ArgumentParser()
ap.add_argument('--aoa', required=True, help='en.aoa.csv (Kuperman et al. 2012, with inflected forms)')
ap.add_argument('--max_aoa', type=float, required=True, help='known words: rated age of acquisition <= this (years)')
ap.add_argument('--out', required=True)
a = ap.parse_args()

CLITICS = ["'s", "'t", "'re", "'ve", "'ll", "'d", "'m", "n't", '’s', '’t', '’re', '’ve', '’ll', '’d', '’m', 'n’t']
NBASE = 256 + 2 + len(CLITICS)

age = {}
for r in csv.DictReader(open(a.aoa)):
    v = None
    for k in ('AoA_Kup_lem', 'AoA_Kup'):
        try:
            v = float(r[k])
            break
        except (ValueError, KeyError):
            pass
    w = r['Word'].strip().lower()
    if v is not None and v <= a.max_aoa and re.fullmatch('[a-z]+', w):
        age[w] = min(v, age.get(w, v))
words = sorted(age, key=lambda w: (age[w], w))
V = NBASE + len(words)
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
json.dump(dict(source='Kuperman, Stadthagen-Gonzalez & Brysbaert (2012), Behavior Research Methods 44:978-990, '
                      'doi:10.3758/s13428-012-0210-4; lemma age of acquisition, inflected forms',
               max_aoa=a.max_aoa, size=V, clitics=CLITICS, words=words), open(a.out, 'w'))

# --target_vocab sets: ok = everything but the letter bytes; a space byte followed by a letter byte (a spelled
# word's space) is the "first piece of a longer word" of vla.py's rule (alpha = {space}, alns = letter bytes).
# Non-ASCII letters too: mlead, the UTF-8 lead bytes of letters (Latin-1 and extended U+00C0-07FF, U+0800-1FFF,
# CJK and the rest U+3000-FFFF, 4-byte); their continuation bytes (cont) go with them. C2 (U+0080-00BF: ° « »)
# and E2 (U+2000-2FFF: ’ “ ” — € → ...) are symbols and punctuation: scored.
mlead = list(range(0xC3, 0xE0)) + [0xE0, 0xE1] + list(range(0xE3, 0xF0)) + list(range(0xF0, 0xF5))
letters = [ord(c) for c in 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz'] + mlead
tv = dict(source=f'{os.path.basename(a.out)}: known = word tokens, markers, clitics and non-letter bytes',
          tokenizer=re.sub(r'\.json$', '', os.path.basename(a.out)), vocab=V, max_aoa=a.max_aoa, words=len(words),
          ok=[i for i in range(V) if i not in letters], alpha=[32], alns=letters, enda=[],
          cont=list(range(0x80, 0xC0)), mlead=mlead)
tvp = re.sub(r'\.json$', '', a.out) + '_tv.json'
json.dump(tv, open(tvp, 'w'))

# the basic sets: bytes scored only . , ? ! space newline; a space before an unscored byte (rule: alpha {space}
# followed by alns), and a space, <nosp> or clitic after one (rule: alns after enda: ?  Yes, café's) are not scored
basic = [ord(c) for c in '.,?! \n']
unscored = [i for i in range(256) if i not in basic]
tvb = dict(tv, source=f'{os.path.basename(a.out)}: known = word tokens, markers, clitics, and . , ? ! space newline',
           ok=[i for i in range(V) if i >= 256 or i in basic], alpha=[32], alns=unscored + [32, 257] + list(range(258, NBASE)), enda=unscored)
for k in ('cont', 'mlead'):          # (every non-ASCII byte is unscored here)
    tvb.pop(k)
json.dump(tvb, open(re.sub(r'\.json$', '', a.out) + '_tvbasic.json', 'w'))
# the same with the digits 0-9 scored too (vla.py --word_unk --word_digits: numbers as digit tokens)
basic = [ord(c) for c in '.,?! \n0123456789']
unscored = [i for i in range(256) if i not in basic]
tvd = dict(tvb, source=f'{os.path.basename(a.out)}: known = word tokens, markers, clitics, . , ? ! space newline, digits',
           ok=[i for i in range(V) if i >= 256 or i in basic], alns=unscored + [32, 257] + list(range(258, NBASE)), enda=unscored)
json.dump(tvd, open(re.sub(r'\.json$', '', a.out) + '_tvdigits.json', 'w'))
print(f'{a.out}: {len(words):,} words with AoA <= {a.max_aoa} (youngest "{words[0]}" {age[words[0]]}, oldest '
      f'"{words[-1]}" {age[words[-1]]}) + {NBASE} bytes, markers, clitics = vocabulary {V:,}; {tvp}', file=sys.stderr)

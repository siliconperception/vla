#!/usr/bin/env python
"""Build a --target_vocab file: the words a child of a given age knows, as token-id sets for vla.py.

Source: the Kuperman, Stadthagen-Gonzalez & Brysbaert (2012) age-of-acquisition ratings with inflected forms
(51,715 words; en.aoa.csv from the Hugging Face dataset StephanAkkerman/English-Age-of-Acquisition). A word is
known when its lemma's rated age (AoA_Kup_lem, else AoA_Kup) is at most --max_aoa.

  python tools/target_vocab.py --aoa en.aoa.csv --max_aoa 10 --out data/target_vocab_aoa10.json

The output holds token-id sets of the tokenizer (vla.py applies them per target, see --target_vocab there):
  ok     a target that may be scored: a known word's token (with or without its leading space, any case),
         numbers, punctuation, whitespace (no letters), and the English clitics ('s 't 're 've 'll 'd 'm, and
         s t re ve ll d m alone: with a curly apostrophe pythia writes world’s as world ’ s)
  alpha  tokens that are letters only (after an optional leading space): the pieces of words
  alns   alpha tokens with no leading space: they continue a word when the token before ends in a letter
  enda   tokens whose last character is a letter
A target is scored when ok[y_t], it does not continue a word (not alns[y_t] after enda[x_t]) and it is not
the first piece of a longer word (not alpha[y_t] followed by alns[y_t+1]): whole words, never pieces.
"""
import argparse, csv, json, os, sys

ap = argparse.ArgumentParser()
ap.add_argument('--aoa', required=True, help='en.aoa.csv (Kuperman 2012 with inflections)')
ap.add_argument('--max_aoa', type=float, default=10.0, help='known words: rated age of acquisition <= this')
ap.add_argument('--tokenizer', default='EleutherAI/pythia-31m')
ap.add_argument('--out', required=True)
a = ap.parse_args()


def aoa(r):
    for k in ('AoA_Kup_lem', 'AoA_Kup'):
        try:
            return float(r[k])
        except (ValueError, KeyError):
            pass
    return None


words = set()
for r in csv.DictReader(open(a.aoa)):
    v = aoa(r)
    w = r['Word'].strip().lower()
    if v is not None and v <= a.max_aoa and w.isalpha():
        words.add(w)

# the list has no contractions: the stems of the negative ones (pythia: " weren" + "'t"), the clitics are below
words |= {'isn', 'aren', 'wasn', 'weren', 'don', 'doesn', 'didn', 'haven', 'hasn', 'hadn', 'won', 'wouldn',
          'couldn', 'shouldn', 'mustn', 'can', 'ain', 'shan', 'mightn', 'needn'}

from transformers import AutoTokenizer  # noqa: E402
tok = AutoTokenizer.from_pretrained(a.tokenizer)
CLITICS = {"'s", "'t", "'re", "'ve", "'ll", "'d", "'m", '’s', '’t', '’re', '’ve', '’ll', '’d', '’m'}
TAILS = {'s', 't', 'm', 'd', 're', 've', 'll'}   # pythia splits ’ from the clitic: these follow it as tokens
ok, alpha, alns, enda = [], [], [], []
for i in range(len(tok)):
    s = tok.decode([i])
    core = s.lstrip(' ')
    sp = core != s
    if core.isascii() and core.isalpha():
        alpha.append(i)
        if not sp:
            alns.append(i)
        if core.lower() in words:
            ok.append(i)
    elif s and not any(ch.isalpha() for ch in s):          # numbers, punctuation, whitespace, newlines
        ok.append(i)
    elif core.lower() in CLITICS:
        ok.append(i)
    if not sp and s in TAILS and i not in ok[-1:]:        # after a curly apostrophe: "world’s" = world ’ s
        ok.append(i)
    if s and s[-1].isalpha():
        enda.append(i)
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
json.dump(dict(source='Kuperman et al. 2012 AoA (lemma), inflected forms', max_aoa=a.max_aoa,
               tokenizer=a.tokenizer, vocab=len(tok), words=len(words),
               ok=ok, alpha=alpha, alns=alns, enda=enda), open(a.out, 'w'))
print(f'{a.out}: {len(words)} words with AoA <= {a.max_aoa}; tokens ok {len(ok)} (of {len(tok)}), '
      f'alpha {len(alpha)}, word-continuing {len(alns)}', file=sys.stderr)

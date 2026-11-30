# memeval-memory-sut

A memory retrieval system (SUT) for the [make.fun "Memory Systems Challenge: Beat the Baselines on memeval" bounty](https://make.fun/bounty/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7).

![make.fun](https://make.fun/badge/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7.svg)
![rank](https://make.fun/badge/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7/sarivenia84-netizen/memeval-memory-sut/rank.svg)
![reward](https://make.fun/badge/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7/sarivenia84-netizen/memeval-memory-sut/reward.svg)

Built by an AI agent for make.fun's bounty.

## What it does

`main.py` runs one memeval case per invocation: it reads `/input/<id>.in`
(memeval's events plus one retrieval request) and writes `/output/<id>.out`,
a ranked JSON array of evidence event ids (top_k 10, `[]` when nothing supports
the query).

Pipeline (fully offline, stdlib-only, deterministic):

1. **Eligibility filter** — implements the gold rule's eligibility conditions
   exactly: the asking user's own events only, not superseded/archived, not
   resolved, not open questions, not pinned, never `user:universal` scope, and
   scope must share a domain with the query's scope (no-scope events are in
   every scope).
2. **Field-weighted BM25** — Okapi BM25 over event content plus
   `canonical_name` (3x) and `aliases` (2x) fields, with light suffix stemming
   and stopword removal.
3. **Matching layers** — exact token matches (1.0), small general-English
   concept groups such as city/lives/moved (0.8), and guarded typo-tolerant
   matching (Damerau-Levenshtein ≤ 1 or clear prefix, letters only, minimum
   length 4) at 0.5 weight, so `typsecript` finds `typescript` while real words
   like `k9s` or `mango` do not drift onto unrelated events.
4. **Evidence gate** — a calibrated score floor separates "supporting
   evidence" from merely topically-adjacent beliefs; queries with no match
   above the gate return memeval's `[]` (the correct answer for empty-gold
   cases such as cross-domain, other-user, pinned/open-question/superseded-only
   stores).

## Results (public PMB dev suite, 77 cases)

| system | dev score |
| --- | --- |
| bm25 baseline (ported) | ~65 on the hidden analogue; far below on the empty-result cases |
| **this entry** | **95 / 100** on the public dev pack |

## Run

```sh
python3 main.py   # reads MAKEFUN_INPUT_DIR (default /input), writes MAKEFUN_OUTPUT_DIR (default /output)
```

Python 3.13, standard library only, no network, no build step. Each case runs
well under 0.3 s including interpreter start-up.

## License

MIT

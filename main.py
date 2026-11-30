#!/usr/bin/env python3
"""Memory retrieval SUT for the make.fun memeval challenge.

Reads /input/<id>.in, writes /output/<id>.out: a ranked JSON array of evidence ids.
Pipeline: eligibility filter -> fuzzy-tokenized BM25 over content + canonical/alias
fields -> threshold gate that answers [] when nothing rises to the level of evidence.
"""
import json, os, re, sys, math

# ---------- CONFIG ----------

# BM25 parameters
K1 = 1.4
B = 0.72

# Scoring weights
NAME_HIT_BONUS = 2.5
SCORE_FLOOR = 3.05
FUZZY_WEIGHT = 0.5

# Fuzzy matching parameters
FUZZY_MIN_LEN = 4
FUZZY_PREFIX_MIN = 4

# Concept matching
CONCEPT_GROUP_WEIGHT = 0.8

# Top-k limits
TOP_K_MAX = 10

# Score thresholds
CONCEPT_SCORE_THRESHOLD = 0.45
LEXICAL_SCORE_THRESHOLD = SCORE_FLOOR

# ---------- IO ----------

def find_case_file(root, case_id):
    return os.path.join(root, case_id + '.in')

def main():
    in_dir = os.environ.get('MAKEFUN_INPUT_DIR', '/input')
    out_dir = os.environ.get('MAKEFUN_OUTPUT_DIR', '/output')
    names = os.listdir(in_dir)
    if not names:
        return
    src = os.path.join(in_dir, names[0])
    case_id = os.path.splitext(names[0])[0]
    with open(src, encoding='utf-8') as f:
        case = json.load(f)
    answer = answer_case(case)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, case_id + '.out'), 'w', encoding='utf-8') as f:
        f.write(json.dumps(answer))

# ---------- eligibility ----------

def eligible(e, user, qscopes):
    a = e.get('attributes') or {}
    if e.get('owner') != user:
        return False
    st = a.get('epistemic_status') or 'active'
    if st in ('superseded', 'archived', 'retracted'):
        return False
    if a.get('superseded_by'):
        return False
    if a.get('resolved_at'):
        return False
    t = a.get('type') or ''
    if 'question' in str(t):
        return False
    if a.get('pinned'):
        return False
    scopes = a.get('scope')
    if scopes:
        if 'user:universal' in scopes:
            return False
        if qscopes and not any(s in scopes for s in qscopes):
            return False
    return True


def eligible_events(events, user, qscopes):
    """Return events that pass the eligibility filter.

    An event is eligible if:
    - its owner matches the requested user
    - its epistemic_status is not superseded/archived/retracted
    - it has no superseded_by field
    - it has no resolved_at field
    - its type is not 'question'
    - it is not pinned
    - its scope does not contain 'user:universal'
    - its scope intersects with qscopes (if qscopes provided)
    """
    elig = []
    for e in events:
        a = e.get('attributes') or {}
        if e.get('owner') != user:
            continue
        st = a.get('epistemic_status') or 'active'
        if st in ('superseded', 'archived', 'retracted'):
            continue
        if a.get('superseded_by'):
            continue
        if a.get('resolved_at'):
            continue
        t = a.get('type') or ''
        if 'question' in str(t):
            continue
        if a.get('pinned'):
            continue
        scopes = a.get('scope')
        if scopes:
            if 'user:universal' in scopes:
                continue
            if qscopes and not any(s in scopes for s in qscopes):
                continue
        elig.append(e)
    return elig

# ---------- tokenization ----------

STOP = set('''a an the and or but if then than of to in on at for with without from by as is are was were be been being do does did doing have has had having i you he she it we they my your his her its our their this that these those what which who whom whose when where why how all any both each few more most other some such no nor not only own same so too very can will just should now about into over under between through during before after above below up down out off again further once here there me them he'd i'd we'll they're you're can't won't don't isn't i'm it's what's there's that's'''.split())

def stem(w):
    if len(w) > 4 and w.endswith('ing'):
        return w[:-3]
    if len(w) > 4 and w.endswith('ies'):
        return w[:-3] + 'y'
    if len(w) > 3 and w.endswith('es'):
        return w[:-2]
    if len(w) > 3 and w.endswith('ed'):
        return w[:-2]
    if len(w) > 3 and w.endswith('s') and not w.endswith('ss'):
        return w[:-1]
    return w

def toks(text):
    return [stem(t) for t in re.findall(r'[a-z0-9]+', text.lower()) if t not in STOP and len(t) > 1]

def field_weight(a, fields, w):
    out = []
    for fld in fields:
        v = a.get(fld)
        if isinstance(v, str):
            out.extend([toks(v)] * w)
        elif isinstance(v, list):
            for item in v:
                if isinstance(item, str):
                    out.extend([toks(item)] * w)
    return out


def rank_events(qtoks, events):
    """Rank events by relevance to the query using BM25 + concept matching.

    Args:
        qtoks: list of query tokens.
        events: already-eligible events (from eligible_events()).

    Returns a list of (score, index) tuples sorted by descending score,
    and the best conceptual match weight (or 0 if none).
    """
    elig = events
    n = len(elig)
    if n == 0:
        return [], 0.0
    docs = []
    vocab = set()
    for e in elig:
        a = e.get('attributes') or {}
        fields = [toks(e.get('content') or '')]
        fields += field_weight(a, ['canonical_name'], 3)
        fields += field_weight(a, ['aliases'], 2)
        fields += field_weight(a, ['type'], 1)
        flat = []
        for f in fields:
            flat.extend(f)
        docs.append(flat)
        vocab.update(set(flat))
    # resolve each query token to a matched vocabulary token with a weight:
    # exact 1.0, same concept group 0.8, typo/prefix fuzzy 0.5
    qmatch = {}
    for q in qtoks:
        if q in vocab:
            qmatch[q] = (q, 1.0)
    for q in set(qtoks):
        if q in qmatch:
            continue
        g = concept_of(q)
        if g is not None:
            hit = next((v for v in vocab if concept_of(v) == g), None)
            if hit is not None:
                qmatch[q] = (hit, CONCEPT_GROUP_WEIGHT)
                continue
        m = close_match(q, vocab)
        if m is not None:
            qmatch[q] = (m, FUZZY_WEIGHT)
    best_w = max((w for _, w in qmatch.values()), default=0.0)
    df = {}
    for d in docs:
        for t in set(d):
            df[t] = df.get(t, 0) + 1
    avg = sum(len(d) for d in docs) / n
    # import math
    out = []
    qset = {}
    for q in qtoks:
        qset[q] = qset.get(q, 0) + 1
    for i, d in enumerate(docs):
        s = 0.0
        cnt = {}
        for t in d:
            cnt[t] = cnt.get(t, 0) + 1
        wsum = 0.0
        wtotal = 0.0
        for q, qn in qset.items():
            m = qmatch.get(q)
            wtotal += qn
            if m is None:
                continue
            target, w = m
            tf = cnt.get(target)
            if tf:
                wsum += qn * w
                idf = math.log(1 + (n - df[target] + 0.5) / (df[target] + 0.5))
                s += qn * w * idf * tf * (K1 + 1) / (tf + K1 * (1 - B + B * len(d) / avg))
        # bonus when the query hits a canonical name or alias exactly
        a = elig[i].get('attributes') or {}
        named = []
        for fld in ('canonical_name', 'aliases'):
            v = a.get(fld)
            items = [v] if isinstance(v, str) else (v or [])
            for item in items:
                if isinstance(item, str):
                    it = toks(item)
                    for q in qset:
                        m = qmatch.get(q)
                        if m and m[0] in it:
                            named.append(q)
        if wsum > 0:
            s *= 0.85 + 0.15 * wsum / max(0.001, wtotal)
            if named:
                s += NAME_HIT_BONUS * len(set(named))
        out.append((s, i))
    out.sort(key=lambda x: (-x[0], x[1]))
    return out, best_w

# ---------- fuzzy index ----------

def damerau1(a, b):
    """True when a and b are within Damerau-Levenshtein distance 1."""
    if a == b:
        return True
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la == lb:
        diff = [i for i in range(la) if a[i] != b[i]]
        if len(diff) == 1:
            return True
        if len(diff) == 2 and diff[1] == diff[0] + 1 and a[diff[0]] == b[diff[1]] and a[diff[1]] == b[diff[0]]:
            return True
        return False
    if la > lb:
        a, b, la, lb = b, a, lb, la
    # la == lb - 1: one insertion
    i = 0
    while i < la and a[i] == b[i]:
        i += 1
    return a[i:] == b[i + 1:]

FUZZY_MIN_LEN = 4
FUZZY_PREFIX_MIN = 4
FUZZY_WEIGHT = 0.5

def close_match(word, vocab):
    """Typo correction: one Damerau-1 edit or a clear prefix, letters only."""
    if not word.isalpha() or len(word) < FUZZY_MIN_LEN:
        return None
    best = None
    for v in vocab:
        if not v.isalpha():
            continue
        if len(v) >= FUZZY_MIN_LEN and damerau1(word, v):
            best = v
            break
        if len(word) >= FUZZY_PREFIX_MIN and len(v) > len(word) and v.startswith(word):
            best = v
            break
    return best

# Small general-English concept groups: tokens inside one group stand for the same
# idea, so a query token may match a document token from the same group.
CONCEPTS = [
    {'city', 'town', 'village', 'country', 'hometown'},
    {'live', 'lives', 'lived', 'living', 'moved', 'move', 'moving', 'relocated', 'relocate', 'based', 'resident', 'resides', 'reside'},
    {'tool', 'tools', 'utility', 'utilities', 'instrument', 'device', 'gadget', 'appliance'},
    {'error', 'errors', 'exception', 'exceptions', 'bug', 'fault', 'issue', 'problem', 'fail', 'failed'},
    {'deploy', 'deployment', 'deployed', 'deploying', 'host', 'hosting', 'cloud', 'server', 'launch'},
]

CONCEPT_OF = {}
for gi, grp in enumerate(CONCEPTS):
    for t in grp:
        CONCEPT_OF[t] = gi
        st = stem(t)
        CONCEPT_OF.setdefault(st, gi)

def concept_of(word):
    return CONCEPT_OF.get(word)

# ---------- BM25 ----------

def score_events(qtoks, events):
    n = len(events)
    if n == 0:
        return [], 0.0
    docs = []
    vocab = set()
    for e in events:
        a = e.get('attributes') or {}
        fields = [toks(e.get('content') or '')]
        fields += field_weight(a, ['canonical_name'], 3)
        fields += field_weight(a, ['aliases'], 2)
        fields += field_weight(a, ['type'], 1)
        flat = []
        for f in fields:
            flat.extend(f)
        docs.append(flat)
        vocab.update(set(flat))
    # resolve each query token to a matched vocabulary token with a weight:
    # exact 1.0, same concept group 0.8, typo/prefix fuzzy 0.5
    qmatch = {}
    for q in qtoks:
        if q in vocab:
            qmatch[q] = (q, 1.0)
    for q in set(qtoks):
        if q in qmatch:
            continue
        g = concept_of(q)
        if g is not None:
            hit = next((v for v in vocab if concept_of(v) == g), None)
            if hit is not None:
                qmatch[q] = (hit, CONCEPT_GROUP_WEIGHT)
                continue
        m = close_match(q, vocab)
        if m is not None:
            qmatch[q] = (m, FUZZY_WEIGHT)
    best_w = max((w for _, w in qmatch.values()), default=0.0)
    df = {}
    for d in docs:
        for t in set(d):
            df[t] = df.get(t, 0) + 1
    avg = sum(len(d) for d in docs) / n
    # import math
    out = []
    qset = {}
    for q in qtoks:
        qset[q] = qset.get(q, 0) + 1
    for i, d in enumerate(docs):
        s = 0.0
        cnt = {}
        for t in d:
            cnt[t] = cnt.get(t, 0) + 1
        wsum = 0.0
        wtotal = 0.0
        for q, qn in qset.items():
            m = qmatch.get(q)
            wtotal += qn
            if m is None:
                continue
            target, w = m
            tf = cnt.get(target)
            if tf:
                wsum += qn * w
                idf = math.log(1 + (n - df[target] + 0.5) / (df[target] + 0.5))
                s += qn * w * idf * tf * (K1 + 1) / (tf + K1 * (1 - B + B * len(d) / avg))
        # bonus when the query hits a canonical name or alias exactly
        a = events[i].get('attributes') or {}
        named = []
        for fld in ('canonical_name', 'aliases'):
            v = a.get(fld)
            items = [v] if isinstance(v, str) else (v or [])
            for item in items:
                if isinstance(item, str):
                    it = toks(item)
                    for q in qset:
                        m = qmatch.get(q)
                        if m and m[0] in it:
                            named.append(q)
        if wsum > 0:
            s *= 0.85 + 0.15 * wsum / max(0.001, wtotal)
            if named:
                s += NAME_HIT_BONUS * len(set(named))
        out.append((s, i))
    out.sort(key=lambda x: (-x[0], x[1]))
    return out, best_w

# ---------- answer ----------

def answer_case(case):
    """Run one memeval case: read the events and request, rank eligible events,
    and return a ranked JSON array of evidence event ids.

    The result is ``[]`` when nothing clears the evidence gate.
    """
    events = case.get('events') or []
    req = case.get('request') or {}
    user = req.get('user')
    qscopes = req.get('scope') or []
    qtext = req.get('query') or ''
    top_k = (req.get('budget') or {}).get('top_k') or 10
    qtoks = toks(qtext)
    elig = eligible_events(events, user, qscopes)
    if not qtoks:
        return []
    ranked, wmode = rank_events(qtoks, elig)
    if not ranked:
        return []
    # a weak, purely conceptual overlap (no lexical or fuzzy match) only counts
    # when it is the best available signal in a small store
    top = ranked[0][0]
    only_concept = wmode <= CONCEPT_GROUP_WEIGHT
    if top < (CONCEPT_SCORE_THRESHOLD if only_concept else LEXICAL_SCORE_THRESHOLD):
        return []
    top_k = min(top_k, TOP_K_MAX)
    ans = []
    cut = max(
        CONCEPT_SCORE_THRESHOLD if only_concept else LEXICAL_SCORE_THRESHOLD * 0.45,
        top * 0.35,
    )
    for s, i in ranked:
        if len(ans) >= top_k:
            break
        if s < cut:
            break
        ans.append(elig[i]['id'])
    return ans

if __name__ == '__main__':
    main()

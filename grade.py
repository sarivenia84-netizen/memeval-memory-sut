#!/usr/bin/env python3
"""Local dev grader: runs main.py on each dev case and reports the pack score."""
import json, glob, os, subprocess, sys, time

K = os.environ.get('KIT', '/root/mem-kit/u-keen-tapir-59-memory-systems-challenge-beat-the-3eae6ed7-kit')
REF = os.path.join(K, 'examples/reference')
IN = os.path.join(K, 'examples/input')
MAN = json.load(open(os.path.join(REF, 'manifest.json')))

only = sys.argv[1:] if len(sys.argv) > 1 else None
total = 0; passed = 0
fails = []
for c in MAN['cases']:
    cid = c['id']
    if only and cid not in only: continue
    inp = os.path.join(IN, cid + '.in')
    outd = '/tmp/memout/' + cid
    os.makedirs(outd, exist_ok=True)
    t0 = time.time()
    env = dict(os.environ, MAKEFUN_INPUT_DIR=IN, MAKEFUN_OUTPUT_DIR=outd)
    # our program reads /input/<id>.in; emulate with a per-case dir
    idir = '/tmp/memin/' + cid
    os.makedirs(idir, exist_ok=True)
    import shutil
    shutil.copy(inp, os.path.join(idir, cid + '.in'))
    env['MAKEFUN_INPUT_DIR'] = idir
    r = subprocess.run(['python3', '/root/memeval/main.py'], env=env, capture_output=True, timeout=10)
    dt = (time.time() - t0) * 1000
    outf = os.path.join(outd, cid + '.out')
    ok = False; detail = ''
    try:
        got = json.load(open(outf))
        exp = json.load(open(os.path.join(REF, cid + '.out')))
        gold = set(exp)
        if len(got) <= 10 and len(set(got)) == len(got) and all(g in {e['id'] for e in json.load(open(inp))['events']} for g in got):
            if gold:
                ok = bool(gold & set(got)); detail = 'no hit' if not ok else 'HIT'
            else:
                ok = got == []; detail = 'nonempty on empty' if not ok else 'EMPTY-OK'
        else:
            detail = 'invalid output'
    except FileNotFoundError:
        detail = 'no output; stderr: ' + r.stderr.decode()[:300]
    except Exception as e:
        detail = 'err ' + str(e)[:200]
    if ok: total += c['points']; passed += 1
    else: fails.append((cid, c['points'], detail))
print(f'passed {passed}/{len(MAN["cases"])}  score {total}/{sum(c["points"] for c in MAN["cases"])}')
for cid, p, d in fails:
    print(f'FAIL {cid} ({p}p): {d}')
if fails:
    print('slowest:', end=' ')

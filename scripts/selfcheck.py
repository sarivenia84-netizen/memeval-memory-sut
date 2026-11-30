#!/usr/bin/env python3
"""Smoke test: run main.answer_case over .in files passed as argv and print JSON answer."""
import json, sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + '/../')
from main import answer_case

def main():
    if len(sys.argv) < 2:
        print("Usage: python scripts/selfcheck.py <file.in> [file2.in ...]", file=sys.stderr)
        sys.exit(1)
    for path in sys.argv[1:]:
        if not os.path.isfile(path):
            print(f"Skipping: {path} not found", file=sys.stderr)
            continue
        with open(path, encoding='utf-8') as f:
            case = json.load(f)
        ans = answer_case(case)
        base = os.path.basename(path)
        print(json.dumps({base: ans}))

if __name__ == '__main__':
    main()
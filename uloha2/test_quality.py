#!/usr/bin/env python3
"""Otestuje kvalitu odpovědí pomocí testovacích dotazů z tests/test_questions.json.

Spuštění (při běžícím serveru):
    python test_quality.py
    python test_quality.py --url http://localhost:8000
"""

import argparse
import json
import sys
import urllib.error
import urllib.request

QUESTIONS_FILE = "tests/test_questions.json"


def main():
    parser = argparse.ArgumentParser(description="Test kvality RAG odpovědí")
    parser.add_argument("--url", default="http://localhost:8000", help="URL serveru")
    args = parser.parse_args()

    with open(QUESTIONS_FILE) as f:
        questions = json.load(f)

    passed = 0
    failed = 0

    for i, q in enumerate(questions, 1):
        print(f"\n{'='*60}")
        print(f"[{i}/{len(questions)}] {q['question']}")
        print(f"{'='*60}")

        data = json.dumps({"question": q["question"]}).encode()
        req = urllib.request.Request(
            f"{args.url}/api/ask",
            data=data,
            headers={"Content-Type": "application/json"},
        )

        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                result = json.loads(resp.read())
        except urllib.error.URLError as e:
            print(f"  CHYBA: {e}")
            failed += 1
            continue

        answer = result["answer"]
        sources = result.get("sources", [])
        duration = result.get("duration_ms", 0)
        source_filenames = [s["filename"] for s in sources]

        print(f"\n  Odpoved: {answer[:200]}{'...' if len(answer) > 200 else ''}")
        print(f"  Zdroje:  {', '.join(source_filenames)}")
        print(f"  Cas:     {duration/1000:.1f}s")

        # Kontrola zdroje (jediny spolehlivy test — LLM odpovedi jsou nedeterministicke)
        expected_src = q.get("expected_source", "")
        src_ok = expected_src in source_filenames
        print(
            f"\n  Ocekavany zdroj: {expected_src} -> {'OK' if src_ok else 'NENALEZEN'}"
        )

        # Klicova slova (informativni — LLM muze pouzit jina slova)
        keywords = q.get("expected_keywords", [])
        answer_lower = answer.lower()
        found = [kw for kw in keywords if kw.lower() in answer_lower]
        missing = [kw for kw in keywords if kw.lower() not in answer_lower]
        print(f"  Klicova slova:   nalezeno {len(found)}/{len(keywords)}", end="")
        if missing:
            print(f" (chybi: {', '.join(missing)})", end="")
        print()

        if src_ok:
            print("\n  -> PASS")
            passed += 1
        else:
            print("\n  -> FAIL")
            failed += 1

    print(f"\n{'='*60}")
    print(f"VYSLEDEK: {passed} PASS / {failed} FAIL z {len(questions)} dotazu")
    print(f"{'='*60}")

    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()

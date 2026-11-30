#!/usr/bin/env python3
"""Send Chinese prompts to a running AFD DeepSeek-V4-Flash deployment.

The acceptance case ships fixed arithmetic prompts, which say nothing about
whether the tokenizer emits Chinese characters correctly. This probe asks the
deployment questions whose expected answers are exact strings, so a tokenizer
or detokenizer defect shows up as visible mojibake rather than as a plausible
sentence.

Usage: chinese_probe.py --port 19280 --out result.json
"""
import argparse
import json
import sys

import httpx

# Each item states an answer that is checkable by substring. A corrupted
# tokenizer usually produces replacement characters, boxes, or pinyin instead
# of the expected characters, so the check is deliberately literal.
CASES = [
    {
        "id": "numeric",
        "prompt": "请用中文回答：三加五等于多少？只回答数字。",
        "expect_any": ["8", "八"],
        "kind": "digits",
    },
    {
        "id": "city",
        "prompt": "请用一句中文回答：中国的首都是哪座城市？",
        "expect_any": ["北京"],
        "kind": "chinese",
    },
    {
        "id": "poem",
        "prompt": "请默写李白的《静夜思》全诗，只输出诗句。",
        "expect_any": ["床前明月光", "疑是地上霜", "举头望明月", "低头思故乡"],
        "kind": "chinese",
    },
    {
        "id": "selfintro",
        "prompt": "请用中文自我介绍一句话，说明你是什么模型。",
        "expect_any": [],
        "kind": "chinese",
    },
    {
        "id": "code",
        "prompt": "用 Python 写一个函数，返回两个整数之和。只输出代码。",
        "expect_any": ["def", "return"],
        "kind": "ascii",
    },
    {
        "id": "mixed",
        "prompt": "请回答：NPU 的中文全称是什么？",
        "expect_any": ["神经网络", "处理器"],
        "kind": "chinese",
    },
    {
        "id": "reasoning",
        "prompt": (
            "小明有 10 个苹果，给了小红 3 个，又买了 5 个，"
            "最后还剩几个？请用中文简短说明并给出数字。"
        ),
        "expect_any": ["12", "十二"],
        "kind": "chinese",
    },
]

REPLACEMENT_MARKERS = ("\ufffd", "\u25a1", "\u25af")


def ask(client: httpx.Client, model: str, prompt: str, max_tokens: int) -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": False,
        # The acceptance case sends this, so a reasoning model answers directly
        # instead of spending the token budget inside a thinking block. Omitting
        # it here would make the probe measure the reasoning wrapper rather than
        # the Chinese output.
        "chat_template_kwargs": {"thinking": False},
    }
    response = client.post("/v1/chat/completions", json=payload)
    response.raise_for_status()
    body = response.json()
    choice = body["choices"][0]
    content = choice["message"].get("content") or ""
    return {
        "content": content,
        "finish_reason": choice.get("finish_reason"),
        "usage": body.get("usage"),
    }


def classify(text: str) -> dict:
    """Describe what kind of text came back, so mojibake is measurable."""
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    ascii_letters = sum(1 for ch in text if ch.isascii() and ch.isalpha())
    replacements = sum(text.count(marker) for marker in REPLACEMENT_MARKERS)
    return {
        "chars": len(text),
        "cjk": cjk,
        "ascii_letters": ascii_letters,
        "replacement_chars": replacements,
        "has_cjk": cjk > 0,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--model", default="dsv4-flash-attention")
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--timeout", type=float, default=180.0)
    options = parser.parse_args()

    base = f"http://{options.host}:{options.port}"
    records = []
    failures = []

    with httpx.Client(base_url=base, timeout=options.timeout) as client:
        served = [m["id"] for m in client.get("/v1/models").json()["data"]]
        print(f"served models: {served}")
        if options.model not in served:
            print(f"ERROR: {options.model} not served", file=sys.stderr)
            return 2

        for case in CASES:
            print(f"\n=== {case['id']} ===")
            print(f"prompt: {case['prompt']}")
            try:
                reply = ask(client, options.model, case["prompt"], options.max_tokens)
            except Exception as exc:  # noqa: BLE001 - report and continue
                print(f"  request failed: {exc}")
                records.append({**case, "error": str(exc)})
                failures.append(f"{case['id']}: request failed")
                continue

            content = reply["content"]
            stats = classify(content)
            matched = [needle for needle in case["expect_any"] if needle in content]

            if case["expect_any"]:
                ok = bool(matched)
            else:
                # No literal answer to match: require real Chinese and no
                # replacement characters, which is the property under test.
                ok = stats["has_cjk"] and stats["replacement_chars"] == 0

            if stats["replacement_chars"]:
                ok = False

            print(f"  answer: {content!r}")
            print(f"  stats : {stats}")
            print(f"  expect: {case['expect_any'] or '(cjk, no replacement chars)'}")
            print(f"  verdict: {'PASS' if ok else 'FAIL'}")
            if not ok:
                failures.append(f"{case['id']}: {content[:80]!r}")

            records.append(
                {
                    "id": case["id"],
                    "kind": case["kind"],
                    "prompt": case["prompt"],
                    "content": content,
                    "expect_any": case["expect_any"],
                    "matched": matched,
                    "stats": stats,
                    "finish_reason": reply["finish_reason"],
                    "usage": reply["usage"],
                    "passed": ok,
                }
            )

    passed = sum(1 for record in records if record.get("passed"))
    summary = {
        "total": len(records),
        "passed": passed,
        "failed": len(records) - passed,
        "failures": failures,
        "records": records,
    }
    with open(options.out, "w") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)

    print(f"\n=== summary: {passed}/{len(records)} passed ===")
    for item in failures:
        print(f"  FAIL {item}")
    return 0 if passed == len(records) else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Rewrite the extracted test copy so the case asks Chinese questions.

Prompts and the answer check are edited by line number: the surrounding
code is unchanged, so the concurrent batch, the overlap requirement and the
response validation still apply, and only the question and its expected
answer change."""
import sys
from pathlib import Path

root = Path(sys.argv[1])
target = root / "tests/e2e/models/deepseek_v4_flash/completions.py"
lines = target.read_text().splitlines()

PROMPTS = [
    ("\u8bf7\u7528\u4e2d\u6587\u56de\u7b54\uff1a\u4e09\u52a0\u4e94\u7b49\u4e8e\u591a\u5c11\uff1f\u53ea\u56de\u7b54\u6570\u5b57\u3002", ["8", "\u516b"]),
    ("\u8bf7\u7528\u4e00\u53e5\u4e2d\u6587\u56de\u7b54\uff1a\u4e2d\u56fd\u7684\u9996\u90fd\u662f\u54ea\u5ea7\u57ce\u5e02\uff1f", ["\u5317\u4eac"]),
    ("\u8bf7\u9ed8\u5199\u674e\u767d\u7684\u9759\u591c\u601d\u5168\u8bd7\uff0c\u53ea\u8f93\u51fa\u8bd7\u53e5\u3002", ["\u5e8a\u524d\u660e\u6708\u5149", "\u4e3e\u5934\u671b\u660e\u6708"]),
    ("\u8bf7\u56de\u7b54\uff1aNPU \u7684\u4e2d\u6587\u5168\u79f0\u662f\u4ec0\u4e48\uff1f", ["\u795e\u7ecf\u7f51\u7edc", "\u5904\u7406\u5668"]),
    ("\u5c0f\u660e\u6709 10 \u4e2a\u82f9\u679c\uff0c\u7ed9\u4e86\u5c0f\u7ea2 3 \u4e2a\uff0c\u53c8\u4e70\u4e86 5 \u4e2a\uff0c\u6700\u540e\u8fd8\u5269\u51e0\u4e2a\uff1f\u8bf7\u7528\u4e2d\u6587\u7b80\u77ed\u8bf4\u660e\u5e76\u7ed9\u51fa\u6570\u5b57\u3002", ["12", "\u5341\u4e8c"]),
]

def find(predicate, start=0):
    for i in range(start, len(lines)):
        if predicate(lines[i]):
            return i
    raise SystemExit("anchor not found")

# Replace the prompt expression (from `"prompt": (` through its closing `),`).
p0 = find(lambda s: s.strip() == chr(34) + "prompt" + chr(34) + ": (")
p1 = p0
while lines[p1].strip() != "),":
    p1 += 1
lines[p0:p1 + 1] = ['            "prompt": CHINESE_CASES[index % len(CHINESE_CASES)][0],']

# Replace the exact-match answer check with a substring + mojibake check.
c0 = find(lambda s: "expected = first_operand + item[" in s)
c1 = c0
while not lines[c1].strip().startswith(")"):
    c1 += 1
lines[c0:c1 + 1] = [
    '            # Open prose cannot match one exact string; require an expected',
    '            # substring, and reject replacement characters, which mean the',
    '            # tokenizer or detokenizer broke rather than the model.',
    '            needles = CHINESE_CASES[item["index"] % len(CHINESE_CASES)][1]',
    '            content = item["response"]["choices"][0]["message"]["content"].strip()',
    '            if check_answer:',
    '                damaged = any(m in content for m in ("\ufffd", "\u25a1"))',
    '                if damaged or not any(n in content for n in needles):',
    '                    raise RuntimeError(',
    '                        f"wrong answer: wanted one of {needles!r}, got {content!r}"',
    '                    )',
]

# Put the table above evaluate_completions.
d = find(lambda s: s.startswith("def evaluate_completions("))
lines[d:d] = ["CHINESE_CASES = " + repr(PROMPTS), "", ""]

target.write_text(chr(10).join(lines) + chr(10))
print("rewrote prompt and answer check")

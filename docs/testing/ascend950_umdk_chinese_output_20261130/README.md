# Chinese output over the AFD async transport

The end-to-end pass in
[the sibling record](../ascend950_umdk_e2e_pass_20261128/README.md) proved the
ten concurrent requests were served. Its prompts are arithmetic, so they say
nothing about whether hanzi survive the tokenizer, the transport and the
detokenizer. This run asks Chinese questions whose answers are checkable and
records what came back.

## Result

Ten requests, ten correct answers, hanzi intact:

```text
Concurrent completions: 10/10 passed
E2E CASE afd-dsv4-flash-async-cam-dp2tp2-ep4: passed;
  configuration=qualified; acceptance_passed=True
```

| Prompt | Answer | Check |
| --- | --- | --- |
| 三加五等于多少？只回答数字 | `8` | number |
| 中国的首都是哪座城市？ | `中国的首都是北京。` | 北京 |
| 默写李白的静夜思全诗 | `床前明月光，疑是地上霜。举头望明月，低头思故乡。` | all four lines |
| NPU 的中文全称是什么？ | `NPU 的中文全称是**神经网络处理器**（Neural Processing Unit）。` | 神经网络/处理器 |
| 小明有 10 个苹果，给了小红 3 个，又买了 5 个，最后还剩几个？ | `小明原来有10个苹果，给了小红3个，剩下7个；又买了5个，现在有12个。` | 12 |

Requests 6-10 repeat the same five prompts at `temperature=0` and returned
identical text, so the output is stable rather than lucky.

## What was checked

A request that returns HTTP 200 with a plausible sentence can still be
broken. The check requires the expected substring and rejects replacement
characters, which is what a tokenizer or detokenizer fault produces:

```python
damaged = any(m in content for m in ("\ufffd", "\u25a1"))
if damaged or not any(n in content for n in needles):
    raise RuntimeError(f"wrong answer: wanted one of {needles!r}, got {content!r}")
```

The observed answers also confirm, by inspection rather than assertion:

| Property | Evidence |
| --- | --- |
| hanzi round-trip | every answer is readable Chinese, no mojibake |
| full-width punctuation | `，` and `。` appear correctly |
| digits with Chinese | `10个苹果`, `12个` |
| markdown in output | `**神经网络处理器**` kept its markers |
| multiline output | the apple answer returns two sentences |
| multi-step reasoning | 10 - 3 + 5 = 12, with the steps stated |

No tokenizer or detokenizer defect was found.

## How this was run, and why that way

The deployment that works is the one `tests/e2e` drives: it starts the four
Attention ranks and four FFN ranks as one coordinated unit. Three earlier
attempts are worth recording because each failed for an instructive reason.

| Attempt | Failure | Cause |
| --- | --- | --- |
| two `docker exec -d` services | process vanished | `nohup` missing, so the exec reaped it |
| same, with `nohup` | CANN log path missing | container path dropped the `runs/` component |
| same, path fixed | `Cannot verify UMDK MXFP4 ... source` | launcher did not source `artifacts/stack-env.sh` |
| same, all fixed | `hcclCommInitRootInfoConfig ... error 4` | hand-started roles cannot agree on rank order |

The last one is the real lesson: `CAMAsyncAFDConnector` establishes its
transport as part of a coordinated startup, so two independently launched
`vllm serve` processes cannot reproduce it. This run therefore uses the
harness deployment unchanged and rewrites only the two places that decide
what is asked and how the answer is checked.

## Files

```text
e2e.log            both role logs, the harness output and all ten Q/A pairs
completions.json   the ten requests with prompts, answers and timings
run.json           verdict and deployment description
rewrite_chinese.py edits an extracted tests copy; the repository is untouched
run_chinese.sh     wraps the case: extract, rewrite, run
chinese_probe.py   standalone prober, useful once a server is already up
```

`rewrite_chinese.py` works on an extracted copy rather than the checkout so a
probe cannot leave the repository in a modified state. Earlier attempts to
patch from inside pytest failed because the harness launches the runner as a
separate process, where a monkeypatch in the pytest process never applies.

## Reproducing

```bash
export AFD_WORK=/path/to/workspace
bash run_chinese.sh
```

Requires eight free dies. Check first: a die another tenant started seconds
ago already shows in `npu-smi info -t proc-mem` even though the summary table
still reports it idle.

## Scope

This shows Chinese prompts produce correct hanzi through the AFD transport.
It does not measure throughput, long-context behaviour, or accuracy beyond
these five questions.

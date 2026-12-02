# Chinese-output sanity check (supplementary, after the standard acceptance passed)

Service: PR677 stack, launched with the same serve commands recorded in the
passing run's run.json (attention DP2/TP2 on dies 0-3, FFN DP4/EP4 on dies 4-7).
Endpoint: http://127.0.0.1:19280/v1/chat/completions
chat_template_kwargs: {"thinking": false}, temperature 0.0

## Prompt 1
请用中文写一句话介绍杭州西湖。

status 200, finish_reason=stop
杭州西湖，以其“欲把西湖比西子，淡妆浓抹总相宜”的诗意风光，被誉为中国江南水乡的璀璨明珠。
U+FFFD replacement chars: 0
contains CJK: True

## Prompt 2
用中文简单解释一下什么是量子纠缠。

status 200, finish_reason=stop
量子纠缠可以简单理解为：两个粒子之间形成了一种“超距离”的关联，无论它们相隔多远，只要其中一个粒子的状态发生变化，另一个粒子会瞬间“感知”并做出相应的改变。

举个例子：想象有一对“魔法手套”，一只左手的，一只右手的。如果你把左手套放在北京，右手套放在纽约，当你打开北京的盒子发现是左手套时，纽约的盒子里的手套会立刻“知道”自己是右手套，不需要任何信息传递。在量子世界里，这种关联是同时发生的，而且不受距离限制。

需要注意的是，这种“瞬间响应”并不能用来超光速传递信息，因为你在测量之前无法控制粒子会变成什么状态，它只是随机地表现出一种结果，而另一个粒子会与之对应。
U+FFFD replacement chars: 0
contains CJK: True

Verdict: Chinese text is fluent, correctly encoded, and free of replacement
characters. No mojibake in either response.

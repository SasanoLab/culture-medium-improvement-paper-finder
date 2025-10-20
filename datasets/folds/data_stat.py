import numpy as np
import json
import os
import re
import statistics

# サンプルデータ

data = []
with open("all.jsonl", 'r', encoding='utf-8') as f:
    for line in f:
        # 各行をJSON形式としてロード
        d = json.loads(line)
        data.append(d)

stat = {"a":{"num":0, "len":[], "word":{}}, "b":{"num":0, "len":[], "word":{}}, "c":{"num":0, "len":[], "word":{}}, "d":{"num":0, "len":[], "word":{}}}
for d in data:
    sent = d["title"] + d["abstract"]
    sent_list = sent.split(" ")
    stat[d["label"]]["num"] += 1
    stat[d["label"]]["len"].append(len(sent_list))
    for w in sent_list:
        w = re.sub(r"[(),.!?]", "", w.lower())
        if w in ["of", "the", "and", "in", "to", "for", "a", "on", "with", "were", "by", "was", "is", "that", "from", "are", "as", "at", "an", "or"]:
            continue
        if w in stat[d["label"]]["word"]:
            stat[d["label"]]["word"][w] += 1
        else:
            stat[d["label"]]["word"][w] = 1

for l in ["a", "b", "c", "d"]:
    freq_word = sorted(stat[l]["word"].items(), key=lambda x: x[1], reverse=True)[:20]

    print(stat[l]["num"])
    print(statistics.mean(stat[l]["len"]))
    print(statistics.pstdev(stat[l]["len"]))
    print(freq_word)
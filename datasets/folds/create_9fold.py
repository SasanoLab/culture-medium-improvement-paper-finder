import numpy as np
import json
import os
from sklearn.model_selection import StratifiedKFold

# サンプルデータ

data = []
label = []
with open("0/tv.jsonl", 'r', encoding='utf-8') as f:
    for line in f:
        # 各行をJSON形式としてロード
        d = json.loads(line)
        data.append(d)
        label.append(d["label"])

test_data = []
with open("0/test.jsonl", 'r', encoding='utf-8') as f:
    for line in f:
        # 各行をJSON形式としてロード
        d = json.loads(line)
        test_data.append(d)

# StratifiedKFoldを使用
n_splits = 9
skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

# 分割実行
now = 0
for train_idx, test_idx in skf.split(data, label):
    folder_path = "9fold/" + str(now) + "/"
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)
    now += 1

    split_train = []
    for idx in train_idx:
        each_data = data[idx]
        each_data["label"] = label[idx]
        split_train.append(each_data)

    with open(folder_path + 'train.jsonl', mode='w', encoding='utf-8') as f:
        for l in split_train:
            f.writelines(json.dumps(l))
            f.write('\n')

    split_test = []
    for idx in test_idx:
        each_data = data[idx]
        each_data["label"] = label[idx]
        split_test.append(each_data)

    with open(folder_path + 'val.jsonl', mode='w', encoding='utf-8') as f:
        for l in split_test:
            f.writelines(json.dumps(l))
            f.write('\n')

    with open(folder_path + 'test.jsonl', mode='w', encoding='utf-8') as f:
        for l in test_data:
            f.writelines(json.dumps(l))
            f.write('\n')
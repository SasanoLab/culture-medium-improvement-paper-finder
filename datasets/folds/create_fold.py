import numpy as np
import json
import os
from sklearn.model_selection import StratifiedKFold

# サンプルデータ

data = []
label = []
with open("all.jsonl", 'r', encoding='utf-8') as f:
    for line in f:
        # 各行をJSON形式としてロード
        d = json.loads(line)
        data.append(d)
        label.append(d["label"])

# StratifiedKFoldを使用
n_splits = 5

# 分割実行
split = 3
while split < 10:
    now = 0
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True)
    for tv_idx, test_idx in skf.split(data, label):
        folder_path = f"5fold/type{split}/{now}/"
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)
        now += 1

        tv_data = [data[i] for i in tv_idx]
        tv_label = [label[i] for i in tv_idx]

        skf_val = StratifiedKFold(n_splits=n_splits-1, shuffle=True)
        split_train = []
        split_val = []
        split_test = []
        for train_idx, val_idx in skf_val.split(tv_data, tv_label):
            for idx in train_idx:
                each_data = tv_data[idx]
                each_data["label"] = tv_label[idx]
                split_train.append(each_data)
            for idx in val_idx:
                each_data = tv_data[idx]
                each_data["label"] = tv_label[idx]
                split_val.append(each_data)
            break

        for idx in test_idx:
            each_data = data[idx]
            each_data["label"] = label[idx]
            split_test.append(each_data)

        with open(folder_path + 'train.jsonl', mode='w', encoding='utf-8') as f:
            for l in split_train:
                f.writelines(json.dumps(l))
                f.write('\n')

        with open(folder_path + 'val.jsonl', mode='w', encoding='utf-8') as f:
            for l in split_val:
                f.writelines(json.dumps(l))
                f.write('\n')

        with open(folder_path + 'test.jsonl', mode='w', encoding='utf-8') as f:
            for l in split_test:
                f.writelines(json.dumps(l))
                f.write('\n')

    split += 1
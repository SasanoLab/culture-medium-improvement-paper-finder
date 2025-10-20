import json

labels = ['A', 'B', 'C', 'D']
splits = []

for label in labels:
    with open(label + '/text.json') as f:
        d = json.load(f)

    each_num = len(d) // 10
    now = [[] for _ in range(10)]
    fnum = 0
    for idx, key in enumerate(d):
        now[fnum].append({"text": d[key], "label": label.lower()})
        if len(now[fnum]) == each_num and fnum < 9:
            fnum += 1

    splits.append(now)

for fn in range(10):
    with open('../folds/' + str(fn) + '/train_title.jsonl', mode='w', encoding='utf-8') as f:
        fold = []
        for l in range(len(labels)):
            for i in range(8):
                n = (fn + i) % 10
                for d in splits[l][n]:
                    fold.append(d)

        for d in fold:
            f.writelines(json.dumps(d))
            f.write('\n')

    with open('../folds/' + str(fn) + '/val_title.jsonl', mode='w', encoding='utf-8') as f:
        fold = []
        for l in range(len(labels)):
            n = (fn + 8) % 10
            for d in splits[l][n]:
                fold.append(d)

        for d in fold:
            f.writelines(json.dumps(d))
            f.write('\n')

    with open('../folds/' + str(fn) + '/test_title.jsonl', mode='w', encoding='utf-8') as f:
        fold = []
        for l in range(len(labels)):
            n = (fn + 9) % 10
            for d in splits[l][n]:
                fold.append(d)

        for d in fold:
            f.writelines(json.dumps(d))
            f.write('\n')
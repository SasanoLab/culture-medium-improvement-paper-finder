import json

for i in range(10):
    fusion_json = []
    with open(str(i) + '/train.jsonl') as f:
        for l in f.readlines():
            fusion_json.append(json.loads(l))
    with open(str(i) + '/val.jsonl') as f:
        for l in f.readlines():
            fusion_json.append(json.loads(l))

    with open(str(i) + '/tv.jsonl', mode='w', encoding='utf-8') as f:
        for l in fusion_json:
            f.writelines(json.dumps(l))
            f.write('\n')

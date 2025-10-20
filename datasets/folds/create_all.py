import json

all_json = []
with open(str(1) + '/train.jsonl') as f:
    for l in f.readlines():
        all_json.append(json.loads(l))
with open(str(1) + '/val.jsonl') as f:
    for l in f.readlines():
        all_json.append(json.loads(l))
with open(str(1) + '/test.jsonl') as f:
    for l in f.readlines():
        all_json.append(json.loads(l))
all_json.sort(key=lambda x: x['paper_id'])
with open('all.jsonl', mode='w', encoding='utf-8') as f:
    for l in all_json:
        f.writelines(json.dumps(l))
        f.write('\n')

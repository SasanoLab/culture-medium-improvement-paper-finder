import json

gen_json = []
with open('1/all.jsonl') as f:
    for l in f.readlines():
        d = json.loads(l)
        gen_json.append(d)

now = 4950
with open('2/all.jsonl') as f:
    for l in f.readlines():
        d = json.loads(l)
        url = "https://pubmed.ncbi.nlm.nih.gov/" + str(d["pubmed_id"]) + "/"
        newd = {"paper_id":now, "title":d["title"], "abstract":d["abstract"], "url":url}
        gen_json.append(newd)
        now += 1
        if now == 5000:
            break

with open('1/all.jsonl', mode='w', encoding='utf-8') as f:
    for l in gen_json:
        f.writelines(json.dumps(l))
        f.write('\n')
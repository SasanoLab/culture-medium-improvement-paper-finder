import json

gen_json = []
now = 0
with open('output.jsonl') as f:
    for l in f.readlines():
        d = json.loads(l)
        url = "https://pubmed.ncbi.nlm.nih.gov/" + d["pmid"] + "/"
        newd = {"paper_id":now, "title":d["Title"], "abstract":d["Abstract"], "url":url}
        gen_json.append(newd)
        now += 1

with open('1/all.jsonl', mode='w', encoding='utf-8') as f:
    for l in gen_json:
        f.writelines(json.dumps(l))
        f.write('\n')
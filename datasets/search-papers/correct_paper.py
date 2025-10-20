import math
import time

import pandas as pd
import requests
from lxml import etree


# 検索ワード（term）からPMIDをretstart~retmax分まで取得する関数
def eSearch(term, retstart, retmax):
    URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=pubmed&retmode=json"
    option = "&retstart=" + str(retstart) + "&retmax=" + str(retmax) + "&term=" + term
    query = URL + option
    response = requests.get(query)
    response_json = response.json()
    pmids = response_json["esearchresult"]["idlist"]
    return pmids


# PMIDから論文情報を取得する関数
def eSummary(pmids):
    URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?db=pubmed&retmode=json&id="
    queries = [URL + pmid for pmid in pmids]
    responses = {}
    for query in queries:
        response = requests.get(query)
        res_json = response.json()["result"]
        responses.update(res_json)
        time.sleep(1)

    Summaries = [
        {
            "pmid": pmid,
            "Title": responses[pmid]["title"],
            "Author": responses[pmid]["sortfirstauthor"],
            "Journal": responses[pmid]["source"],
            "Pubdate": responses[pmid]["epubdate"],
        }
        for pmid in pmids
    ]
    summary_df = pd.DataFrame(Summaries)
    return summary_df


# PMIDから論文のアブストを取得する関数
def eFetch(pmids):
    URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pubmed&retmode=xml&id="

    queries = [URL + pmid for pmid in pmids]

    responses_abst = {}

    for query in queries:
        response = requests.get(query)
        root = etree.fromstring(response.content)
        pmid = root.find(".//PMID").text  # pmidを抽出
        abst = root.findall(".//AbstractText")
        if abst is None:
            abst_text = ""
        else:
            abst_text = "".join(root.xpath("//Abstract//*/text()"))
        responses_abst[pmid] = abst_text
        time.sleep(1)
        abst_df = pd.DataFrame.from_dict(responses_abst, orient="index")
        abst_df.index.name = "pmid"
        abst_df.columns = ["Abstract"]

    return abst_df


term = "plant+culture+medium"  # 検索ワード
retmax = 5000  # 検索上限数
# まずはeSearchでpmidをすべて取得する。 約1600件近くある
pmids = eSearch(term=term, retstart=0, retmax=retmax)

total_cases = len(pmids)
# 件数が多いので、100分割でデータ収集
retmax_split = math.ceil(total_cases / 100)

df = pd.DataFrame()
for i in range(0, total_cases, retmax_split):
    print(i)
    try:
        pmids_tmp = eSearch(term=term, retstart=i, retmax=retmax_split)
        summary_df = eSummary(pmids_tmp)
        abst_df = eFetch(pmids_tmp)
        df_tmp = pd.merge(summary_df, abst_df, on="pmid")
        df = pd.concat([df, df_tmp])
    except Exception:
        continue

    df = df.dropna(subset=["Title"])
    df = df.dropna(subset=["Abstract"])

    columns_to_save = ["pmid", "Title", "Abstract"]

    # 必要な列だけ抽出
    subset_df = df[columns_to_save]

    # JSONL形式で保存
    subset_df.to_json("output.jsonl", orient="records", lines=True, force_ascii=False)

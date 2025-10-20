from tenacity import retry, stop_after_attempt, wait_fixed
import requests
import pandas as pd
import time
import xml.etree.ElementTree as ET


# APIリクエストをリトライする設定（ネットワークエラーに強くする）
@retry(stop=stop_after_attempt(3), wait=wait_fixed(2))
def _send_request(url, params):
    """リクエストを送信するヘルパー関数"""
    response = requests.get(url, params=params)
    response.raise_for_status()  # エラーがあれば例外を発生させる
    return response

# PubMedで論文を検索し、タイトルやアブストラクトなどの情報を取得する関数
def search_pubmed_optimized(query, max_results=50, api_key=None):
    """
    PubMedで論文を検索し、タイトルやアブストラクトなどの情報を効率的に取得する関数。

    Args:
        query (str): PubMedで検索するキーワード。
        max_results (int): 取得する最大論文数。
        api_key (str, optional): NCBIのAPIキー。

    Returns:
        pd.DataFrame: 論文情報を含むDataFrame。
    """
    base_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"

    # 1. eSearch: キーワードで検索し、PMIDリストを取得する
    esearch_url = base_url + "esearch.fcgi"
    esearch_params = {
        "db": "pubmed",
        "term": query,
        "retmax": max_results,
        "retmode": "json",
        "sort": "relevance",  # 関連度順でソート
    }
    if api_key:
        esearch_params["api_key"] = api_key

    try:
        response = _send_request(esearch_url, esearch_params)
        id_list = response.json()["esearchresult"]["idlist"]
    except requests.exceptions.RequestException as e:
        print(f"PubMed検索中にエラーが発生しました: {e}")
        return pd.DataFrame()
    except (KeyError, IndexError):
        # 検索結果が0件の場合
        print("検索結果が見つかりませんでした。")
        return pd.DataFrame()

    if not id_list:
        return pd.DataFrame()

    all_papers = []
    chunk_size = 200

    for i in range(0, len(id_list), chunk_size):
        id_chunk = id_list[i : i + chunk_size]

        # 2. eFetch: 取得したPMIDリストを使って、詳細情報を一括で取得する
        efetch_url = base_url + "efetch.fcgi"
        efetch_params = {
            "db": "pubmed",
            "id": ",".join(id_chunk),  # PMIDをカンマ区切りで結合し、一度にリクエスト
            "retmode": "xml",
            "rettype": "abstract",
        }
        if api_key:
            efetch_params["api_key"] = api_key
            # APIキーがあればスリープは不要に近いが、念のため短い待機を入れる
            time.sleep(0.1)
        else:
            # APIキーがない場合はルールに従う
            time.sleep(0.4)

        try:
            response = _send_request(efetch_url, efetch_params)
            xml_data = response.content
        except requests.exceptions.RequestException as e:
            print(
                f"論文詳細の取得中にエラーが発生しました(Chunk {i // chunk_size + 1}): {e}"
            )
            continue

        # 3. XMLパース: 取得したXMLデータから必要な情報を抽出する
        # lxmlの代わりに標準ライブラリのxml.etree.ElementTreeを使うことで依存を減らす
        try:
            root = ET.fromstring(xml_data)
            for article in root.findall(".//PubmedArticle"):
                pmid_node = article.find(".//PMID")
                pmid = pmid_node.text if pmid_node is not None else ""

                title_node = article.find(".//ArticleTitle")
                # タイトルが複数のタグに分かれている場合があるので、結合する
                title = "".join(title_node.itertext()) if title_node is not None else ""

                abstract_node = article.find(".//Abstract")
                # アブストラクトも複数のセクションに分かれている場合がある
                abstract_text = ""
                if abstract_node is not None:
                    abstract_parts = []
                    for sec in abstract_node.findall(".//AbstractText"):
                        full_sec_text = "".join(sec.itertext()).strip()
                        if full_sec_text:  # 空でないセクションのみ追加
                            abstract_parts.append(full_sec_text)
                    abstract_text = " ".join(abstract_parts)

                all_papers.append(
                    {
                        "pmid": pmid,
                        "title": title,
                        "abstract": abstract_text if abstract_text else "",
                        "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                    }
                )
        except ET.ParseError as e:
            print(
                f"XMLのパースに失敗しました。このチャンクのデータはスキップされます。Error: {e}"
            )
            continue

    return pd.DataFrame(all_papers)


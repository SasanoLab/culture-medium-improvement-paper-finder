import streamlit as st
import pandas as pd
import torch
import threading
from core.paper_fetcher import search_pubmed_optimized
from core.relevance_model import get_model,start_cleanup_thread
from core.relevance_model import model_configs


if "papers_df" not in st.session_state:
    # PubMedから検索された論文データを保存する
    st.session_state.papers_df = pd.DataFrame()

if "results_df" not in st.session_state:
    # 関連度評価結果を保存する
    st.session_state.results_df = pd.DataFrame()

# 一定時間ごとにGPUメモリを開放するスレッドを開始
start_cleanup_thread()

st.set_page_config(layout="wide")
with st.sidebar:
    # サイドバー

    # PubMedからの論文検索を行うボタン
    st.header("🔍論文を検索")
    pubmed_query = st.text_input("キーワードを入力", value="plant culture medium")
    max_results = st.number_input("最大取得件数", min_value=2, max_value=512, value=128)
    if st.button("PubMedで検索", type="secondary"):
        st.session_state.results_df = pd.DataFrame()
        if not pubmed_query:
            st.error("検索キーワードを入力してください。")
        else:
            with st.spinner("PubMedから論文を取得中..."):
                papers_df = search_pubmed_optimized(pubmed_query, max_results=max_results)
                if papers_df.empty:
                    st.warning("論文が見つかりませんでした。")
                else:
                    st.session_state.papers_df = papers_df
                    st.success(f"{len(papers_df)}件の論文を取得しました。")
    
    # 関連度の評価を行うモデルの選択
    st.header("モデルを選択")
    model_name = st.selectbox("モデルを選択", list(model_configs.keys()), index=0)
    batch_size = st.select_slider("評価バッチサイズ (GPU性能に合わせる)",options=[1, 2, 4, 8, 16, 32, 64],value=32)
    with st.spinner("モデルを読み込み中..."):
        model = get_model(model_name=model_name)

    # 論文の関連度評価を行うボタン
    st.header("論文をランキング")
    if st.button("評価を開始", type="secondary"):
        if st.session_state.papers_df.empty:
            st.warning("PubMedで論文を取得してください。")
        else:
            with st.spinner("論文の関連度を評価中..."):
                dataloader = model.prepare_dataset(st.session_state.papers_df, batch_size=batch_size)
                result = model.predict_loader(dataloader)
                result_df = pd.DataFrame(
                    {
                        "pmid": result["ids"],
                        "score": result["scores"],
                        "pred_labels": result["pred_labels"],
                    }
                )
                # 型を統一してマージ（idがint/str混在しているとマージできない）
                st.session_state.papers_df["pmid"] = st.session_state.papers_df["pmid"].astype(str)
                result_df["pmid"] = result_df["pmid"].astype(str)
                merged_df = st.session_state.papers_df.merge(result_df, on="pmid", how="outer")
                results_df = merged_df.sort_values(by="score", ascending=False).reset_index(drop=True)
                st.session_state.results_df = results_df[["score", "title", "abstract", "url"]]


# メインエリア
st.title("🔬 改変培地関連度チェッカー")
if st.session_state.papers_df.empty and st.session_state.results_df.empty:
    st.info("左のサイドバーからPubMedで論文を検索してください。")

# PubMedから取得した論文がある場合、テーブルで表示
if not st.session_state.papers_df.empty:
    st.header("🔖 取得した論文一覧")
    st.dataframe(
        st.session_state.papers_df,
        width="stretch",
        column_config={"url": st.column_config.LinkColumn()},
    )

# 関連度評価結果がある場合、テーブルで表示
if not st.session_state.results_df.empty:
    st.header("📊 評価結果（関連度スコア順）")
    st.dataframe(
        st.session_state.results_df,
        width="stretch",
        column_config={"url": st.column_config.LinkColumn()},
    )

# モデルを解放するために、明示的にNoneを代入
model = None
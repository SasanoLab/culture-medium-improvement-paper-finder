# 培地改良論文特定モデル
研究報告: [培地改良論文の特定と組成情報の抽出](https://ipsj.ixsq.nii.ac.jp/records/2000990),IPSJ-NL263

## 概要
評価対象の論文のタイトルとアブストラクトを手掛かりとして、培地改良論文が上位にくるようにランキングするモデル。詳細は研究報告（[培地改良論文の特定と組成情報の抽出](https://ipsj.ixsq.nii.ac.jp/records/2000990)）をご覧ください。
1. finetune_all.sh
    - モデルのファインチューニングを行うスクリプト
2. app.py
    - ファインチューニングを行ったモデルで培地改良論文の関連度を評価するStreamlitアプリ
    - `uv run streamlit run app.py`で実行
    - `core/`：Streamlitアプリに関するコード
    
## 環境構築
`uv sync`
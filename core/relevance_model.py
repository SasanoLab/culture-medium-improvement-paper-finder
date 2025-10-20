import time
import threading
import gc
from pathlib import Path
from transformers import AutoTokenizer, PreTrainedModel
from llm_finetune import Model_finetune
from src import utils
from src.models import Model
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import streamlit as st

model_configs = {
    "google/gemma-2-9b": {
        "max_seq_len": 512,
        "lora_r": 32,
    },
    "google/txgemma-9b-predict": {
        "max_seq_len": 512,
        "lora_r": 32,
    },
    # "meta-llama/Llama-3.2-3B": {
    #     "max_seq_len": 512,
    #     "lora_r": 32,
    # },
    # "mistralai/Mistral-7B-v0.3": {
    #     "max_seq_len": 512,
    #     "lora_r": 32,
    # },
    # "Qwen/Qwen2-7B": {
    #     "max_seq_len": 512,
    #     "lora_r": 32,
    # },
}

# @st.cache_resource(ttl="10m")
# @st.cache_resource()
# def load_model(model_name: str, max_seq_len: int = 512, lora_r: int = 32):
#     return Model_eval_for_demo(
#         model_name=model_name, max_seq_len=max_seq_len, lora_r=lora_r
#     )


# モデルのタイムアウト時間（秒）
MODEL_TTL = 3600
# 定期監視の間隔（秒）
CLEANUP_INTERVAL = 600

# モデルキャッシュ
model_cache = {}
# クリーンスレッド開始フラグ（多重起動防止）
cleanup_started = False

def get_model(model_name: str):
    """キャッシュされたモデルを取得、なければロード"""
    now = time.time()
    if model_name in model_cache:
        model_cache[model_name]["last_used"] = now
        return model_cache[model_name]["model"]

    # 無ければロード
    cfg = model_configs[model_name]
    print(f"[INFO] Loading model {model_name} ...")
    model = Model_eval_for_demo(
        model_name=model_name,
        max_seq_len=cfg["max_seq_len"],
        lora_r=cfg["lora_r"],
    )
    model_cache[model_name] = {"model": model, "last_used": now}
    return model

def auto_cleanup():
    """定期的にモデルの使用状況を監視し、TTLを超えたモデルを解放する"""
    while True:
        time.sleep(CLEANUP_INTERVAL)
        now = time.time()
        for name in list(model_cache.keys()):
            last = model_cache[name]["last_used"]
            if now - last > MODEL_TTL:
                print(f"[CLEANUP] Releasing {name} (TTL expired)")
                try:
                    model = model_cache[name]["model"]
                    model.model.to("cpu")
                    del model_cache[name]["model"]
                    del model_cache[name]
                except Exception as e:
                    print(f"[WARN] Failed to delete {name}: {e}")
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

def start_cleanup_thread():
    """クリーンスレッドを開始する（多重起動防止）"""
    global cleanup_started
    if not cleanup_started:
        t = threading.Thread(target=auto_cleanup, daemon=True)
        t.start()
        cleanup_started = True
        print("[INFO] Auto-cleanup thread started.")

class Model_eval_for_demo(Model_finetune):
    def __init__(
        self,
        model_name: str,
        max_seq_len: int = 512,
        lora_r: int = 32,
        with_title: str = "with_title",
    ):
        class Args:
            pass

        self.args = Args()
        self.args.model_name = model_name
        self.args.max_seq_len = max_seq_len
        self.args.lora_r = lora_r
        self.args.gradient_checkpointing = False
        self.args.labels = [0, 1]
        self.args.with_title = with_title
        self.args.batch_size = 32
        self.args.template_type = 2
        self.args.split_num = 0
        self.args.fold_num = 0

        # Tokenizer
        use_fast = "japanese-gpt-neox" not in model_name
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            model_max_length=max_seq_len,
            use_fast=use_fast,
        )
        self.tokenizer.pad_token = self.tokenizer.eos_token

        # モデル
        self.model: PreTrainedModel = Model(
            model_name=model_name,
            num_labels=len(self.args.labels),
            lora_r=self.args.lora_r,
            gradient_checkpointing=self.args.gradient_checkpointing,
        )
        self.model.eval()

        self.sig = nn.Sigmoid()

        # LoRAの重みをロード
        self.output_dir = (
            Path("outputs_all")
            / self.args.model_name.replace("/", "__")
            / self.args.with_title
            / f"{self.args.split_num}"
            / f"{self.args.fold_num}"
        )
        output_best_dir = f"{self.output_dir}/best_state.pth"
        loaded_data = torch.load(output_best_dir, map_location="cpu")
        self.model.load_state_dict(loaded_data)

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
    
    def __del__(self):
        try:
            del self.model
            torch.cuda.empty_cache()
            print(f"[INFO] Model {self.args.model_name} freed from GPU.")
        except Exception:
            pass

    def prepare_dataset(self, df, batch_size=None) -> DataLoader:
        # dataframeを入力にしてdatasetを作成
        dataset = [
            {
                "title": row["title"],
                "abstract": row["abstract"],
                "label": "d",  # 評価用に固定
                "paper_id": int(row["pmid"]) if "pmid" in row else i,
            }
            for i, row in df.iterrows()
        ]
        if batch_size is None:
            batch_size = self.args.batch_size
        return self.create_loader(dataset, batch_size=batch_size, shuffle=False)

    @torch.inference_mode()
    def predict_loader(self, dataloader: DataLoader):
        # 与えたdataloaderで推論を行う
        self.model.eval()
        result = []

        total_batches = len(dataloader)
        # progress_bar = st.progress(
        #     0, text="評価中..."
        # )  # streamlit上にprogress_barを表示
        for i, batch in enumerate(dataloader):
            batch = {
                k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                for k, v in batch.items()
                if k != "labels"
            }

            out = self.model(**batch)

            logits = out.logits.view(-1).float()
            scores = self.sig(logits).cpu().tolist()

            pred_labels = [1 if s > 0.5 else 0 for s in scores]
            ids = batch["ids"].tolist()

            result += [[scores[i], pred_labels[i], ids[i]] for i in range(len(scores))]
        #     progress_bar.progress(
        #         (i + 1) / total_batches,
        #         text=f"推論中... ({i + 1}/{total_batches} バッチ完了)",
        #     )  # progress_barを更新
        # progress_bar.empty()  # progress_barを削除

        result.sort(reverse=True)
        return {
            "scores": [r[0] for r in result],
            "pred_labels": [r[1] for r in result],
            "ids": [r[2] for r in result],
        }
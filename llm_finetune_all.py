#testセットも訓練データにして学習(llm_finetuneとの差分はこれだけ)。論文プールのランキングのみ行いたいときに使用
#生成したモデルと評価値、ランキング結果はoutput_allディレクトリに

import torch
from src.train import Experiment
from src import utils
from pathlib import Path
from transformers import BatchEncoding
from torch.utils.data import DataLoader
import argparse
import os

class Args():
    def __init__(self):
        parser = argparse.ArgumentParser(description="Example script with arguments.")
        parser.add_argument("--model_name", type=str, default="rinna/japanese-gpt-neox-3.6b", help="Model name to use.")
        parser.add_argument("--with_title", type=str, default="with_title", help="Model name to use.")
        parser.add_argument("--dataset_dir_gen", type=Path, default=Path("./datasets/folds/5fold"), help="Path to the dataset directory.")
        parser.add_argument("--batch_size", type=int, default=32, help="Batch size for training.")
        parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs.")
        parser.add_argument("--num_warmup_epochs", type=int, default=1, help="Number of warmup epochs.")
        parser.add_argument("--template_type", type=int, default=2, help="Template type for training.")
        parser.add_argument("--lr", type=float, default=5e-4, help="Learning rate.")
        parser.add_argument("--lora_r", type=int, default=32, help="LoRA rank parameter.")
        parser.add_argument("--weight_decay", type=float, default=0.01, help="Weight decay.")
        parser.add_argument("--max_seq_len", type=int, default=512, help="Maximum sequence length.")
        parser.add_argument("--gradient_checkpointing", type=bool, default=True, help="Use gradient checkpointing.")
        parser.add_argument("--seed", type=int, default=42, help="Random seed.")

        parser.add_argument("--labels", type=list, default=[0, 1])
        parser.add_argument("--split_num", type=int, default=0)
        parser.add_argument("--fold_num", type=int, default=0)

        # 引数をパース
        self.args = parser.parse_args()
        self.args.output_dir = self.make_output_dir(
            "outputs_all",
            self.args.model_name,
            self.args.with_title,
            self.args.split_num,
            self.args.fold_num,
        )
        self.args.dataset_dir = Path(f"{self.args.dataset_dir_gen}/type{self.args.split_num}/{self.args.fold_num}")

    def make_output_dir(self, *args) -> Path:
        args = [str(a).replace("/", "__") for a in args]
        output_dir = Path(*args)
        if not os.path.exists(output_dir):
            output_dir.mkdir(parents=True,exist_ok=True)
        return output_dir

class Model_finetune(Experiment):
    def load_dataset(
        self,
        split: str,
        shuffle: bool = False,
    ) -> DataLoader:
        path: Path = f"{self.args.dataset_dir}/{split}.jsonl"
        dataset: list[dict] = utils.load_jsonl(path).to_dict(orient="records")
        if split == 'train':
            path: Path = f"{self.args.dataset_dir}/test.jsonl"
            dataset += utils.load_jsonl(path).to_dict(orient="records")
        return self.create_loader(dataset, shuffle=shuffle)
    
    def build_input(self, title: str, body: str) -> str:
        if self.args.with_title == "with_title":
            return f"Title: {title}\nAbstract: {body}\nOutput: "
        elif self.args.with_title == "no_title":
            return f"Abstract: {body}\nOutput: "
    
    def collate_fn(self, data_list: list[dict]) -> BatchEncoding:
        title = [d["title"] for d in data_list]
        abst = [d["abstract"] for d in data_list]
        text = [self.build_input(t, b) for t, b in zip(title, abst)]

        inputs: BatchEncoding = self.tokenizer(
            text,
            truncation=True,
            padding=True,
            padding_side="right",
            return_tensors="pt",
            max_length=self.args.max_seq_len,
        )

        labels = torch.LongTensor([self.label_to_num(d["label"]) for d in data_list])
        return BatchEncoding({**inputs, "labels": labels})
    
    def label_to_num(self, label):
        if label == "a":
            return 1
        if label == "b":
            return 1
        if label == "c":
            return 0
        if label == "d":
            return 0

def main(args: Args):
    exp = Model_finetune(args=args)
    val_metrics, test_metrics = exp.run()

    utils.save_json(val_metrics, f"{args.output_dir}/val_metrics.json")
    utils.save_json(test_metrics, f"{args.output_dir}/test_metrics.json")
    utils.save_config(args, f"{args.output_dir}/config.json")

if __name__ == "__main__":
    args = Args().args
    print(args.output_dir)
    print(args.dataset_dir)
    utils.init(seed=args.seed)
    main(args)

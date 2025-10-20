#!/bin/bash
# model_name_values=("meta-llama/Llama-3.2-3B")
# model_name_values=("mistralai/Mistral-7B-v0.3")
# model_name_values=("Qwen/Qwen2-7B")
model_name_values=("google/gemma-2-9b" "google/txgemma-9b-predict")
split_num_values=(0)
fold_num_values=(0)

for arg1 in "${model_name_values[@]}"; do
    for arg2 in "${split_num_values[@]}"; do
        for arg3 in "${fold_num_values[@]}"; do
            # 実行コマンドの例
            echo "Executing: program --model_name $arg1 --split_num $arg2 --fold_num $arg3 --with_title with_title"
            uv run accelerate launch llm_finetune_all.py --model_name "$arg1" --split_num "$arg2" --fold_num "$arg3" --with_title with_title
        done
    done
done
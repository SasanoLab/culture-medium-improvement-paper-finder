import peft
import torch
import torch.nn as nn
from peft import LoraConfig, PeftModel
from torch import FloatTensor, LongTensor
from transformers import AutoModel, PreTrainedModel, AutoModelForCausalLM
from transformers.modeling_outputs import (
    BaseModelOutputWithPast,
    SequenceClassifierOutput,
)


class Model(nn.Module):
    def __init__(
        self,
        model_name: str,
        num_labels: int,
        lora_r: int,
        gradient_checkpointing: bool = True,
    ):
        super().__init__()

        if model_name == "gemma-2-9b-it":
            backbone: PreTrainedModel = AutoModelForCausalLM.from_pretrained("/home/share/tsukagoshi/models/google/gemma-2-9b-it")
        else:
            backbone: PreTrainedModel = AutoModel.from_pretrained(
                model_name,
                torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else None,
            )

        target_modules = None
        if model_name == "microsoft/biogpt":
            target_modules = ["q_proj", "v_proj"] 
        self.peft_config = LoraConfig(
            r=lora_r,
            lora_alpha=16,
            target_modules=target_modules,
            lora_dropout=0.1,
            inference_mode=False,
        )
        self.backbone: PeftModel = peft.get_peft_model(backbone, self.peft_config)

        if gradient_checkpointing:
            self.backbone.enable_input_require_grads()
            self.backbone.gradient_checkpointing_enable()

        hidden_size: int = self.backbone.config.hidden_size
        self.classifier = nn.Linear(hidden_size, 1, bias=False)
        self.loss_fn = nn.BCEWithLogitsLoss()

    def forward(
        self,
        input_ids: LongTensor,
        attention_mask: LongTensor = None,
        labels: LongTensor = None,
        ids: LongTensor = None
    ) -> SequenceClassifierOutput:
        outputs: BaseModelOutputWithPast = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        seq_length: LongTensor = attention_mask.sum(dim=1)
        eos_hidden_states: FloatTensor = outputs.last_hidden_state[
            torch.arange(
                seq_length.size(0),
                device=outputs.last_hidden_state.device,
            ),
            seq_length - 1,
        ]
        eos_hidden_states = eos_hidden_states.to(self.classifier.weight.dtype)
        logits: FloatTensor = self.classifier(eos_hidden_states)
        logits_flat = logits.squeeze()
        if labels is None:
            loss: FloatTensor = None
        else:
            labels = labels.to(torch.float)
            loss: FloatTensor = self.loss_fn(logits_flat, labels)

        return SequenceClassifierOutput(
            loss=loss,
            logits=logits,
        )

    def write_trainable_params(self) -> None:
        trainable_params = 0
        all_param = 0
        for _, param in self.named_parameters():
            num_params = param.numel()
            all_param += num_params
            if param.requires_grad:
                trainable_params += num_params

        percentage = 100 * trainable_params / all_param
        all_param /= 1000000000
        trainable_params /= 1_000_000

        print(
            f"trainable params: {trainable_params:.2f}M || "
            f"all params: {all_param:.2f}B || "
            f"trainable%: {percentage:.4f}"
        )

    def clone_state_dict(self) -> dict:
        return {
            "backbone": peft.get_peft_model_state_dict(self.backbone),
            "classifier": self.classifier.state_dict(),
        }

    def load_state_dict(self, state_dict: dict):
        peft.set_peft_model_state_dict(self.backbone, state_dict["backbone"])
        self.classifier.load_state_dict(state_dict["classifier"])

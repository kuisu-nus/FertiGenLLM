from abc import abstractmethod

import torch
from peft import LoraConfig, get_peft_model
from torch import nn
from transformers.modeling_outputs import BaseModelOutputWithNoAttention


class BaseEmbedding(nn.Module):

    @abstractmethod
    def get_embedding_dim(self, **kwargs):
        raise NotImplementedError()

    @abstractmethod
    def get_embedding(self, embedding, pooling="cls"):
        """such as support mean pooling, max pooling, cls pooling"""
        raise NotImplementedError()

    @abstractmethod
    def get_tokenizer(self, **kwargs):
        """return tokenizer"""
        raise NotImplementedError()


class BaseLoraForClassifier(nn.Module):
    def __init__(
            self,
            embedding: BaseEmbedding,
            device: str = None,
            num_classes: int = 2,
            hidden_size: int = None,
            lora_inference_mode=False,
            lora_r=8,
            lora_alpha=32,
            lora_dropout=0.1,
    ):
        super().__init__()
        self.embedding = embedding
        peft_config = LoraConfig(
            inference_mode=lora_inference_mode,
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
        )
        peft_config.target_modules = ["Wqkv", "out_proj", "projections"]
        self.lora_embedding = get_peft_model(self.embedding, peft_config)
        if isinstance(hidden_size, int):
            self.classifier = nn.Sequential(
                nn.Linear(self.embedding.get_embedding_dim, hidden_size, dtype=torch.bfloat16, device=device),
                nn.ReLU(),
                nn.Linear(hidden_size, num_classes, dtype=torch.bfloat16, device=device),
                nn.ReLU(),
            )
        else:
            self.classifier = nn.Sequential(
                nn.Linear(self.embedding.get_embedding_dim, num_classes, dtype=torch.bfloat16, device=device),
                nn.ReLU(),
            )

    def forward(self, x, inference_params_dict=None, padding_mask=None) -> BaseModelOutputWithNoAttention:
        x = self.lora_embedding(x, inference_params_dict=inference_params_dict, padding_mask=padding_mask)
        embedding = self.embedding.get_embedding(x.hidden_states, pooling="last")
        output = self.classifier(embedding)

        return BaseModelOutputWithNoAttention(last_hidden_state=output, hidden_states=embedding)

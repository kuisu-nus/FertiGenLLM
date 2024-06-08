import logging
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


class BaseForClassifier(nn.Module):
    def __init__(
            self,
            embedding: BaseEmbedding,
            device: str = None,
            num_classes: int = 2,
            hidden_size: int = None,
            freeze_embedding: bool = True,
            pooling: str = "last"
    ):
        super(BaseForClassifier, self).__init__()
        self.embedding = embedding
        self.pooling = pooling

        if freeze_embedding:
            for name, params in self.embedding.named_parameters():
                params.requires_grad = False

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

    def forward(self, x, inference_params_dict=None, padding_mask=None):
        x = self.embedding(x, inference_params_dict=inference_params_dict, padding_mask=padding_mask)
        embedding = self.embedding.get_embedding(x.hidden_states, pooling=self.pooling)
        output = self.classifier(embedding)

        return BaseModelOutputWithNoAttention(last_hidden_state=output, hidden_states=embedding)


class BaseLoraForClassifier(BaseForClassifier):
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
            freeze_embedding: bool = True,
            pooling: str = "last",
    ):
        super().__init__(
            embedding,
            device=device,
            num_classes=num_classes,
            hidden_size=hidden_size,
            freeze_embedding=freeze_embedding,
            pooling=pooling
        )
        peft_config = LoraConfig(
            inference_mode=lora_inference_mode,
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
        )
        peft_config.target_modules = ["Wqkv", "out_proj", "projections"]
        self.lora_embedding = get_peft_model(self.embedding, peft_config)

    def forward(self, x, inference_params_dict=None, padding_mask=None) -> BaseModelOutputWithNoAttention:
        x = self.lora_embedding(x, inference_params_dict=inference_params_dict, padding_mask=padding_mask)
        embedding = self.embedding.get_embedding(x.hidden_states, pooling=self.pooling)
        output = self.classifier(embedding)

        return BaseModelOutputWithNoAttention(last_hidden_state=output, hidden_states=embedding)

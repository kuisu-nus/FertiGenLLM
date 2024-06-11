import logging

import torch
from peft import LoraConfig
from torch import nn
from transformers import AutoModelForSequenceClassification, AutoTokenizer, PreTrainedTokenizerBase
from transformers.modeling_outputs import BaseModelOutputWithNoAttention

from .base_model import BaseEmbedding, BaseLoraForClassifier

logger = logging.getLogger(__name__)


class NTEmbedding(BaseEmbedding):
    def __init__(self, pretrained_model_name_or_path: str, device: str = "auto"):
        super(NTEmbedding, self).__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(
            pretrained_model_name_or_path,
            trust_remote_code=True
        )
        self.base_model = AutoModelForSequenceClassification.from_pretrained(
            pretrained_model_name_or_path,
            device_map=device,
            trust_remote_code=True,
        )
        logging.info(f"load model from: {pretrained_model_name_or_path}")
        self.base_embed = self.base_model.esm

    def forward(self, x):
        embedding = self.base_embed(x).last_hidden_state
        output = self.base_model.classifier(embedding)

        return BaseModelOutputWithNoAttention(last_hidden_state=output, hidden_states=embedding)

    @property
    def get_tokenizer(self):
        return self.tokenizer

    @property
    def get_embedding_dim(self, **kwargs):
        return self.base_model.config.hidden_size

    def get_embedding(self, embedding, pooling="last"):
        if pooling == "cls":
            return embedding[:, 0, :]
        elif pooling == "mean":
            return embedding.mean(dim=1)
        elif pooling == "max":
            return embedding.max(dim=1)
        elif pooling == "last":
            return embedding[:, -1, :]
        elif pooling == "original":
            return embedding
        else:
            raise ValueError(f"Pooling method {pooling} not supported.")


class NTLoraForClassifier(BaseLoraForClassifier):
    def __init__(
            self,
            pretrained_model_name_or_path: str,
            device: str = None,
            num_classes: int = 2,
            hidden_size: int = 512,
            lora_inference_mode=False,
            lora_r=8,
            lora_alpha=32,
            lora_dropout=0.1,
            pooling: str = "last"
    ):
        embedding = NTEmbedding(pretrained_model_name_or_path, device=device)
        peft_config = LoraConfig(
            inference_mode=lora_inference_mode,
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
        )
        peft_config.target_modules = ["fc1", "fc2", "out_proj", "in_proj"]
        super().__init__(
            embedding=embedding,
            lora_config=peft_config,
            device=device,
            num_classes=num_classes,
            hidden_size=hidden_size,
            pooling=pooling,
            dtype=None
        )

    def forward(self, input_ids, **kwargs) -> BaseModelOutputWithNoAttention:
        x = self.lora_embedding(input_ids)
        embedding = self.embedding.get_embedding(x.hidden_states, pooling=self.pooling)
        output = self.classifier(embedding)

        return BaseModelOutputWithNoAttention(last_hidden_state=output, hidden_states=embedding)


class NTLora(BaseEmbedding):
    def __init__(
            self,
            pretrained_model_name_or_path: str,
            num_labels_promoter: int = 2,
            device=None
    ):
        super(NTLora, self).__init__()
        model = AutoModelForSequenceClassification.from_pretrained(
            "InstaDeepAI/nucleotide-transformer-500m-human-ref",
            num_labels=num_labels_promoter)
        self.model = model.to(device)
        self.tokenizer = AutoTokenizer.from_pretrained(
            pretrained_model_name_or_path,
            local_files_only=True,
            trust_remote_code=True
        )

    @property
    def get_embedding_dim(self, **kwargs):
        return self.model.config.hidden_size


    def get_tokenizer(self, **kwargs) -> PreTrainedTokenizerBase:
        return self.tokenizer

import os
from typing import Optional

import torch
from transformers import PretrainedConfig
from transformers.modeling_outputs import BaseModelOutputWithPastAndCrossAttentions

from .lucaone_tokenizer import LucaOneTokenizer
from ...self_logger import logger
from ..base_model import BaseEmbedding
from ..lucaone.lucaone_gplm import LucaGPLMConfig, LucaGPLM


class LucaOneEmbedding(BaseEmbedding):
    def __init__(self, pretrained_model_name_or_path: str, device: str = None):
        super(LucaOneEmbedding, self).__init__()
        config_path = os.path.join(pretrained_model_name_or_path, "config.json")
        assert os.path.exists(config_path), f"config.json not found in {pretrained_model_name_or_path}"
        self.config: PretrainedConfig = LucaGPLMConfig.from_json_file(config_path)
        self.config.pretrained_model_name = None
        vocab_file = os.path.join(pretrained_model_name_or_path, "vocab.txt")
        self.tokenizer = LucaOneTokenizer(vocab_file=str(vocab_file))

        logger.info(f"load model from: {pretrained_model_name_or_path}")
        self.base_embed = LucaGPLM(config=self.config).to(device)
        self.classifier = self.base_embed.lm_head.to(device)

        self.dtype = self.base_embed.embed_tokens.weight.dtype
        self.device = device

    def forward(
            self,
            input_ids: Optional[torch.LongTensor] = None,
            **kwargs
    ) -> BaseModelOutputWithPastAndCrossAttentions:
        embedding = self.base_embed(input_ids, **kwargs).hidden_states
        output = self.classifier(embedding)

        return BaseModelOutputWithPastAndCrossAttentions(last_hidden_state=output, hidden_states=embedding)

    @property
    def get_config(self) -> PretrainedConfig:
        return self.config

    @property
    def get_tokenizer(self):
        return self.tokenizer

    @property
    def get_embedding_dim(self, **kwargs):
        return self.base_embed.config.hidden_size

    @property
    def get_embedding_dtype(self, **kwargs):
        return self.dtype

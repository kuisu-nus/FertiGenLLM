import os
from typing import Optional

import torch
from peft import LoraConfig
from torch import nn
from torch.nn.functional import gelu
from transformers import PretrainedConfig
from transformers.modeling_outputs import BaseModelOutputWithPastAndCrossAttentions, SequenceClassifierOutput

from .lucaone_tokenizer import LucaOneTokenizer
from .modeling_gplm import LucaGPLM1bLayerNorm
from ...self_logger import logger
from ..base_model import BaseEmbedding, BaseForClassifier, BaseLoraForClassifier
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
        embedding = self.base_embed(input_ids=input_ids, **kwargs).hidden_states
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


class RobertaLMHead(nn.Module):
    """Head for masked language modeling."""

    def __init__(self, embed_dim, output_dim, dtype=None, device=None):
        super().__init__()
        self.dense = nn.Linear(embed_dim, output_dim, dtype=dtype, device=device)
        self.layer_norm = LucaGPLM1bLayerNorm(output_dim)

    def forward(self, features):
        x = self.dense(features)
        x = gelu(x)
        x = self.layer_norm(x)
        return x


class LucaOneForClassifier(BaseForClassifier):

    def __init__(
            self,
            pretrained_model_name_or_path: str,
            device: str = None,
            hidden_size: int = None,
            num_classes: int = 2,
            freeze_embedding: bool = True,
            pooling: str = "last",
    ):
        embedding = LucaOneEmbedding(pretrained_model_name_or_path=pretrained_model_name_or_path, device=device)
        super().__init__(
            embedding=embedding,
            device=device,
            num_classes=num_classes,
            hidden_size=hidden_size,
            freeze_embedding=freeze_embedding,
            pooling=pooling
        )
        # NOTE: Freeze the embedding layer.
        if freeze_embedding:
            for name, params in self.embedding.named_parameters():
                params.requires_grad = False
        self.classifier = RobertaLMHead(
            embed_dim=self.embedding.get_embedding_dim,
            output_dim=num_classes,
            dtype=self.embedding.get_embedding_dtype,
            device=device
        )
        del embedding

    def forward(
            self,
            input_ids: Optional[torch.LongTensor] = None,
            attention_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.LongTensor] = None,
            head_mask: Optional[torch.Tensor] = None,
            inputs_embeds: Optional[torch.FloatTensor] = None,
            labels: Optional[torch.LongTensor] = None,
            output_attentions: Optional[bool] = None,
            output_hidden_states: Optional[bool] = None,
            return_dict: Optional[bool] = None,
            **kwargs
    ) -> SequenceClassifierOutput:
        outputs = self.embedding(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            head_mask=head_mask,
            inputs_embeds=inputs_embeds,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            **kwargs
        )
        embedding = self.embedding.get_embedding(
            outputs.hidden_states,
            pooling=self.pooling
        )
        logits = self.classifier(embedding)

        loss = None
        if labels is not None:
            labels = labels.to(logits.device)
            loss = self.loss_fct(logits, labels)

        if not return_dict:
            output = (logits,) + outputs[2:]
            return ((loss,) + output) if loss is not None else output

        return SequenceClassifierOutput(
            loss=loss,
            logits=logits,
            hidden_states=embedding,
            attentions=outputs.attentions,
        )


class LucaOneLoraForClassifier(BaseLoraForClassifier):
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
            freeze_embedding: bool = True,
            pooling: str = "last"
    ):
        embedding = LucaOneEmbedding(pretrained_model_name_or_path=pretrained_model_name_or_path, device=device)
        peft_config = LoraConfig(
            inference_mode=lora_inference_mode,
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
        )
        peft_config.target_modules = ["q_proj", "v_proj", "k_proj", "out_proj"]
        super().__init__(
            embedding=embedding,
            lora_config=peft_config,
            device=device,
            num_classes=num_classes,
            hidden_size=hidden_size,
            freeze_embedding=freeze_embedding,
            pooling=pooling,
        )
        del embedding

    def forward(
            self,
            input_ids: Optional[torch.LongTensor] = None,
            attention_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.LongTensor] = None,
            head_mask: Optional[torch.Tensor] = None,
            inputs_embeds: Optional[torch.FloatTensor] = None,
            labels: Optional[torch.LongTensor] = None,
            output_attentions: Optional[bool] = None,
            output_hidden_states: Optional[bool] = None,
            return_dict: Optional[bool] = None,
            **kwargs
    ):
        return_dict = (
            return_dict if return_dict is not None else self.config.use_return_dict
        )

        outputs = self.embedding(
            input_ids,
            attention_mask=attention_mask
        )
        embedding = self.embedding.get_embedding(outputs.hidden_states, pooling=self.pooling)
        logits = self.classifier(embedding)

        loss = None
        if labels is not None:
            labels = labels.to(logits.device)
            loss = self.loss_fct(logits, labels)

        if not return_dict:
            output = (logits,) + outputs[2:]
            return ((loss,) + output) if loss is not None else output

        return SequenceClassifierOutput(
            loss=loss,
            logits=logits,
            hidden_states=embedding,
            attentions=outputs.attentions,
        )

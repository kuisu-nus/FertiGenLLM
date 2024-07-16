import os.path
from dataclasses import asdict
from typing import Optional, Union, Tuple

import torch
from mamba_ssm import MambaLMHeadModel
from mamba_ssm.models.config_mamba import MambaConfig
from transformers import AutoTokenizer, PretrainedConfig, MambaForCausalLM
from transformers.modeling_outputs import BaseModelOutputWithPastAndCrossAttentions, SequenceClassifierOutput

from src.models.base_model import BaseEmbedding, BaseForClassifier, BaseForMaskedML
from src.self_logger import logger


class MambaPretrainedConfig(MambaConfig, PretrainedConfig):
    """dot.notation fixed to： AttributeError: 'PretrainedConfig' object has no attribute 'get'"""

    def __init__(self, config: MambaConfig, **kwargs):
        super().__init__(config, **kwargs)

    def __getattr__(self, name):
        return getattr(self, name, None)


class MambaEmbedding(BaseEmbedding):
    def __init__(self, pretrained_model_name_or_path: str, device: str = None, ignore_mismatched_sizes=True):
        super(MambaEmbedding, self).__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(
            pretrained_model_name_or_path,
            trust_remote_code=True
        )

        self.hf_flag = False
        if "-hf" in os.path.basename(pretrained_model_name_or_path):
            self.hf_flag = True
            base_model = MambaForCausalLM.from_pretrained(
                pretrained_model_name_or_path,
                device_map=None,
                trust_remote_code=True,
                ignore_mismatched_sizes=ignore_mismatched_sizes
            )
            self.embedding = base_model.backbone
            self.config = base_model.config
        else:
            base_model = MambaLMHeadModel.from_pretrained(
                pretrained_model_name_or_path,
                device=device
            )
            self.embedding = base_model.backbone
            config = asdict(base_model.config)
            config["hidden_size"] = config["d_model"]
            self.config: PretrainedConfig = PretrainedConfig.from_dict(config)
        logger.info(f"load model from: {pretrained_model_name_or_path}")
        self.base_embed = base_model.backbone
        self.classifier = base_model.lm_head
        self.dtype = base_model.lm_head.weight.dtype
        del base_model

    def forward(
            self,
            input_ids: torch.LongTensor = None,
            inputs_embeds: Optional[torch.FloatTensor] = None,
            output_hidden_states: Optional[bool] = None,
            return_dict: Optional[bool] = None,
            **kwargs
    ) -> BaseModelOutputWithPastAndCrossAttentions:
        if self.hf_flag:
            embedding = self.base_embed(
                input_ids=input_ids,
                inputs_embeds=inputs_embeds,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
            ).last_hidden_state
        else:
            # Mamba input including: input_ids, position_ids, inference_params=None, num_last_tokens=0, **mixer_kwargs
            embedding = self.base_embed(
                input_ids=input_ids,
            )
        output = self.classifier(embedding)

        return BaseModelOutputWithPastAndCrossAttentions(last_hidden_state=output, hidden_states=embedding)

    @property
    def get_config(self) -> PretrainedConfig:
        return self.config

    @property
    def get_input_embeddings(self):
        return self.embedding

    @property
    def get_tokenizer(self):
        return self.tokenizer

    @property
    def get_embedding_dim(self, **kwargs):
        return self.config.d_model

    @property
    def get_embedding_dtype(self, **kwargs):
        return self.dtype


class MambaForClassifier(BaseForClassifier):
    def __init__(
            self,
            pretrained_model_name_or_path: str,
            num_classes: int = 2,
            hidden_size: Optional[int] = 512,
            device: Optional[str] = None,
            pooling: str = "cls",
            freeze_embedding=True
    ):
        embedding = MambaEmbedding(pretrained_model_name_or_path, device=device)
        super().__init__(
            embedding=embedding,
            device=device,
            num_classes=num_classes,
            hidden_size=hidden_size,
            pooling=pooling,
            freeze_embedding=freeze_embedding,
        )
        del embedding

    def forward(
            self,
            input_ids: Optional[torch.LongTensor] = None,
            attention_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.LongTensor] = None,
            head_mask: Optional[torch.Tensor] = None,
            inputs_embeds: Optional[torch.FloatTensor] = None,
            encoder_hidden_states: Optional[torch.FloatTensor] = None,
            encoder_attention_mask: Optional[torch.Tensor] = None,
            labels: Optional[torch.LongTensor] = None,
            output_attentions: Optional[bool] = None,
            output_hidden_states: Optional[bool] = None,
            return_dict: Optional[bool] = None,
            **kwargs
    ) -> Union[Tuple, SequenceClassifierOutput]:
        return_dict = (
            return_dict if return_dict is not None else self.config.use_return_dict
        )

        outputs = self.embedding(
            input_ids=input_ids,
            # inputs_embeds=inputs_embeds,
            # labels=labels,
            # output_hidden_states=output_hidden_states,
            # return_dict=return_dict,
            # **kwargs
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


class MambaForMaskML(BaseForMaskedML):
    def __init__(
            self,
            pretrained_model_name_or_path: str,
            num_classes: int = 2,
            hidden_size: Optional[int] = 512,
            device: Optional[str] = None,
            pooling: str = "cls",
            freeze_embedding=True
    ):
        embedding = MambaEmbedding(pretrained_model_name_or_path, device=device)
        super().__init__(
            embedding=embedding,
        )

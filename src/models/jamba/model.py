from typing import Optional, Union, Tuple

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoTokenizer, PretrainedConfig, JambaForCausalLM, JambaForSequenceClassification
from transformers.modeling_outputs import SequenceClassifierOutput, CausalLMOutput
from transformers.utils import ModelOutput

from src.models.base_model import BaseEmbedding, BaseForClassifier, BaseForMaskedML, BaseLoraForClassifier
from src.models.dna_lstm.dna_tokenizer import EsmDnaTokenizer
from src.self_logger import logger


class JambaEmbedding(BaseEmbedding):
    def __init__(
            self,
            pretrained_model_name_or_path: str,
            attn_implementation="flash_attention_2",
            device: str = None,
            ignore_mismatched_sizes=True
    ):
        super(JambaEmbedding, self).__init__()
        # self.tokenizer = AutoTokenizer.from_pretrained(
        #     pretrained_model_name_or_path,
        #     trust_remote_code=True
        # )
        self.tokenizer = EsmDnaTokenizer()

        base_model = JambaForSequenceClassification.from_pretrained(
            pretrained_model_name_or_path,
            device_map=device,
            torch_dtype=torch.bfloat16,
            attn_implementation=attn_implementation,
            trust_remote_code=True,
            ignore_mismatched_sizes=ignore_mismatched_sizes
        )
        self.config = base_model.config
        logger.info(f"load model from: {pretrained_model_name_or_path}")
        self.embedding = base_model.model
        self.lm_head = base_model.score
        self.dtype = base_model.score.weight.dtype
        del base_model

    def forward(
            self,
            input_ids: torch.LongTensor = None,
            inputs_embeds: Optional[torch.FloatTensor] = None,
            output_hidden_states: Optional[bool] = None,
            return_dict: Optional[bool] = None,
            **kwargs
    ) -> ModelOutput:
        outputs = self.embedding(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
        hidden_state = outputs[0]
        output = self.lm_head(hidden_state)

        return CausalLMOutput(
            logits=output,
            hidden_states=hidden_state
        )

    @property
    def get_config(self) -> PretrainedConfig:
        return self.config

    @property
    def get_input_embeddings(self):
        return self.embedding.embed_tokens

    @property
    def get_tokenizer(self):
        return self.tokenizer

    @property
    def get_embedding_dim(self, **kwargs):
        return self.config.hidden_size

    @property
    def get_embedding_dtype(self, **kwargs):
        return self.dtype


class JambaForClassifier(BaseForClassifier):
    _keys_to_ignore_on_save = None
    def __init__(
            self,
            pretrained_model_name_or_path: str,
            num_classes: int = 2,
            hidden_size: Optional[int] = 512,
            device: Optional[str] = None,
            pooling: str = "cls",
            freeze_embedding=True,
            attn_implementation="flash_attention_2",
            **kwargs
    ):
        embedding = JambaEmbedding(pretrained_model_name_or_path, attn_implementation=attn_implementation,
                                   device=device)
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
            inputs_embeds=inputs_embeds,
            labels=labels,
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


class JambaForMaskML(BaseForMaskedML):
    def __init__(
            self,
            pretrained_model_name_or_path: str,
            device: Optional[str] = None,
            freeze_embedding: bool = False,
            **kwargs
    ):
        embedding = JambaEmbedding(pretrained_model_name_or_path, device=device)
        super().__init__(
            embedding=embedding,
            freeze_embedding=freeze_embedding
        )

from abc import abstractmethod
from typing import Optional, Union, Tuple

import torch
from torch import nn
from torch.nn import MSELoss, CrossEntropyLoss, BCEWithLogitsLoss
from peft import LoraConfig, get_peft_model
from transformers import PreTrainedTokenizerBase, PreTrainedModel, PretrainedConfig
from transformers.modeling_outputs import SequenceClassifierOutput, MaskedLMOutput

from src.self_logger import logger


class BaseEmbedding(nn.Module):

    @abstractmethod
    def get_embedding_dim(self, **kwargs) -> int:
        raise NotImplementedError()

    @abstractmethod
    def get_config(self, **kwargs) -> PretrainedConfig:
        raise NotImplementedError()

    def get_embedding(self, embedding: torch.Tensor, pooling="cls"):
        """such as support mean pooling, max pooling, cls pooling"""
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

    @abstractmethod
    def get_tokenizer(self, **kwargs) -> PreTrainedTokenizerBase:
        """return tokenizer"""
        raise NotImplementedError()

    @abstractmethod
    def get_embedding_dtype(self, **kwargs):
        """return tokenizer"""
        raise NotImplementedError()


class BaseClassificationHead(nn.Module):
    """Head for sentence-level classification tasks."""

    def __init__(self, config):
        super(BaseClassificationHead, self).__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.out_proj = nn.Linear(config.hidden_size, config.num_labels)

    def forward(self, features, **kwargs):
        x = self.dense(features)
        x = torch.tanh(x)
        x = self.out_proj(x)
        return x


class BaseForMaskedML(PreTrainedModel):
    def __init__(
            self,
            embedding: BaseEmbedding,
    ):
        config = embedding.get_config
        super(BaseForMaskedML, self).__init__(config)

        self.embedding: BaseEmbedding = embedding
        self.lm_head = BaseClassificationHead(config)
        self.get_input_embeddings = self.embedding.get_input_embeddings
        # TODO 这里方法待完成
    #     self.init_weights()
    #
    # def get_input_embeddings(self):
    #     return self.embedding.get_input_embeddings

    def get_output_embeddings(self):
        return self.lm_head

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
    ) -> Union[Tuple, MaskedLMOutput]:
        return_dict = (
            return_dict if return_dict is not None else self.config.use_return_dict
        )
        outputs = self.embedding(
            input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            head_mask=head_mask,
            inputs_embeds=inputs_embeds,
            encoder_hidden_states=encoder_hidden_states,
            encoder_attention_mask=encoder_attention_mask,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
        prediction_scores = self.lm_head(outputs.hidden_states)

        masked_lm_loss = None
        if labels is not None:
            loss_fct = CrossEntropyLoss()
            if -100 in labels:
                active_loss = labels.ne(-100)
                labels = labels[active_loss]
                prediction_scores = prediction_scores[active_loss]

            labels = labels.to(prediction_scores.device)
            masked_lm_loss = loss_fct(
                prediction_scores.view(-1, self.config.num_labels), labels.view(-1)
            )

        if not return_dict:
            output = (prediction_scores,) + outputs[2:]
            return (
                ((masked_lm_loss,) + output) if masked_lm_loss is not None else output
            )

        return MaskedLMOutput(
            loss=masked_lm_loss,
            logits=prediction_scores,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


class BaseForClassifier(PreTrainedModel):
    def __init__(
            self,
            embedding: BaseEmbedding,
            device: str = None,
            num_classes: int = 2,
            hidden_size: Optional[int] = None,
            freeze_embedding: bool = True,
            pooling: str = "cls",
    ):
        super(BaseForClassifier, self).__init__(config=embedding.get_config)
        self.embedding: BaseEmbedding = embedding
        self.pooling = pooling
        self.loss_fct = self._get_loss_fn()

        if freeze_embedding:
            for name, params in self.embedding.named_parameters():
                params.requires_grad = False

        if isinstance(hidden_size, int):
            self.classifier = nn.Sequential(
                nn.Linear(self.embedding.get_embedding_dim, hidden_size,
                          dtype=self.embedding.get_embedding_dtype, device=device),
                nn.ReLU(),
                nn.Linear(hidden_size, num_classes,
                          dtype=self.embedding.get_embedding_dtype, device=device),
            )
        else:
            self.classifier = nn.Sequential(
                nn.Linear(self.embedding.get_embedding_dim, num_classes,
                          dtype=self.embedding.get_embedding_dtype, device=device),
            )

    @staticmethod
    def _get_loss_fn(problem_type: str = "single_label_classification"):
        if problem_type == "regression":
            loss_fct = MSELoss()
        elif problem_type == "single_label_classification":
            loss_fct = CrossEntropyLoss()
        elif problem_type == "multi_label_classification":
            loss_fct = BCEWithLogitsLoss()
        else:
            raise ValueError(f"problem_type {problem_type} is not supported.")
        return loss_fct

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
            attention_mask=attention_mask,
            position_ids=position_ids,
            head_mask=head_mask,
            inputs_embeds=inputs_embeds,
            encoder_hidden_states=encoder_hidden_states,
            encoder_attention_mask=encoder_attention_mask,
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


class BaseLoraForClassifier(BaseForClassifier):
    _init_weights = True

    def __init__(
            self,
            embedding: BaseEmbedding,
            lora_config: LoraConfig,
            device: str = None,
            num_classes: int = 2,
            hidden_size: int = None,
            freeze_embedding: bool = True,
            pooling: str = "cls",
    ):
        super().__init__(
            embedding=embedding,
            device=device,
            num_classes=num_classes,
            hidden_size=hidden_size,
            freeze_embedding=freeze_embedding,
            pooling=pooling,
        )
        self.embedding = get_peft_model(self.embedding, lora_config)
        self.embedding.print_trainable_parameters()

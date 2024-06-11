from abc import abstractmethod
from typing import Optional

import torch
from peft import LoraConfig, get_peft_model
from torch import nn
from torch.nn import MSELoss, CrossEntropyLoss, BCEWithLogitsLoss
from transformers import PreTrainedTokenizerBase
from transformers.modeling_outputs import SequenceClassifierOutput


class BaseEmbedding(nn.Module):

    @abstractmethod
    def get_embedding_dim(self, **kwargs) -> int:
        raise NotImplementedError()

    @abstractmethod
    def get_embedding(self, embedding: torch.Tensor, pooling="cls"):
        """such as support mean pooling, max pooling, cls pooling"""
        raise NotImplementedError()

    @abstractmethod
    def get_tokenizer(self, **kwargs) -> PreTrainedTokenizerBase:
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
            pooling: str = "last",
            dtype=torch.bfloat16
    ):
        super(BaseForClassifier, self).__init__()
        self.embedding: BaseEmbedding = embedding
        self.pooling = pooling
        self.loss_fct = self._get_loss_fn()

        if freeze_embedding:
            for name, params in self.embedding.named_parameters():
                params.requires_grad = False

        if isinstance(hidden_size, int):
            self.classifier = nn.Sequential(
                nn.Linear(self.embedding.get_embedding_dim, hidden_size, dtype=dtype, device=device),
                nn.ReLU(),
                nn.Linear(hidden_size, num_classes, dtype=dtype, device=device),
            )
        else:
            self.classifier = nn.Sequential(
                nn.Linear(self.embedding.get_embedding_dim, num_classes, dtype=dtype, device=device),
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
            labels: Optional[torch.LongTensor] = None,
            output_attentions: Optional[bool] = None,
            output_hidden_states: Optional[bool] = None,
            return_dict: Optional[bool] = None,
            **kwargs
    ):
        outputs = self.embedding(
            input_ids,
            inference_params_dict=kwargs.get("inference_params_dict", None),
            padding_mask=attention_mask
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
            hidden_states=outputs.hidden_states,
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
            pooling: str = "last",
            dtype=None
    ):
        super().__init__(
            embedding=embedding,
            device=device,
            num_classes=num_classes,
            hidden_size=hidden_size,
            freeze_embedding=freeze_embedding,
            pooling=pooling,
            dtype=dtype
        )
        self.embedding = get_peft_model(self.embedding, lora_config)
        self.embedding.print_trainable_parameters()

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
            input_ids,
            inference_params_dict=kwargs.get("inference_params_dict", None),
            padding_mask=attention_mask
        )
        embedding = self.embedding.get_embedding(outputs.hidden_states, pooling=self.pooling)
        logits = self.classifier(embedding)

        loss = None
        if labels is not None:
            labels = labels.to(logits.device)
            loss = self.loss_fct(logits, labels)

        if not return_dict:
            output = (logits,) + embedding[2:]
            return ((loss,) + output) if loss is not None else output

        return SequenceClassifierOutput(
            loss=loss,
            logits=logits,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

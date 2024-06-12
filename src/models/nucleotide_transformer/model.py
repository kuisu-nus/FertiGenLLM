import logging
from typing import Optional

import torch
from peft import LoraConfig
from transformers import AutoModelForSequenceClassification, AutoTokenizer, PreTrainedTokenizerBase
from transformers.modeling_outputs import BaseModelOutputWithNoAttention, SequenceClassifierOutput

from src.models.base_model import BaseEmbedding, BaseLoraForClassifier

logger = logging.getLogger(__name__)


class NTEmbedding(BaseEmbedding):
    def __init__(self, pretrained_model_name_or_path: str, device: str = "auto"):
        super(NTEmbedding, self).__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(
            pretrained_model_name_or_path,
            trust_remote_code=True
        )
        base_model = AutoModelForSequenceClassification.from_pretrained(
            pretrained_model_name_or_path,
            device_map=device,
            trust_remote_code=True,
        )
        logging.info(f"load model from: {pretrained_model_name_or_path}")
        self.base_embed = base_model.esm
        self.classifier = base_model.classifier
        self.config = base_model.config
        del base_model

    def forward(
            self,
            input_ids: Optional[torch.LongTensor] = None,
            **kwargs
    ):
        embedding = self.base_embed(input_ids).last_hidden_state
        output = self.classifier(embedding)

        return BaseModelOutputWithNoAttention(last_hidden_state=output, hidden_states=embedding)

    @property
    def get_tokenizer(self):
        return self.tokenizer

    @property
    def get_embedding_dim(self, **kwargs):
        return self.base_embed.config.hidden_size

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
            num_classes: int = 2,
            hidden_size: int = 512,
            device: Optional[str] = None,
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
        outputs = self.embedding(
            input_ids,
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

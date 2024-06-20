import os
from typing import Optional, Union, Tuple

import torch
import torch.autograd as autograd
import torch.nn as nn
from peft import LoraConfig

from torch.nn.utils.rnn import pack_padded_sequence
from transformers import PretrainedConfig
from transformers.modeling_outputs import BaseModelOutputWithPastAndCrossAttentions, SequenceClassifierOutput

from src.models.base_model import BaseEmbedding, BaseLoraForClassifier, BaseForClassifier
from .dna_tokenizer import EsmTokenizer


class LSTMEmbedding(BaseEmbedding, nn.Module):

    def __init__(self, config: PretrainedConfig):
        super(LSTMEmbedding, self).__init__()
        self.config = config
        vocab_file = os.path.join(os.path.dirname(__file__), "vocab.txt")
        self.tokenizer = EsmTokenizer(vocab_file=str(vocab_file))

        self.dtype = torch.float32
        self.embedding_dim = config.embedding_dim
        self.hidden_dim = config.hidden_dim
        self.vocab_size = config.vocab_size
        self.device = config.device

        self.embedding = nn.Embedding(self.vocab_size, self.embedding_dim, dtype=self.dtype, device=self.device)
        self.lstm = nn.LSTM(self.embedding_dim, self.hidden_dim, num_layers=config.num_layers,
                            dtype=self.dtype, device=self.device)

        self.dropout_layer = nn.Dropout(p=0.2)

    def forward(self, batch, **kwargs) -> BaseModelOutputWithPastAndCrossAttentions:

        embeds = self.embedding(batch)
        # packed_input = pack_padded_sequence(embeds, lengths)
        outputs, (ht, ct) = self.lstm(embeds)
        outputs = self.dropout_layer(outputs)

        # ht is the last hidden state of the sequences
        # ht = (1 x batch_size x hidden_dim)
        # ht[-1] = (batch_size x hidden_dim)
        return BaseModelOutputWithPastAndCrossAttentions(last_hidden_state=outputs, hidden_states=outputs)

    @property
    def get_config(self) -> PretrainedConfig:
        return self.config

    @property
    def get_tokenizer(self):
        return self.tokenizer

    @property
    def get_embedding_dim(self, **kwargs):
        return self.hidden_dim

    @property
    def get_embedding_dtype(self, **kwargs):
        return self.dtype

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


class LSTMForClassifier(BaseForClassifier):
    def __init__(
            self,
            pretrained_model_name_or_path: str,
            num_classes: int = 2,
            hidden_size: Optional[int] = 1024,
            device: Optional[str] = None,
            pooling: str = "last",
            freeze_embedding=True
    ):
        # TODO： 需要转为配置文件
        config = {
            "embedding_dim": 1024, "hidden_dim": hidden_size, "num_layers": 16, "vocab_size": 16, "device": device
        }
        config = PretrainedConfig(**config)
        embedding = LSTMEmbedding(config)

        super().__init__(
            embedding=embedding,
            device=device,
            num_classes=num_classes,
            hidden_size=hidden_size,
            pooling=pooling,
            freeze_embedding=freeze_embedding,
        )
        del embedding

        self.classifier = nn.Linear(
            self.embedding.get_embedding_dim,
            num_classes,
            dtype=self.embedding.get_embedding_dtype,
            device=device)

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
    ) -> Union[Tuple, SequenceClassifierOutput]:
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

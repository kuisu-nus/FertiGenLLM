import os

import torch
import torch.autograd as autograd
import torch.nn as nn

from torch.nn.utils.rnn import pack_padded_sequence
from transformers import PretrainedConfig
from transformers.modeling_outputs import BaseModelOutputWithPastAndCrossAttentions

from src.models.base_model import BaseEmbedding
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


    def forward(self, batch):

        embeds = self.embedding(batch)
        # packed_input = pack_padded_sequence(embeds, lengths)
        outputs, (ht, ct) = self.lstm(embeds)

        # ht is the last hidden state of the sequences
        # ht = (1 x batch_size x hidden_dim)
        # ht[-1] = (batch_size x hidden_dim)
        return BaseModelOutputWithPastAndCrossAttentions(last_hidden_state=outputs, hidden_states=ht)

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

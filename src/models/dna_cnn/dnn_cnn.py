import os

import torch
from torch import nn

from transformers import PretrainedConfig
from transformers.modeling_outputs import BaseModelOutputWithPastAndCrossAttentions

from ..base_model import BaseEmbedding
from .dna_tokenizer import EsmTokenizer


class CNNEmbedding(BaseEmbedding, nn.Module, ):
    def __init__(self, config: PretrainedConfig):
        super(CNNEmbedding, self).__init__()

        self.config = config
        self.dtype = torch.float32
        self.device = config.device

        vocab_file = os.path.join(os.path.dirname(__file__), "vocab.txt")
        self.tokenizer = EsmTokenizer(vocab_file=str(vocab_file))

        self.embeddings = nn.Embedding(config.vocab_size, config.embedding_dim, device=self.device, dtype=self.dtype)
        self.cnn_model = nn.Sequential(
            nn.Conv1d(in_channels=config.embedding_dim, out_channels=16, kernel_size=8, bias=True,
                      device=self.device, dtype=self.dtype),
            nn.BatchNorm1d(16, device=self.device, dtype=self.dtype),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(in_channels=16, out_channels=8, kernel_size=8, bias=True, device=self.device, dtype=self.dtype),
            nn.BatchNorm1d(8, device=self.device, dtype=self.dtype),
            nn.MaxPool1d(2),

            nn.Conv1d(in_channels=8, out_channels=4, kernel_size=8, bias=True, device=self.device, dtype=self.dtype),
            nn.BatchNorm1d(4, device=self.device, dtype=self.dtype),
            nn.MaxPool1d(2),

            nn.Flatten(),
        )
        self.dense_model = nn.Sequential(
            nn.Linear(self.count_flatten_size(config.max_seq), 512, device=self.device, dtype=self.dtype),
            nn.Linear(512, config.hidden_dim, device=self.device, dtype=self.dtype)
        )

    def count_flatten_size(self, input_len):
        zeros = torch.zeros([1, input_len], dtype=torch.long, device=self.device)
        x = self.embeddings(zeros)
        x = x.transpose(1, 2)
        x = self.cnn_model(x)
        return x.size()[1]

    def forward(self, x):
        x = self.embeddings(x)
        x = x.transpose(1, 2)
        x = self.cnn_model(x)
        outputs = self.dense_model(x)
        return BaseModelOutputWithPastAndCrossAttentions(last_hidden_state=outputs, hidden_states=None)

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

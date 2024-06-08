from abc import abstractmethod

from torch import nn


class BaseEmbedding(nn.Module):

    @abstractmethod
    def get_embedding_dim(self, **kwargs):
        raise NotImplementedError()

    def get_embedding(self, embedding, pooling="cls"):
        """such as support mean pooling, max pooling, cls pooling"""
        raise NotImplementedError()

    @abstractmethod
    def get_tokenizer(self, **kwargs):
        """return tokenizer"""
        raise NotImplementedError()

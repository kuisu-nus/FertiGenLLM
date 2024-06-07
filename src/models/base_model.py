from abc import abstractmethod

from torch import nn


class BaseEmbedding(nn.Module):

    @abstractmethod
    def get_embedding_dim(self, **kwargs):
        raise NotImplementedError()

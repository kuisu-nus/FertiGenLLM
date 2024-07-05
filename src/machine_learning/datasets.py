import os
import pickle
from typing import Optional

import numpy as np
from torch.utils.data import Dataset

from sklearn.datasets import load_breast_cancer
from transformers import PreTrainedTokenizerBase

from ..self_logger import logger
from ..utils.util import read_structure_data


class BreastCancerDataset(Dataset):
    def __init__(self):
        logger.info("loading breast cancer dataset")
        data = load_breast_cancer()
        self.datas, self.labels = data.data, data.target

    def __len__(self):
        return len(self.datas)

    def __getitem__(self, idx):
        return self.datas[idx], self.labels[idx]

    def _select_features(self, features):
        raise NotImplementedError


class ProbioticDataset(Dataset):
    def __init__(self, path):
        logger.info(f"loading data from: {path}")
        self.datas, self.labels = self.read_data(path)

    def __len__(self):
        return len(self.datas)

    def __getitem__(self, idx):
        return self.datas[idx], self.labels[idx]

    def _select_features(self, features):
        raise NotImplementedError

    def read_data(self, path, label='label', sep=',', header=0, index_col='index'):
        # TODO 这里交由王楚遥完成，需要先定义好输出的存储格式
        datas, labels = read_structure_data(path, label=label, sep=sep, header=header, index_col=index_col)
        datas = datas.to_numpy()
        return datas, labels


class ProbioticIntegrationDataset(Dataset):
    def __init__(
            self,
            dest_path: str,
            tokenizer: Optional[PreTrainedTokenizerBase] = None,
            dataset_name: str = "RCtrlGPB",
            split: str = "train",
            max_length: int = 512,
            seed: int = 42,
            **kwargs
    ):
        super(ProbioticIntegrationDataset, self).__init__()

        data_path = os.path.join(dest_path, dataset_name, f"{split}.txt")
        assert os.path.exists(data_path), f"dataset not found: {data_path}"

        with open(data_path, "r") as f:
            data = f.readlines()

        self.sequences = data
        self.max_length = max_length
        self.tokenizer = tokenizer
        self.labels = None

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        with open(self.sequences[idx].strip(), "rb") as f:
            data = pickle.load(f)

        embedding = data["embedding"][:self.max_length]
        embedding = np.array(embedding, dtype=np.float32)
        embedding = np.expand_dims(embedding, axis=0)
        return {
            "input_embeds": embedding,
            "labels": data["labels"][0]
        }

from torch.utils.data import Dataset

from sklearn.datasets import load_breast_cancer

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

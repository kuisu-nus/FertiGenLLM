from torch.utils.data import Dataset

from sklearn.datasets import load_breast_cancer

from ..self_logger import logger


class BreastCancerDataset(Dataset):
    def __init__(self):
        logger.info("loading breast cancer dataset")
        data = load_breast_cancer()
        self.datas, self.labels = data.data, data.target

    def __len__(self):
        return len(self.datas)

    def __getitem__(self, idx):
        return self.datas[idx], self.labels[idx]


class GenomicsDataset(Dataset):
    def __init__(self, path):
        self.datas, self.labels = self.read_data(path)

    def __len__(self):
        return len(self.datas)

    def __getitem__(self, idx):
        return self.datas[idx], self.labels[idx]

    def _select_features(self, features):
        raise NotImplementedError

    def read_data(self, path):
        raise NotImplementedError

from torch.utils.data import Dataset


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

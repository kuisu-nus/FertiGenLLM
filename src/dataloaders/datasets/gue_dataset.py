import csv
import os.path

import torch
from torch.utils.data import Dataset

from transformers import PreTrainedTokenizerBase

from src.self_logger import logger


class GueDataset(Dataset):
    def __init__(
            self,
            dest_path: str,
            tokenizer: PreTrainedTokenizerBase,
            dataset_name: str = "H3",
            split: str = "train",
            max_length: int = 512,
            **kwargs
    ):

        super(GueDataset, self).__init__()
        self.max_length = max_length
        data_path = os.path.join(dest_path, dataset_name, split + ".csv")
        assert os.path.exists(data_path), f"Data path {data_path} does not exist."

        with open(data_path, "r") as f:
            data = list(csv.reader(f))[1:]
        if len(data[0]) == 2:
            logger.warning("Perform single sequence classification...")
            sequences = [d[0] for d in data]
            labels = [int(d[1]) for d in data]
        elif len(data[0]) == 3:
            # data is in the format of [text1, text2, label]
            logger.warning("Perform sequence-pair classification...")
            sequences = [[d[0], d[1]] for d in data]
            labels = [int(d[2]) for d in data]
        else:
            raise ValueError("Data format not supported.")

        self.sequences = sequences
        self.labels = labels
        self.tokenizer: PreTrainedTokenizerBase = tokenizer
        self.tokenizer.pad_token = "X"

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        seq = self.sequences[idx][:self.max_length]
        return {
            'labels': self.labels[idx],
            "input_ids": self.tokenizer(seq)["input_ids"]
        }

    def collate_fn(self, batch_samples):
        input_ids, batch_label = [], []
        for sample in batch_samples:
            input_ids.append(sample['input_ids'])
            batch_label.append(sample['labels'])
        # TODO 这里对于有不同长度的seq，会出现报错，需要参考self.tokenizer.pad()进行改进
        input_ids = torch.tensor(input_ids).long()
        targets = torch.tensor(batch_label).long()

        return {"input_ids": input_ids, "labels": targets}


if __name__ == '__main__':
    data_path = ""
    dataset = GueDataset(
        dest_path=data_path,
        tokenizer=EvoCharLevelTokenizer(512),
        dataset_name="H3",
        split="train",
    )
    it = iter(dataset)
    elem = next(it)
    print('elem[seq].shape', elem["seq"].shape)
    print(elem)

import csv
import os.path

import torch
from torch.utils.data import Dataset
import logging

from transformers import PreTrainedTokenizerBase


class GueDataset(Dataset):
    def __init__(
            self,
            dest_path: str,
            tokenizer: PreTrainedTokenizerBase,
            dataset_name="H3",
            split="train",
    ):

        super(GueDataset, self).__init__()
        data_path = os.path.join(dest_path, dataset_name, split + ".csv")
        assert os.path.exists(data_path), f"Data path {data_path} does not exist."

        with open(data_path, "r") as f:
            data = list(csv.reader(f))[1:]
        if len(data[0]) == 2:
            logging.warning("Perform single sequence classification...")
            sequences = [d[0] for d in data]
            labels = [int(d[1]) for d in data]
        elif len(data[0]) == 3:
            # data is in the format of [text1, text2, label]
            logging.warning("Perform sequence-pair classification...")
            sequences = [[d[0], d[1]] for d in data]
            labels = [int(d[2]) for d in data]
        else:
            raise ValueError("Data format not supported.")

        self.sequences = sequences
        self.labels = torch.tensor(labels)
        self.tokenizer: PreTrainedTokenizerBase = tokenizer
        self.tokenizer.pad_token = "X"

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return {'input': self.sequences[idx],
                'label': self.labels[idx],
                "seq_id": self.tokenizer(self.sequences[idx])}

    def collate_fn(self, batch_samples):
        batch_seq, batch_label = [], []
        for sample in batch_samples:
            batch_seq.append(sample['input'])
            batch_label.append(sample['label'])
        tokens = self.tokenizer.batch_encode_plus(batch_seq, padding="longest")["input_ids"]
        input_ids = torch.tensor(tokens).long()
        targets = torch.tensor(batch_label)

        return {"input": input_ids, "label": targets}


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

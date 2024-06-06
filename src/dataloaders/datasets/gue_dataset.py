import csv
import os.path

import torch

from torch.utils.data import Dataset
from stripedhyena.tokenizer import CharLevelTokenizer
import logging


class GueDataset(Dataset):
    def __init__(
            self,
            dest_path: str,
            tokenizer: CharLevelTokenizer,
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
            texts = [d[0] for d in data]
            labels = [int(d[1]) for d in data]
        elif len(data[0]) == 3:
            # data is in the format of [text1, text2, label]
            logging.warning("Perform sequence-pair classification...")
            texts = [[d[0], d[1]] for d in data]
            labels = [int(d[2]) for d in data]
        else:
            raise ValueError("Data format not supported.")

        self.sequences = texts
        self.labels = torch.tensor(labels)
        self.tokenizer = tokenizer
        self.tokenizer.pad_token = "X"

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return {'seq': self.sequences[idx],
                'label': torch.LongTensor([self.labels[idx]]),
                "seq_id": self.tokenizer.tokenize(self.sequences[idx])}

    def collate_fn(self, batch_samples, prepend_bos: bool = True, tokenizer=CharLevelTokenizer(512)):
        if tokenizer is None:
            raise NotImplementedError(f"not provide tokenizer. {tokenizer}")
        seq_lengths = [len(seq["seq"]) for seq in batch_samples]
        max_seq_length = max(seq_lengths)

        # TODO 这里需要改成unsqueeze() 数据维度过于复杂
        input_ids = []
        targets = []
        for batch in batch_samples:
            target, seq = batch["label"], batch["seq"]
            padding = [tokenizer.pad_id] * (max_seq_length - len(seq))
            input_ids.append(
                torch.tensor(
                    ([tokenizer.eod_id] * int(prepend_bos)) + tokenizer.tokenize(seq) + padding,
                    dtype=torch.long,
                ).unsqueeze(0)
            )
            targets.append(torch.tensor(target).unsqueeze(0))

        input_ids = torch.cat(input_ids, dim=0)
        targets = torch.cat(targets, dim=0)

        return input_ids, targets


if __name__ == '__main__':
    data_path = ""
    dataset = GueDataset(
        dest_path=data_path,
        tokenizer=CharLevelTokenizer(512),
        dataset_name="H3",
        split="train",
    )
    it = iter(dataset)
    elem = next(it)
    print('elem[seq].shape', elem["seq"].shape)
    print(elem)

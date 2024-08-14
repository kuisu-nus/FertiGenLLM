import csv
import os.path
import random
from typing import List, Dict, Any

import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase, DataCollatorWithPadding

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
        self._data_collator = DataCollatorWithPadding(self.tokenizer)

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        seq = self.sequences[idx][:self.max_length]
        return {
            'labels': self.labels[idx],
            "input_ids": self.tokenizer(seq)["input_ids"]
        }

    def data_collator(self, features: List[Dict[str, Any]]):
        return self._data_collator(features)


class MultiTaskGueDataset(GueDataset):
    def __init__(
            self,
            dest_path: str,
            tokenizer: PreTrainedTokenizerBase,
            dataset_name: str = "H3",
            split: str = "train",
            max_length: int = 512,
            **kwargs
    ):
        super(MultiTaskGueDataset, self).__init__(
            dest_path=dest_path,
            tokenizer=tokenizer,
            dataset_name=dataset_name,
            split=split,
            max_length=max_length,
            **kwargs
        )

    def __getitem__(self, idx):
        seq = self.sequences[idx][:self.max_length]
        input_ids = self.tokenizer(seq)["input_ids"]
        # mlm_labels = None
        # if random.random() < 0.15:
        # input_ids, mlm_labels = self.mask_tokens(torch.tensor(input_ids), mlm_probability=0.15)
        return {
            'labels': {
                "gue_cls": self.labels[idx],
                # "seq_mlm": mlm_labels
            },
            "input_ids": input_ids
        }

    def data_collator(self, features: List[Dict[str, Any]]):
        # if random.random() < 0.15:
        max_length = max(len(f["input_ids"]) for f in features)
        input_ids = torch.zeros((len(features), max_length), dtype=torch.long)
        input_ids[:, :] = self.tokenizer.pad_token_id
        attention_mask = torch.zeros((len(features), max_length), dtype=torch.long)
        gue_cls = torch.tensor([f["labels"]["gue_cls"] for f in features], dtype=torch.long)

        for i, feature in enumerate(features):
            input_ids[i, :len(feature["input_ids"])] = torch.tensor(feature["input_ids"])
            attention_mask[i, :len(feature["input_ids"])] = 1

        seq_mlm_labels = None
        if random.random() < 0.15:
            input_ids, seq_mlm_labels = self.mask_tokens(input_ids)
            seq_mlm_labels *= attention_mask
            input_ids *= attention_mask

        return {"input_ids": input_ids, "attention_mask": attention_mask,
                "labels": {"gue_cls": gue_cls, "seq_mlm": seq_mlm_labels}}

    def mask_tokens(self, inputs: torch.Tensor, mlm_probability: float = 0.15):
        """Prepare masked token input/labels for MLM: 80% MASK, 10% random, 10% original
        https://blog.csdn.net/m0_37531129/article/details/103059207"""
        labels = inputs.clone()
        masked_indices = torch.bernoulli(torch.full(labels.shape, mlm_probability)).bool()

        # only compute loss on masked tokens
        labels[~masked_indices] = 0
        indices_replaced = torch.bernoulli(torch.full(labels.shape, 0.8)).bool() & masked_indices
        inputs[indices_replaced] = self.tokenizer.convert_tokens_to_ids(self.tokenizer.mask_token)

        indices_random = torch.bernoulli(torch.full(labels.shape, 0.5)).bool() & masked_indices & ~indices_replaced
        random_words = torch.randint(len(self.tokenizer), labels.shape, dtype=torch.long)
        inputs[indices_random] = random_words[indices_random]

        return inputs, labels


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

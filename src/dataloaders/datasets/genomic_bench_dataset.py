import torch
from random import random
import numpy as np
from pathlib import Path

from genomic_benchmarks.loc2seq import download_dataset
from genomic_benchmarks.data_check import is_downloaded
from transformers import PreTrainedTokenizerBase

from .evo_tokenizer import EvoCharLevelTokenizer

"""
Genomic Benchmarks Dataset, from:
https://github.com/ML-Bioinfo-CEITEC/genomic_benchmarks
"""


# helper functions
def exists(val):
    return val is not None


def identity(t):
    return t


def cast_list(t):
    return t if isinstance(t, list) else [t]


def coin_flip():
    return random() > 0.5


# genomic function transforms

seq_indices_embed = torch.zeros(256).long()
seq_indices_embed[ord('a')] = 0
seq_indices_embed[ord('c')] = 1
seq_indices_embed[ord('g')] = 2
seq_indices_embed[ord('t')] = 3
seq_indices_embed[ord('n')] = 4
seq_indices_embed[ord('A')] = 0
seq_indices_embed[ord('C')] = 1
seq_indices_embed[ord('G')] = 2
seq_indices_embed[ord('T')] = 3
seq_indices_embed[ord('N')] = 4
seq_indices_embed[ord('.')] = -1

one_hot_embed = torch.zeros(256, 4)
one_hot_embed[ord('a')] = torch.Tensor([1., 0., 0., 0.])
one_hot_embed[ord('c')] = torch.Tensor([0., 1., 0., 0.])
one_hot_embed[ord('g')] = torch.Tensor([0., 0., 1., 0.])
one_hot_embed[ord('t')] = torch.Tensor([0., 0., 0., 1.])
one_hot_embed[ord('n')] = torch.Tensor([0., 0., 0., 0.])
one_hot_embed[ord('A')] = torch.Tensor([1., 0., 0., 0.])
one_hot_embed[ord('C')] = torch.Tensor([0., 1., 0., 0.])
one_hot_embed[ord('G')] = torch.Tensor([0., 0., 1., 0.])
one_hot_embed[ord('T')] = torch.Tensor([0., 0., 0., 1.])
one_hot_embed[ord('N')] = torch.Tensor([0., 0., 0., 0.])
one_hot_embed[ord('.')] = torch.Tensor([0.25, 0.25, 0.25, 0.25])

reverse_complement_map = torch.Tensor([3, 2, 1, 0, 4]).long()


def torch_fromstring(seq_strs):
    batched = not isinstance(seq_strs, str)
    seq_strs = cast_list(seq_strs)
    np_seq_chrs = list(map(lambda t: np.fromstring(t, dtype=np.uint8), seq_strs))
    seq_chrs = list(map(torch.from_numpy, np_seq_chrs))
    return torch.stack(seq_chrs) if batched else seq_chrs[0]


def str_to_seq_indices(seq_strs):
    seq_chrs = torch_fromstring(seq_strs)
    return seq_indices_embed[seq_chrs.long()]


def str_to_one_hot(seq_strs):
    seq_chrs = torch_fromstring(seq_strs)
    return one_hot_embed[seq_chrs.long()]


# augmentations
string_complement_map = {'A': 'T', 'C': 'G', 'G': 'C', 'T': 'A', 'a': 't', 'c': 'g', 'g': 'c', 't': 'a'}


def string_reverse_complement(seq):
    rev_comp = ''
    for base in seq[::-1]:
        if base in string_complement_map:
            rev_comp += string_complement_map[base]
        # if bp not complement map, use the same bp
        else:
            rev_comp += base
    return rev_comp


def seq_indices_reverse_complement(seq_indices):
    complement = reverse_complement_map[seq_indices.long()]
    return torch.flip(complement, dims=(-1,))


def one_hot_reverse_complement(one_hot):
    *_, n, d = one_hot.shape
    assert d == 4, 'must be one hot encoding with last dimension equal to 4'
    return torch.flip(one_hot, (-1, -2))


class GenomicBenchmarkDataset(torch.utils.data.Dataset):
    '''
    Loop thru bed file, retrieve (chr, start, end), query fasta file for sequence.
    Returns a generator that retrieves the sequence.
    '''

    def __init__(
            self,
            split: str,
            dataset_name="human_nontata_promoters",
            dest_path=None,
            tokenizer: PreTrainedTokenizerBase = EvoCharLevelTokenizer(512),
            rc_aug=False,
            return_augs=False,
            return_mask=False,
            max_length: int = 512,
            **kwargs
    ):

        self.tokenizer = tokenizer
        self.return_augs = return_augs
        self.rc_aug = rc_aug
        self.return_mask = return_mask
        self.max_length = max_length

        if not is_downloaded(dataset_name, cache_path=dest_path):
            print("downloading {} to {}".format(dataset_name, dest_path))
            download_dataset(dataset_name, version=0, dest_path=dest_path)
        else:
            print("already downloaded {}-{}".format(split, dataset_name))

        # change "val" split to "test".  No val available, just test
        if split == "val":
            split = "test"

        # use Path object
        base_path = Path(dest_path) / dataset_name / split

        self.seqs = []
        self.labels = []
        label_mapper = {}

        for i, x in enumerate(base_path.iterdir()):
            label_mapper[x.stem] = i

        for label_type in label_mapper.keys():
            for path in (base_path / label_type).iterdir():
                with open(path, "r") as f:
                    content = f.read()
                self.seqs.append(content)
                self.labels.append(label_mapper[label_type])

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        seq = self.seqs[idx][:self.max_length]
        target = self.labels[idx]

        # apply rc_aug here if using
        if self.rc_aug and coin_flip():
            seq = string_reverse_complement(seq)

        seq_token = self.tokenizer(seq)
        seq_ids = seq_token["input_ids"]  # get input_ids
        seq_ids = torch.LongTensor(seq_ids)

        if self.return_mask:
            return {
                "seq_id": seq_ids,
                "labels": target,
                'mask': torch.BoolTensor(seq_token['attention_mask'])
            }
        else:
            return {"seq_id": seq_ids, "label": target, "input": seq}

    def collate_fn(self, batch_samples):
        input_ids, batch_label = [], []
        for sample in batch_samples:
            input_ids.append(sample['input_ids'])
            batch_label.append(sample['labels'])
        input_ids = torch.tensor(input_ids).long()
        targets = torch.tensor(batch_label).long()

        return {"input_ids": input_ids, "labels": targets}


if __name__ == '__main__':
    """Quick test loading dataset.
    
    example
    python -m src.dataloaders.datasets.genomic_bench_dataset
    
    """
    import rootutils

    rootutils.setup_root("/home/share/huadjyin/home/s_sukui/03_project/01_GeneLLM/genomicsLLM",
                         indicator=".project-root", pythonpath=True)

    from src.dataloaders.datasets.evo_tokenizer import EvoCharLevelTokenizer

    dest_path = "/home/share/huadjyin/home/s_liulin4/datasets/benchmarkData/Genomic_benchmarks"
    return_mask = True

    tokenizer = EvoCharLevelTokenizer(vocab_size=512)

    dataset = GenomicBenchmarkDataset(
        dataset_name="human_nontata_promoters",
        split='train',  #
        tokenizer=tokenizer,
        dest_path=dest_path,
        return_mask=return_mask,
    )

    it = iter(dataset)
    elem = next(it)
    print('elem[seq_id].shape', elem["seq_id"].shape)
    print(elem)

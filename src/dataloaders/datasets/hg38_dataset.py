import os.path
from random import random, randrange
from typing import List, Dict, Any

import pandas as pd
from pyfaidx import Fasta
from torch.utils.data import Dataset

from transformers import PreTrainedTokenizerBase, DataCollatorWithPadding, DataCollatorForLanguageModeling

from src.self_logger import logger

string_complement_map = {'A': 'T', 'C': 'G', 'G': 'C', 'T': 'A', 'a': 't', 'c': 'g', 'g': 'c', 't': 'a'}


def exists(val):
    return val is not None


def coin_flip():
    return random() > 0.5


def string_reverse_complement(seq):
    rev_comp = ''
    for base in seq[::-1]:
        if base in string_complement_map:
            rev_comp += string_complement_map[base]
        # if bp not complement map, use the same bp
        else:
            rev_comp += base
    return rev_comp


class FastaInterval:
    def __init__(
            self,
            *,
            fasta_file,
            shift_augs=(0, 100),
            rc_aug=False,
            pad_interval=False,
    ):
        assert os.path.exists(fasta_file), 'path to fasta file must exist'

        self.seqs = Fasta(str(fasta_file))
        # self.max_length = max_length # -1 for adding sos or eos token
        self.shift_augs = shift_augs
        self.rc_aug = rc_aug
        self.pad_interval = pad_interval

        # calc len of each chromosome in fasta file, store in dict
        self.chr_lens = {}

        for chr_name in self.seqs.keys():
            # remove tail end, might be gibberish code
            # truncate_len = int(len(self.seqs[chr_name]) * 0.9)
            # self.chr_lens[chr_name] = truncate_len
            self.chr_lens[chr_name] = len(self.seqs[chr_name])

    def __call__(self, chr_name, start, end, max_length, return_augs=False):
        """
        max_length passed from dataset, not from init
        """
        interval_length = end - start
        chromosome = self.seqs[chr_name]
        # chromosome_length = len(chromosome)
        chromosome_length = self.chr_lens[chr_name]

        if exists(self.shift_augs):
            min_shift, max_shift = self.shift_augs
            max_shift += 1

            min_shift = max(start + min_shift, 0) - start
            max_shift = min(end + max_shift, chromosome_length) - end

            rand_shift = randrange(min_shift, max_shift)
            start += rand_shift
            end += rand_shift

        left_padding = right_padding = 0

        # checks if not enough sequence to fill up the start to end
        if interval_length < max_length:
            extra_seq = max_length - interval_length

            extra_left_seq = extra_seq // 2
            extra_right_seq = extra_seq - extra_left_seq

            start -= extra_left_seq
            end += extra_right_seq

        if start < 0:
            left_padding = -start
            start = 0

        if end > chromosome_length:
            right_padding = end - chromosome_length
            end = chromosome_length

        # Added support!  need to allow shorter seqs
        if interval_length > max_length:
            end = start + max_length

        seq = str(chromosome[start:end])

        if self.rc_aug and coin_flip():
            seq = string_reverse_complement(seq)

        if self.pad_interval:
            seq = ('N' * left_padding) + seq + ('N' * right_padding)

        return seq


class Hg38Dataset(Dataset):
    def __init__(
            self,
            dest_path: str,
            fasta_file: str,
            tokenizer: PreTrainedTokenizerBase,
            dataset_name: str = "H3",
            split: str = "train",
            max_length: int = 1024,
            mlm=False,
            **kwargs
    ):
        super(Hg38Dataset, self).__init__()
        self.max_length = max_length
        # bed data from: https://storage.googleapis.com/basenji_barnyard2/sequences_human.bed
        data_path = os.path.join(dest_path, dataset_name + ".bed")
        assert os.path.exists(data_path), f"Data path {data_path} does not exist."

        df_raw = pd.read_csv(str(data_path), sep='\t', names=['chr_name', 'start', 'end', 'split'])
        self.df_seq = df_raw[df_raw['split'] == split]

        # fasta from: https://storage.googleapis.com/basenji_barnyard2/hg38.ml.fa.gz
        self.fasta = FastaInterval(
            fasta_file=fasta_file,
        )

        if tokenizer.pad_token is None:
            tokenizer.pad_token = "N"
            tokenizer.pad_token_id = 1
            logger.info("add pad_token ({N:1}) to tokenizer")
        if tokenizer.eos_token is None:
            # FOR EvoTokenizer
            tokenizer.eos_token = "<"
            logger.info("add eos_token '<' to tokenizer")
        if tokenizer.bos_token is None:
            tokenizer.bos_token = ">"
            logger.info("add eos_token '>' to tokenizer")
        self.tokenizer: PreTrainedTokenizerBase = tokenizer
        self._data_collator = DataCollatorForLanguageModeling(self.tokenizer, mlm=mlm)

    def __len__(self):
        return len(self.df_seq)

    def __getitem__(self, idx):
        row = self.df_seq.iloc[idx]
        # row = (chr, start, end, split)
        chr_name, start, end = (row[0], row[1], row[2])
        seq = self.fasta(chr_name, start, end, max_length=self.max_length)

        seq_ids = self.tokenizer(seq)["input_ids"]
        # TODO add EOS and BOS token

        return {
            'labels': seq_ids,
            "input_ids": seq_ids,
        }

    def data_collator(self, features: List[Dict[str, Any]]):
        return self._data_collator(features)

import os.path
import sys
import unittest

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


class TestData(unittest.TestCase):

    def test_evocharleveltokenizer(self):
        from src.dataloaders.datasets.evo_tokenizer import EvoCharLevelTokenizer

        tokenizer = EvoCharLevelTokenizer(vocab_size=512)
        print("vocab_size: ", tokenizer.vocab_size)
        seq = tokenizer.tokenize("AGCT")
        print("AGCT tokenizer: ", seq)

        tokens = tokenizer.tokenize_batch(["AGCT", "AGCT"])
        print("tokens: ", tokens)

    def test_dataloader_genomic_benchmark(self):
        from src.dataloaders.datasets.evo_tokenizer import EvoCharLevelTokenizer
        from src.dataloaders.datasets.genomic_bench_dataset import GenomicBenchmarkDataset

        dest_path = "/home/share/huadjyin/home/s_liulin4/datasets/benchmarkData/Genomic_benchmarks"
        data_name = "human_nontata_promoters"
        tokenizer = EvoCharLevelTokenizer(vocab_size=512)
        dataset = GenomicBenchmarkDataset(
            dataset_name=data_name,
            split='train',  #
            tokenizer=tokenizer,
            dest_path=dest_path,
            return_mask=True,
        )
        print(f"{data_name} size: {len(dataset)}")
        labels_df = pd.DataFrame(dataset.all_labels, columns=['label'])
        print(labels_df['label'].value_counts())
        it = iter(dataset)
        elem = next(it)
        print('elem[seq_id].shape', elem["seq_id"].shape)
        print(elem)

    def test_dataloader_gue(self):
        from stripedhyena.tokenizer import CharLevelTokenizer
        import numpy as np

        from src.dataloaders.datasets.gue_dataset import GueDataset

        dest_path = "/home/share/huadjyin/home/s_liulin4/datasets/benchmarkData/DNABERT_GUE/GUE/EMP"
        data_name = "H3"
        dataset = GueDataset(
            dest_path=dest_path,
            tokenizer=CharLevelTokenizer(512),
            dataset_name=data_name,
            split="train",
        )
        print(f"{data_name} size: {len(dataset)}")
        labels_df = pd.DataFrame(dataset.labels, columns=['label'])
        print(labels_df['label'].value_counts())
        it = iter(dataset)
        elem = next(it)
        print('elem[seq] size: ', len(elem["seq"]))
        print(elem)

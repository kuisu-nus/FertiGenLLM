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
        ds = GenomicBenchmarkDataset(
            dataset_name=data_name,
            max_length=300,
            use_padding=True,
            split='train',  #
            tokenizer=tokenizer,
            tokenizer_name='char',
            dest_path=dest_path,
            return_mask=True,
            add_eos=True,
        )
        print(f"{data_name} size: {len(ds)}")
        labels_df = pd.DataFrame(ds.all_labels, columns=['label'])
        print(labels_df['label'].value_counts())
        it = iter(ds)
        elem = next(it)
        print('elem[seq_id].shape', elem["seq_id"].shape)
        print(elem)

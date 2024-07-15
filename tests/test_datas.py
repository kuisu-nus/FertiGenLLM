import os.path
import sys
import unittest
import logging

import pandas as pd
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


class TestData(unittest.TestCase):

    def test_evocharleveltokenizer(self):
        # test_datas.TestData.test_evocharleveltokenizer
        from src.dataloaders.datasets.evo_tokenizer import EvoCharLevelTokenizer

        tokenizer = EvoCharLevelTokenizer(vocab_size=512)
        print("vocab_size: ", tokenizer.vocab_size)
        seq = ["AGCT", "AGC"]
        print("AGCT tokenizer: ", seq)
        tokenizer.pad_token = "X"

        tokens = tokenizer.batch_encode_plus(seq, max_length=1, padding="max_length")["input_ids"]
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
        labels_df = pd.DataFrame(dataset.labels, columns=['label'])
        print(labels_df['label'].value_counts())
        it = iter(dataset)
        elem = next(it)
        print('elem[seq_id].shape', elem["input_ids"].shape)
        print(elem)

    def test_dataloader_gue(self):
        # test_datas.TestData.test_dataloader_gue
        from src.dataloaders.datasets.evo_tokenizer import EvoCharLevelTokenizer
        from src.dataloaders.datasets.gue_dataset import GueDataset

        dest_path = "/home/share/huadjyin/home/s_liulin4/datasets/benchmarkData/DNABERT_GUE/GUE/EMP"
        data_name = "H3"
        dataset = GueDataset(
            dest_path=dest_path,
            tokenizer=EvoCharLevelTokenizer(512),
            dataset_name=data_name,
            split="train",
        )
        print(f"{data_name} size: {len(dataset)}")
        labels_df = pd.DataFrame(dataset.labels, columns=['labels'])
        print(labels_df['labels'].value_counts())
        self.loader_data(dataset, batch_size=2)

    def test_probiotics_data_process(self):
        # test_datas.TestData.test_probiotics_data_process
        pbt_path = "/home/share/huadjyin/home/s_kangqiang/Data/Probiotics/Backups_of_processing_data/train/Cut_training_data/"
        save_path = "/home/share/huadjyin/home/s_sukui/02_data/07_genomics_data/Probiotics/classify/split_500"
        from src.dataloaders.datasets.probiotics_dataset import ProbioticsDataProcess

        pbt_dp = ProbioticsDataProcess()
        pbt_dp.probiotics_data_process(pbt_path, save_path)
        # pbt_dp.split_data(os.path.join(save_path, "classify"))

    def test_probiotics_single_sample_data(self):
        # test_datas.TestData.test_probiotics_single_sample_data
        pbt_path = "/home/share/huadjyin/home/s_sukui/03_project/01_GeneLLM/genomicsLLM/outputs/TSNE_analysis/test_RCtrlB_GPB_predict_NTForClassifier/"
        save_path = "/home/share/huadjyin/home/s_sukui/02_data/07_genomics_data/Probiotics/tmps"
        from src.dataloaders.datasets.probiotics_dataset import ProbioticsDataProcess

        pbt_dp = ProbioticsDataProcess()
        pbt_dp.probiotics_single_sample_data(pbt_path, save_path, len_bound=None, num_bound=None, name="predict_pkls")

    def test_split_data_with_seq_sample(self):
        # test_datas.TestData.test_split_data_with_seq_sample
        from src.dataloaders.datasets.probiotics_dataset import ProbioticsDataProcess

        dir_group_path = "/home/share/huadjyin/home/s_sukui/02_data/07_genomics_data/Probiotics/tmps/samples"
        save_pkl_path = "/home/share/huadjyin/home/s_sukui/02_data/07_genomics_data/Probiotics/tmps/test"
        save_sample_path = "/home/share/huadjyin/home/s_sukui/02_data/07_genomics_data/Probiotics/tmps/seqs"

        os.makedirs(save_pkl_path, exist_ok=True)
        os.makedirs(save_sample_path, exist_ok=True)
        pbt_dp = ProbioticsDataProcess()
        # pbt_dp.probiotics_data_process(pbt_path, save_path)
        pbt_dp.split_data_with_seq_sample(
            dir_path=dir_group_path,
            positive_groups=["PGB"],
            negative_groups=["PGB"],
            save_pkl_dir=save_pkl_path,
            save_sample_dir=save_sample_path
        )

    def test_probiotic_dataset(self):
        # test_datas.TestData.test_probiotic_dataset
        from src.dataloaders.datasets.probiotics_dataset import ProbioticDataset
        from src.dataloaders.datasets.evo_tokenizer import EvoCharLevelTokenizer

        dest_path = "/home/share/huadjyin/home/s_sukui/02_data/07_genomics_data/Probiotics"
        data_name = "GPB"
        dataset = ProbioticDataset(dest_path=dest_path, tokenizer=EvoCharLevelTokenizer(512), dataset_name=data_name,
                                   split="train")
        print(f"{data_name} size: {len(dataset)}")
        self.loader_data(dataset, batch_size=2)

    def test_probiotic_integration_dataset(self):
        # test_datas.TestData.test_probiotic_integration_dataset
        from src.dataloaders.datasets.probiotics_dataset import ProbioticIntegrationDataset

        dest_path = "/home/share/huadjyin/home/s_sukui/02_data/07_genomics_data/Probiotics/integrations/nt_lora"
        data_name = "RCtrlB_GPB"
        dataset = ProbioticIntegrationDataset(
            dest_path=dest_path,
            dataset_name=data_name,
            split="train")
        print(f"{data_name} size: {len(dataset)}")
        self.loader_data(dataset, batch_size=4)

    def test_read_pkl(self):
        # test_datas.TestData.test_read_pkl
        import pickle

        pkl_path = "/home/share/huadjyin/home/s_sukui/liner/data/model_predict/NT/test_predict_NTLoraForClassifier/pickles/CNGBCC2220291a.filter500.pkl"
        train_path = "/home/share/huadjyin/home/s_sukui/02_data/07_genomics_data/Probiotics/ORF/RCtrlPGB_GPB/predict_task/NT_lora/val.txt"
        with open(train_path, 'r') as f:
            pkl_paths = [pkl_path.strip() for pkl_path in f.readlines()]
        for pkl_path in pkl_paths:
            with open(pkl_path, 'rb') as f:
                data = pickle.load(f)
                print(os.path.basename(pkl_path))
                print(data["seqs_labels"])

    @staticmethod
    def loader_data(dataset, batch_size=1):
        train_loader = DataLoader(
            dataset=dataset,
            batch_size=batch_size,
            collate_fn=dataset.data_collator,
        )
        for i, sample in enumerate(train_loader):
            print(f'#############{i}###################################')
            input_ids, batch_label = sample["inputs_embeds"], sample["labels"]
            print('inputs shape: ', input_ids.shape)
            print('inputs: ', input_ids)
            print(f'label shape: ', batch_label.shape)
            print(f'label: ', batch_label)

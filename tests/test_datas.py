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
        '''
        output:
        /RCtrlPGB_GPB/sample_task/GPB.txt
        /RCtrlPGB_GPB/sample_task/PGB.txt
        /RCtrlPGB_GPB/sample_task/RCtrlB.txt
        '''
        pbt_path = "/home/share/huadjyin/home/s_kangqiang/Data/Plant_Soil_Probiotics/Preprocessing_ORF/Growth-promoting_Bacteria/"
        save_path = "/home/share/huadjyin/home/sunhaotong/trash/Probiotics/Unfilter_ORF_RCtrlPGB_GPB/seq_task/"
        from src.dataloaders.datasets.probiotics_dataset import ProbioticsDataProcess

        pbt_dp = ProbioticsDataProcess()
        pbt_dp.probiotics_data_process(num_bound=None, len_bound=None, dest_path=pbt_path, save_path=save_path)


        # pbt_dp.split_data(os.path.join(save_path, "classify"))

    def test_probiotics_single_sample_data(self):
        # python -m unittest test_datas.TestData.test_probiotics_single_sample_data
        '''
        output:
        /RCtrlPGB_GPB/sample_task/GPB/*.txt
        /RCtrlPGB_GPB/sample_task/PGB/*.txt
        '''
        pbt_path = "/home/share/huadjyin/home/s_kangqiang/Data/Plant_Soil_Probiotics/Preprocessing_ORF/Pathogenic_Bacteria/"
        save_path = "/home/share/huadjyin/home/sunhaotong/trash/Probiotics/Unfilter_ORF_RCtrlPGB_GPB/sample_task/PGB/"
        from src.dataloaders.datasets.probiotics_dataset import ProbioticsDataProcess

        pbt_dp = ProbioticsDataProcess()
        # sample_num = 400
        # 注意样本要不要过滤，如果不过滤，需要设置num_bound=None, len_bound=None
        # pbt_dp.probiotics_single_sample_data(pbt_path, save_path, len_bound=None, num_bound=None, name="*")
        pbt_dp.probiotics_single_sample_data(num_bound=None, len_bound=None, dest_path=pbt_path, save_path=save_path, name="*")

    def test_get_species_txt_from_sample_txt(self):

        # python -m unittest test_datas.TestData.test_get_species_txt_from_sample_txt
        '''
        output:
        /RCtrlPGB_GPB/sample_task/GPB.txt
        /RCtrlPGB_GPB/sample_task/PGB.txt
        /RCtrlPGB_GPB/sample_task/RCtrlB.txt
        '''
        sample_txt_path = "/home/share/huadjyin/home/s_sukui/02_data/07_genomics_data/Probiotics/ORF/GPB400_PGB_CtrlB305/sample_task/Ctrl305/"
        species_txt_path = "/home/share/huadjyin/home/s_sukui/02_data/07_genomics_data/Probiotics/ORF/GPB400_PGB_CtrlB305/seq_task/"
        from src.dataloaders.datasets.probiotics_dataset import ProbioticsDataProcess

        pbt_dp = ProbioticsDataProcess()
        pbt_dp.get_species_txt_from_sample_txt(sample_txt_path, species_txt_path)

    def test_split_data_with_seq_sample(self):
        # python -m unittest test_datas.TestData.test_split_data_with_seq_sample
        '''
        output:
        /RCtrlPGB_GPB/sample_task/train
        /RCtrlPGB_GPB/sample_task/val
        /RCtrlPGB_GPB/sample_task/test
        /RCtrlPGB_GPB/seq_task/train.txt
        /RCtrlPGB_GPB/seq_task/val.txt
        /RCtrlPGB_GPB/seq_task/test.txt
        '''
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
            positive_groups=["GPB"],
            negative_groups=["PGB", "RCtrlB"],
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

        pkl_path = "/home/share/huadjyin/home/s_sukui/liner/data/model_results/Probiotic/NT/val_classifier_NTLoraForClassifier/pickles/GCA_905331265.2.pkl"
        with open(pkl_path, 'rb') as f:
            data = pickle.load(f)
            print(data.keys())
            print(len(data["seqs_labels"]))
            print(len(data["model_predict"]['embedding'][0]))


    def test_output_csv_from_pkls(self):
        # test_datas.TestData.test_output_csv_from_pkls
        import pickle
        import pandas as pd
        import glob

        pkl_dir = "/home/share/huadjyin/home/s_sukui/03_project/01_GeneLLM/genomicsLLM/outputs/Integration/Evals/NT_NT_Integration_NT_ORF_NTForClassifier_NTForClassifier/pickles/"
        output_dir = "/home/share/huadjyin/home/s_sukui/03_project/01_GeneLLM/genomicsLLM/outputs/Integration/Evals/NT_NT_Integration_NT_ORF_NTForClassifier_NTForClassifier/pickles/"

        pkl_paths = glob.glob(os.path.join(pkl_dir, "*.pkl"))
        df_predict_merge = pd.DataFrame()
        df_metric_merge = pd.DataFrame()
        for pkl_path in pkl_paths:
            with open(pkl_path, 'rb') as f:
                data = pickle.load(f)
            pkl_name = os.path.basename(pkl_path).split(".")[0]
            pkl_names = [os.path.basename(i.strip()) for i in data["seqs_paths"]]
            labels = [pkl_name] * len(pkl_names)
            predict_infos = {
                "name": pkl_names,
                "seqs_labels": data["seqs_labels"],
                "prob_1": data["model_predict"]["prob_1"],
                "label": labels,
            }
            df_predict = pd.DataFrame(predict_infos)
            df_predict.sort_values(by="name", ascending=False, inplace=True)
            df_predict_merge = pd.concat([df_predict_merge, df_predict], axis=0)

            metric_names, metric_values = [], []
            for metric_name, metric_value in data["model_predict"]["metrics"].items():
                metric_names.append(metric_name)
                metric_values.append(metric_value)
            metric_infos = {
                "metric_name": metric_names,
                "metric_value": metric_values,
                "label": [pkl_name] * len(metric_names)
            }
            df_metric = pd.DataFrame(metric_infos)
            df_metric.sort_values(by="metric_name", ascending=False, inplace=True)
            df_metric_merge = pd.concat([df_metric_merge, df_metric], axis=0)

        df_predict_merge.to_csv(os.path.join(output_dir, "predict_merge.csv"), index=False)
        df_metric_merge.to_csv(os.path.join(output_dir, "metric_merge.csv"), index=False)
        print("output path: ", os.path.join(output_dir, "predict_merge.csv"))

    def test_merge_pkls(self):
        # test_datas.TestData.test_merge_pkls

        orf_dir = "/home/share/huadjyin/home/s_sukui/02_data/07_genomics_data/Probiotics/ORF/RCtrlPGB_GPB/predict_task/NT_lora"
        split_dir = "/home/share/huadjyin/home/s_sukui/02_data/07_genomics_data/Probiotics/integrations/nt_lora/RCtrlB_GPB"
        save_dir = "/home/share/huadjyin/home/s_sukui/02_data/07_genomics_data/Probiotics/ORF/RCtrlPGB_GPB/predict_task/NT_lora_Split500_ORF_RD"

        for name in ["train.txt", "test.txt", "val.txt"]:
            orf_path = os.path.join(orf_dir, name)
            split_path = os.path.join(split_dir, name)

            with open(orf_path, 'r') as f:
                orf_list = [orf.strip() for orf in f.readlines()]
                _orf_list = [os.path.basename(orf).split("predict_")[-1].split(".pkl")[0] for orf in orf_list]
            with open(split_path, 'r') as f:
                split_list = [split.strip() for split in f.readlines()]
                _split_list = [os.path.basename(split).split("predict_")[-1].split("_500_no_lap.pkl")[0] for split in
                               split_list]

            other_split = []
            for orf, _orf in zip(orf_list, _orf_list):
                if _orf in _split_list:
                    split_list.append(orf)
                else:
                    other_split.append(orf)

            print(f"{name} len split_list: {len(split_list)}")
            print(f"{name} len other_list: {len(other_split)}")
            with open(os.path.join(save_dir, name), 'w') as f:
                f.write("\n".join(split_list))

    def test_hg38_dataset(self):
        # test_datas.TestData.test_hg38_dataset
        from src.dataloaders.datasets.hg38_dataset import Hg38Dataset
        from src.dataloaders.datasets.evo_tokenizer import EvoCharLevelTokenizer

        dest_path = "/home/share/huadjyin/home/s_sukui/03_project/01_GeneLLM/hyena-dna/data/hg38"
        fasta_path = "/home/share/huadjyin/home/s_sukui/03_project/01_GeneLLM/hyena-dna/data/hg38/hg38.ml.fa"
        data_name = "human-sequences"
        dataset = Hg38Dataset(
            dest_path=dest_path,
            fasta_file=fasta_path,
            tokenizer=EvoCharLevelTokenizer(512),
            dataset_name=data_name,
            split="train",
            max_length=512
        )
        print(f"{data_name} size: {len(dataset)}")

        self.loader_data(dataset, batch_size=2)

    def test_get_predict_output_txt(self):
        # python -m unittest test_datas.TestData.test_split_predict

        # dest_path：保存train.txt\dev.txt\test.txt文件的路径
        dest_path = "/home/share/huadjyin/home/sunhaotong/trash/predict_task/ORF/PGB_GPB_80/NT/"
        # predict_output_path：某模型保存predict output的路径
        predict_output_path = "/home/share/huadjyin/home/s_sukui/liner/data/model_results/Probiotic/NT/"
        # 如果dest_path路径下没有train.txt\dev.txt\test.txt文件，则生成
        if os.path.exists(os.path.join(dest_path, 'train.txt')) is False:
            print(f".txt file does not exist in dest_path:{dest_path}")
            from src.dataloaders.datasets.probiotics_dataset import ProbioticsDataProcess
            pbt_dp = ProbioticsDataProcess()
            pbt_dp.get_predict_output_txt(predict_output_path=predict_output_path, save_path=dest_path)

    @staticmethod
    def loader_data(dataset, batch_size=1):
        train_loader = DataLoader(
            dataset=dataset,
            batch_size=batch_size,
            collate_fn=dataset.data_collator,
        )
        for i, sample in enumerate(train_loader):
            print(f'#############{i}###################################')
            input_ids, batch_label = sample["input_ids"], sample["labels"]
            print('inputs shape: ', input_ids.shape)
            print(f'label shape: ', batch_label.shape)
            print(f'inputs: ', input_ids)
            print(f'label: ', batch_label)
            break


class TestMaskData(unittest.TestCase):
    def setUp(self) -> None:
        self.device = "cuda:0"
        pass

    def test_dataset_gue_mask(self):
        # test_datas.TestMaskData.test_dataset_gue_mask
        from transformers import DataCollatorForLanguageModeling

        from src.dataloaders.datasets.gue_dataset import GueDataset
        from src.models.nucleotide_transformer import NTLoraForClassifier

        dest_path = "/home/share/huadjyin/home/s_liulin4/datasets/benchmarkData/DNABERT_GUE/GUE/EMP"
        data_name = "H3"
        pretrained_model_name_or_path = "/home/share/huadjyin/home/yinpeng/ljl/NT_space/models/50M_multi_species_v2"

        model = NTLoraForClassifier(
            pretrained_model_name_or_path,
            hidden_size=None,
            device=self.device
        )
        tokenizer = model.embedding.get_tokenizer

        dataset = GueDataset(
            dest_path=dest_path,
            tokenizer=tokenizer,
            dataset_name=data_name,
            split="train",
        )
        data_collator = DataCollatorForLanguageModeling(dataset.tokenizer)
        dataset.data_collator = data_collator
        self.loader_data(dataset, batch_size=2)

    @staticmethod
    def loader_data(dataset, batch_size=1):
        train_loader = DataLoader(
            dataset=dataset,
            batch_size=batch_size,
            collate_fn=dataset.data_collator,
        )
        for i, sample in enumerate(train_loader):
            print(f'#############{i}###################################')
            input_ids, batch_label = sample["input_ids"], sample["labels"]
            print('inputs shape: ', input_ids.shape)
            print('inputs: ', input_ids)
            print(f'label shape: ', batch_label.shape)
            print(f'label: ', batch_label)

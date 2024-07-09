import glob
import os.path
import pickle
import random
from multiprocessing import Pool
from typing import List, Optional, Dict, Any

import numpy as np
import pandas as pd
import torch
import tqdm
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase, DataCollatorWithPadding

from src.self_logger import logger


class ProbioticDataset(Dataset):
    def __init__(
            self,
            dest_path: str,
            tokenizer: PreTrainedTokenizerBase,
            dataset_name: str = "FB",
            split: str = "train",
            max_length: int = 512,
            seed: int = 42,
            **kwargs
    ):
        super(ProbioticDataset, self).__init__()
        np.random.seed(seed)
        random.seed(seed)

        data_path = os.path.join(dest_path, dataset_name, split + ".txt")
        assert os.path.exists(data_path), f"Data path {data_path} does not exist."

        with open(data_path, "r") as f:
            data = f.read().split("\n")

        self.sequences = data
        self.max_length = max_length
        self.labels = None
        self.tokenizer: PreTrainedTokenizerBase = tokenizer
        self.tokenizer.pad_token = "X"
        self._data_collator = DataCollatorWithPadding(self.tokenizer)

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        with open(self.sequences[idx], "rb") as f:
            data = pickle.load(f)

        seq = data["seq"][:self.max_length]
        return {
            'labels': data["label"],
            "input_ids": self.tokenizer(seq)["input_ids"],
        }

    def data_collator(self, features: List[Dict[str, Any]]):
        return self._data_collator(features)


class ProbioticIntegrationDataset(Dataset):
    def __init__(
            self,
            dest_path: str,
            tokenizer: Optional[PreTrainedTokenizerBase] = None,
            dataset_name: str = "RCtrlGPB",
            split: str = "train",
            max_length: int = 512,
            seed: int = 42,
            **kwargs
    ):
        super(ProbioticIntegrationDataset, self).__init__()

        data_path = os.path.join(dest_path, dataset_name, f"{split}.txt")
        assert os.path.exists(data_path), f"dataset not found: {data_path}"

        with open(data_path, "r") as f:
            data = f.readlines()

        self.sequences = data
        self.max_length = max_length
        self.tokenizer = tokenizer
        self.labels = None
        self.pad_id = 0

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        with open(self.sequences[idx].strip(), "rb") as f:
            data = pickle.load(f)
        # NOTE: 有两个版本的pkl格式，过渡阶段做一下兼容
        if "embedding" in data():
            embedding = data["embedding"]
            labels = data["labels"]
        elif "model_predict" in data:
            embedding = data["model_predict"]["embedding"]
            labels = data["seqs_labels"]
        else:
            raise ValueError("No embedding or model_predict in data")

        embedding = np.array(embedding, dtype=np.float32)
        if embedding.shape[0] > self.max_length:
            choice = np.random.choice(embedding.shape[0], self.max_length, replace=False)
            embedding = embedding[choice]
        # embedding = np.expand_dims(embedding, axis=0)
        return {
            # "input_ids": None,
            "inputs_embeds": embedding,
            "labels": labels[0]
        }

    @staticmethod
    def data_collator(features: List[Dict[str, Any]]):
        inputs_embeds, batch_label, attention_mask = [], [], []
        max_seq_length = max([len(s['inputs_embeds']) for s in features])
        hidden_size = len(features[0]['inputs_embeds'][0])

        for sample in features:
            input_embed = np.zeros((max_seq_length, hidden_size), dtype=np.float32)
            seq_embeds = sample['inputs_embeds']
            mask = [1] * len(seq_embeds) + [0] * (max_seq_length - len(seq_embeds))
            attention_mask.append(mask)
            input_embed[:len(seq_embeds)] = seq_embeds
            inputs_embeds.append(input_embed)
            batch_label.append(sample['labels'])
        inputs_embeds, batch_label, attention_mask = np.array(inputs_embeds), np.array(batch_label), np.array(
            attention_mask)
        inputs_embeds = torch.tensor(inputs_embeds)
        targets = torch.tensor(batch_label).long()
        attention_mask = torch.tensor(attention_mask).long()

        return {"inputs_embeds": inputs_embeds, "labels": targets, "attention_mask": attention_mask}


class ProbioticsDataProcess:
    def __init__(self, seed=42):
        self.seed = seed
        self._set_random_seed(self.seed)

    @staticmethod
    def _set_random_seed(seed):
        random.seed(seed)
        np.random.seed(seed)

    def probiotics_data_process(self, dest_path: str, save_path: str):
        """每个类型各取nums"""
        assert os.path.exists(dest_path), f"{dest_path} is not exits"
        if not os.path.exists(save_path):
            os.makedirs(save_path, exist_ok=True)

        gpb_pkl_path = glob.glob(os.path.join(dest_path, "growth-promoting_bacterium", "*_500_no_lap", "*.pkl"))
        self.write_txt(gpb_pkl_path, save_dir=save_path, name="GPB.txt")
        logger.info(f"gpb_pkl_path nums: {len(gpb_pkl_path)}")

        pgb_pkl_path = glob.glob(os.path.join(dest_path, "pathogenic_bacterium", "*_500_no_lap", "*.pkl"))
        self.write_txt(pgb_pkl_path, save_dir=save_path, name="PGB.txt")
        logger.info(f"pgb_pkl_path nums: {len(pgb_pkl_path)}")

        pgb_pkl_path = glob.glob(os.path.join(dest_path, "700genomics", "*_500_no_lap", "*.pkl"))
        self.write_txt(pgb_pkl_path, save_dir=save_path, name="CtrlB.txt")
        logger.info(f"CtrlB_pkl_path nums: {len(pgb_pkl_path)}")

        pgb_pkl_path = glob.glob(os.path.join(dest_path, "700lowgenomics", "*_500_no_lap", "*.pkl"))
        self.write_txt(pgb_pkl_path, save_dir=save_path, name="RCtrlB.txt")
        logger.info(f"Rank_CtrlB_pkl_path nums: {len(pgb_pkl_path)}")

        bcb_pkl_path = glob.glob(os.path.join(dest_path, "biocontrol_bacterium", "*_500_no_lap", "*.pkl"))
        self.write_txt(bcb_pkl_path, save_dir=save_path, name="BCB.txt")
        logger.info(f"bcb_pkl_path nums: {len(bcb_pkl_path)}")

    def probiotics_single_sample_data(
            self,
            dest_path: str,
            save_path: str,
            name: str = "*",
            num_lower_bound: int = 3000,
            num_upper_bound: int = 7000,
            len_lower_bound: int = 100,
            len_upper_bound: int = 2500,
    ):
        """按照样本名称进行采样"""

        def filter_pkl(pkl: str):
            with open(pkl, "rb") as f:
                data = pickle.load(f)
            flag = len(data["Seq"]) < len_lower_bound or len(data["Seq"]) > len_upper_bound
            if flag:
                return None
            else:
                return pkl

        assert os.path.exists(dest_path), f"{dest_path} is not exits"
        os.makedirs(save_path, exist_ok=True)

        file_dirs = glob.glob(os.path.join(dest_path, name))
        logger.info(f"find {len(file_dirs)} samples")
        for file_dir in file_dirs:
            pkl_path = glob.glob(os.path.join(f"{file_dir}", "*.pkl"))
            # filter sample by orf nums
            if len(pkl_path) < num_lower_bound or len(pkl_path) > num_upper_bound:
                continue
            save_name = os.path.basename(file_dir) + ".txt"

            pool = Pool(10)  # use multi-process to speed up
            valid_pkl = []
            for pkl in pkl_path:
                valid_pkl.append(pool.apply_async(filter_pkl, args=(pkl,)))
            pool.close()
            pool.join()
            pkl_path = [pkl.get() for pkl in valid_pkl if pkl.get() is not None]
            logger.info(f"find {len(pkl_path)} samples from {file_dir}")

            self.write_txt(pkl_path, save_dir=save_path, name=save_name)

            logger.info(f"{name}_path nums: {len(pkl_path)}")

    def probiotics_data_process_with_name(self, dest_path: str, glob_name: str, save_path: str):
        """将某个样本的所有片段的pkl保存到一个txt文件中"""
        assert os.path.exists(dest_path), f"{dest_path} is not exits"
        if not os.path.exists(save_path):
            os.makedirs(save_path, exist_ok=True)

        gpb_pkl_path = glob.glob(os.path.join(dest_path, "促生细菌_unzipped", "*_1500_no_lap", f"{glob_name}*.pkl"))
        if len(gpb_pkl_path):
            self.write_txt(gpb_pkl_path, save_dir=save_path, name=f"{glob_name}.txt")
            logger.info(f"{glob_name} nums: {len(gpb_pkl_path)}")

        pgb_pkl_path = glob.glob(os.path.join(dest_path, "病原细菌信息_unzipped", "*_1500_no_lap", f"{glob_name}*.pkl"))
        if len(pgb_pkl_path):
            self.write_txt(pgb_pkl_path, save_dir=save_path, name=f"{glob_name}.txt")
            logger.info(f"{glob_name} nums: {len(pgb_pkl_path)}")

        bcb_pkl_path = glob.glob(os.path.join(dest_path, "生防细菌_unzipped", "*_1500_no_lap", f"{glob_name}*.pkl"))
        if len(bcb_pkl_path):
            self.write_txt(bcb_pkl_path, save_dir=save_path, name=f"{glob_name}.txt")
            logger.info(f"{glob_name} nums: {len(bcb_pkl_path)}")

    @staticmethod
    def write_txt(data: list, save_dir: str, name: str):
        assert os.path.exists(save_dir), f"{save_dir} is not exit."
        path = os.path.join(save_dir, name)
        with open(path, "w", encoding="utf8") as f:
            f.write("\n".join(data))

    def split_data_with_seq_sample(
            self, dir_path: str,
            positive_groups: list,
            negative_groups: list,
            save_pkl_dir: str,
            save_sample_dir: str,
            max_val_nums: int = 25000,
    ):
        """split data to train: val: test=8: 1: 1 by sample level"""
        os.path.exists(dir_path), f"{dir_path} is not exit."
        os.path.exists(save_pkl_dir), f"{save_pkl_dir} is not exit."
        os.path.exists(save_sample_dir), f"{save_sample_dir} is not exit."

        # positive groups
        df_positives, df_negatives = pd.DataFrame(), pd.DataFrame()
        for name in positive_groups:
            assert os.path.exists(os.path.join(dir_path, name)), f"{name} is not exit."
            with open(os.path.join(dir_path, name)) as f:
                positive_pkls = f.read().split("\n")
                positive_names = [os.path.basename(os.path.dirname(i).strip()) for i in positive_pkls]
                df_positive = pd.DataFrame({"pkl": positive_pkls, "name": positive_names})
                df_positives = pd.concat([df_positives, df_positive], axis=0)

        # negative groups
        for name in negative_groups:
            assert os.path.exists(os.path.join(dir_path, name)), f"{name} is not exit."
            with open(os.path.join(dir_path, name)) as f:
                negative_pkls = f.read().split("\n")
                negatives_names = [os.path.basename(os.path.dirname(i).strip()) for i in negative_pkls]
                df_negative = pd.DataFrame({"pkl": negative_pkls, "name": negatives_names})
                df_negatives = pd.concat([df_negatives, df_negative], axis=0)

        df_positives.sample(frac=1, random_state=self.seed, replace=True)
        df_negatives.sample(frac=1, random_state=self.seed, replace=True)
        df_merge = pd.concat([df_positives, df_negatives], axis=0)

        pst_uni_name = list(set(df_positives["name"]))
        ngt_uni_name = list(set(df_negatives["name"]))

        # NOTE: Try to balance the positive and negative samples
        sample_nums = int((len(pst_uni_name) + len(ngt_uni_name)) / 2)
        test_nums = int(sample_nums * 0.1)
        test_names = pst_uni_name[:test_nums] + ngt_uni_name[:test_nums]
        val_nums = min(int(sample_nums * 0.1), max_val_nums)  # 避免验证集过大，导致训练时间过长, 与康博讨论过
        val_names = pst_uni_name[test_nums:test_nums + val_nums] + ngt_uni_name[test_nums:test_nums + val_nums]
        train_names = pst_uni_name[test_nums + val_nums:] + ngt_uni_name[test_nums + val_nums:]

        # save pkl level
        test = df_merge.loc[df_merge["name"].isin(test_names)].to_dict(orient="list")["pkl"]
        self.write_txt(test, save_pkl_dir, name="test.txt")
        logger.info(f"test_sample: {len(test_names)}; test_nums: {len(test)}, save in {save_pkl_dir}")

        val = df_merge.loc[df_merge["name"].isin(val_names)].to_dict(orient="list")["pkl"]
        self.write_txt(val, save_pkl_dir, name="val.txt")
        logger.info(f"val_sample: {len(val_names)}; val_nums: {len(val)}, save in {save_pkl_dir}")

        train = df_merge.loc[df_merge["name"].isin(train_names)].to_dict(orient="list")["pkl"]
        self.write_txt(train, save_pkl_dir, name="train.txt")
        logger.info(f"train_sample: {len(train_names)}; train_nums: {len(train)}, save in {save_pkl_dir}")

        # save sample level
        test_save_sample_dir = os.path.join(save_sample_dir, "test")
        self.save_sample_data(test_names, df_merge, test_save_sample_dir)

        val_save_sample_dir = os.path.join(save_sample_dir, "val")
        self.save_sample_data(val_names, df_merge, val_save_sample_dir)

        train_save_sample_dir = os.path.join(save_sample_dir, "train")
        self.save_sample_data(train_names, df_merge, train_save_sample_dir)

    def save_sample_data(self, names: List[str], df_merge: pd.DataFrame, save_sample_dir: str):
        os.makedirs(save_sample_dir, exist_ok=True)
        logger.info(f"save {len(names)} sample data to {save_sample_dir}")
        for name in tqdm.tqdm(names):
            merge_bs = df_merge.loc[df_merge["name"] == name]["pkl"].tolist()
            self.write_txt(merge_bs, save_sample_dir, name=f"{name}.txt")


if __name__ == '__main__':
    pdt_path = "/home/share/huadjyin/home/s_kangqiang/Data/Probiotics/Backups_of_processing_data/Cut_training_data/"
    pbt_dp = ProbioticsDataProcess()
    pbt_dp.probiotics_data_process(pdt_path, "./")

"""
益生菌的数据加载，每个切割后的序列保存为pkl含有以下字段
- seq:
- label:
- name:
- start:
- end:

促生菌：732: 1392725
病原菌：80: 210898
生防菌：14: 36278

现在各取2w序列，按照8：1：1划分为train, test, val数据集
"""
import glob
import os.path

import pandas as pd
import torch
from torch.utils.data import Dataset
import logging

from transformers import PreTrainedTokenizerBase

logger = logging.getLogger(__name__)


class ProbioticDataset(Dataset):
    def __init__(
            self,
            dest_path: str,
            tokenizer: PreTrainedTokenizerBase,
            dataset_name="FB",
            split="train",
    ):

        super(ProbioticDataset, self).__init__()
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
        self.labels = labels
        self.tokenizer: PreTrainedTokenizerBase = tokenizer
        self.tokenizer.pad_token = "X"

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return {
            'labels': self.labels[idx],
            "input_ids": self.tokenizer(self.sequences[idx])["input_ids"]
        }

    def collate_fn(self, batch_samples):
        input_ids, batch_label = [], []
        for sample in batch_samples:
            input_ids.append(sample['input_ids'])
            batch_label.append(sample['labels'])
        # TODO 这里对于有不同长度的seq，会出现报错，需要参考self.tokenizer.pad()进行改进
        input_ids = torch.tensor(input_ids).long()
        targets = torch.tensor(batch_label).long()

        return {"input_ids": input_ids, "labels": targets}


class ProbioticsDataProcess:

    def probiotics_data_process(self, dest_path: str, save_path: str):
        """每个类型各取nums"""
        assert os.path.exists(dest_path), f"{dest_path} is not exits"
        if not os.path.exists(save_path):
            os.makedirs(save_path, exist_ok=True)

        gpb_pkl_path = glob.glob(os.path.join(dest_path, "促生细菌_unzipped", "*_1500_no_lap", "*.pkl"))
        self.write_txt(gpb_pkl_path, save_dir=save_path, name="GPB.txt")
        logger.info(f"gpb_pkl_path nums: {len(gpb_pkl_path)}")

        pgb_pkl_path = glob.glob(os.path.join(dest_path, "病原细菌信息_unzipped", "*_1500_no_lap", "*.pkl"))
        self.write_txt(pgb_pkl_path, save_dir=save_path, name="PGB.txt")
        logger.info(f"pgb_pkl_path nums: {len(pgb_pkl_path)}")

        bcb_pkl_path = glob.glob(os.path.join(dest_path, "生防细菌_unzipped", "*_1500_no_lap", "*.pkl"))
        self.write_txt(bcb_pkl_path, save_dir=save_path, name="BCB.txt")
        logger.info(f"bcb_pkl_path nums: {len(bcb_pkl_path)}")

    @staticmethod
    def write_txt(data: list, save_dir: str, name: str):
        assert os.path.exists(save_dir), f"{save_dir} is not exit."
        path = os.path.join(save_dir, name)
        with open(path, "w", encoding="utf8") as f:
            f.write("\n".join(data))

    def split_data(self, dir_path: str, save_dir: str, seed=42):
        """split data to train: val: test=8: 1: 1"""
        os.path.exists(dir_path), f"{dir_path} is not exit."
        os.path.exists(save_dir), f"{save_dir} is not exit."
        with open(os.path.join(dir_path, "GPB.txt")) as f:
            gpbs = f.read().split("\n")
            gpbs_df = pd.DataFrame(gpbs)
        with open(os.path.join(dir_path, "PGB.txt")) as f:
            pgbs = f.read().split("\n")
            pgbs_df = pd.DataFrame(pgbs)
        train_gpbs = gpbs_df.sample(n=10000, replace=False, random_state=seed).to_dict(orient="list")[0]
        train_pgbs = pgbs_df.sample(n=10000, replace=False, random_state=seed).to_dict(orient="list")[0]
        train = train_pgbs + train_gpbs
        self.write_txt(train, save_dir, name="train.txt")
        logger.info(f"train: {len(train)}, save in {save_dir}")

        val_gpbs = gpbs_df.sample(n=1000, replace=False, random_state=seed).to_dict(orient="list")[0]
        val_pgbs = pgbs_df.sample(n=1000, replace=False, random_state=seed).to_dict(orient="list")[0]
        val = val_gpbs + val_pgbs
        self.write_txt(val, save_dir, name="dev.txt")
        logger.info(f"dev: {len(val)}, save in {save_dir}")

        test_gpbs = gpbs_df.sample(n=1000, replace=False, random_state=seed).to_dict(orient="list")[0]
        test_pgbs = pgbs_df.sample(n=1000, replace=False, random_state=seed).to_dict(orient="list")[0]
        test = test_gpbs + test_pgbs
        self.write_txt(test, save_dir, name="test.txt")
        logger.info(f"test: {len(test)}, save in {save_dir}")


if __name__ == '__main__':
    pdt_path = "/home/share/huadjyin/home/s_kangqiang/Data/Probiotics/Backups_of_processing_data/Cut_training_data/"
    pbt_dp = ProbioticsDataProcess()
    pbt_dp.probiotics_data_process(pdt_path, "./")

import os
import sys

import pickle
import pandas as pd
from Bio import SeqIO, Entrez
from tqdm import tqdm

root_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.insert(0, root_path)

from src.self_logger import logger


class GB2PKL:
    def __init__(self, data_dir: str):
        self.data_dir = data_dir
        self.ncbi_email = "kuisu.dgut@gmail.com"

    def gb2pkl(self, save_dir: str, probiotic_info_path: str):
        """save gb file to pkl"""
        assert os.path.exists(save_dir), f"{save_dir} not exists"
        assert os.path.exists(probiotic_info_path), f"{probiotic_info_path} not exists"

        probiotic_static_df = pd.read_csv(probiotic_info_path, encoding='utf-8')
        logger.info(probiotic_static_df.head())
        assert "Type" in probiotic_static_df.columns, f"Type not in {probiotic_static_df.columns}"
        assert "ID" in probiotic_static_df.columns, f"ID not in {probiotic_static_df.columns}"

        ncbi_gb_id, gb_type = [], []
        for index, col in tqdm(probiotic_static_df.iterrows(), total=probiotic_static_df.shape[0]):
            save_path = os.path.join(save_dir, col["Type"], col["ID"] + '.pkl')
            gb_file = os.path.join(self.data_dir, col["Type"], col["ID"] + '.gb')
            os.makedirs(os.path.join(save_dir, col["Type"]), exist_ok=True)
            if os.path.exists(gb_file):
                try:
                    self.parse_gb(gb_file, save_path)
                except Exception as e:
                    logger.error(f"parse gb:{gb_file} error: {e}")
                    ncbi_gb_id.append(col["ID"])
                    gb_type.append(col["Type"])
            else:
                logger.info(f"{gb_file} not exists")
                ncbi_gb_id.append(col["ID"])
                gb_type.append(col["Type"])

        logger.info(f"get gb file from ncbi: {len(ncbi_gb_id)}\n{ncbi_gb_id}")
        gb_files = self.get_gb(ncbi_gb_id, gb_type, self.data_dir)
        for gb_type, gb_id, gb_file in zip(gb_type, ncbi_gb_id, gb_files):
            os.makedirs(os.path.join(save_dir, gb_type), exist_ok=True)
            save_path = os.path.join(save_dir, gb_type, gb_id + '.pkl')
            self.parse_gb(gb_file, save_path)

    def get_gb(self, gb_ids: [], gb_types: [], save_path: str):
        """get gb file"""
        if gb_types is None:
            gb_types = ["NCBI"] * len(gb_ids)
        gb_paths = []
        gb_paths_failed = []
        Entrez.email = self.ncbi_email
        for gb_id, gb_type in tqdm(zip(gb_ids, gb_types), total=len(gb_ids), desc="download gb file"):
            # rettype=gbwithparts
            try:
                with Entrez.efetch(db="nucleotide", rettype="gbwithparts", retmode="text", id=gb_id) as handle:
                    # parse解析多个gb文件可能会中断, 所以需要单个文件进行读取
                    gb_path = os.path.join(save_path, gb_type, gb_id + ".gb")
                    os.makedirs(os.path.join(save_path, gb_type), exist_ok=True)
                    with open(gb_path, "w") as f:
                        f.write(handle.read())
                        gb_paths.append(gb_path)
            except Exception as e:
                logger.error(f"{gb_id} download error: {e}")
                gb_paths_failed.append(gb_id)
        logger.info(f"download failed: {len(gb_paths_failed)}\n{gb_paths_failed}")
        return gb_paths

    @staticmethod
    def static_gb_pkl_file(info_path: str, save_dir: str):
        # 统计当前的pkl文件的关键信息, 按照ID进行合并
        probiotic_static_df = pd.read_csv(info_path, encoding='utf-8')
        for index, col in tqdm(probiotic_static_df.iterrows(), total=probiotic_static_df.shape[0]):
            pkl_file = os.path.join(save_dir, col["Type"], col["ID"] + '.pkl')
            if os.path.exists(pkl_file):
                with open(pkl_file, 'rb') as f:
                    orchid_dict = pickle.load(f)
                    # probiotic_static_df.loc[index, "Seq"] = orchid_dict["Seq"]
                    probiotic_static_df.loc[index, "CDS_Nums"] = len(orchid_dict["CDS"])
                    probiotic_static_df.loc[index, "Gene_Nums"] = len(orchid_dict["Gene"])
                    probiotic_static_df.loc[index, "Path"] = pkl_file
            else:
                logger.info(f"{pkl_file} not exists")
        save_path = os.path.join(save_dir, "probiotic_static_info.csv")
        logger.info(f"static info save to {save_path}")
        probiotic_static_df.to_csv(save_path, index=False, encoding='utf-8')

    @staticmethod
    def parse_gb(gb_file: str, save_path: str):
        """parse gb file to dict"""
        # TODO 需要定义gbk文件的解析规则，确保关键注释字段都存在
        assert os.path.exists(gb_file), f"{gb_file} not exists"
        orchid_dict = SeqIO.read(gb_file, "gb")
        Seq = orchid_dict.seq
        if len(Seq.defined_ranges) == 0:
            # TODO Seq为None, 不知道要如何处理
            Seq = None
            logger.warning(f"{gb_file} Seq is None")
        else:
            Seq = str(Seq)
        cds = []
        gene = []
        for f in orchid_dict.features:
            if f.type == "CDS":
                cds.append(f)
            elif f.type == "gene":
                gene.append(f)
            else:
                logger.warning(f"unknown type {f.type}")
        result = {"Seq": Seq, "CDS": cds, "Gene": gene}
        with open(save_path, 'wb') as f:
            pickle.dump(result, f)


if __name__ == '__main__':
    import logging
    logger.setLevel(logging.INFO)


    pb_genbank_dir = "/home/share/huadjyin/home/s_sukui/02_data/07_genomics_data/Probiotics_GenBank"
    data_dir = os.path.join(pb_genbank_dir, "origin")
    probiotic_info_path = os.path.join(pb_genbank_dir, "origin", "Probiotic_record.csv")
    save_path = os.path.join(pb_genbank_dir, "pkl")
    gb2pkl = GB2PKL(data_dir=data_dir)
    gb2pkl.gb2pkl(save_dir=save_path, probiotic_info_path=probiotic_info_path)

    gb2pkl.static_gb_pkl_file(info_path=probiotic_info_path, save_dir=save_path)

import argparse
import glob
import os
import shutil
import sys
from sklearn.cluster import DBSCAN

root_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.insert(0, root_path)

import numpy as np
import pandas as pd
import seaborn as sns

from transformers import set_seed
from matplotlib import pyplot as plt
from sklearn.manifold import TSNE

from src.self_logger import logger
from tqdm import tqdm
import pickle

def main(
        input_dir: list,
        seed: int = 42,
        sample_number: int = 100,
        selected_RCtrlB_num: int = 160,
        save_closest_names_path: str = "/home/share/huadjyin/home/sunhaotong/trash/predict_output/ORF/NT_cls_2500/closest_names/closest_names.txt",
        PGB_embed_tsne_0_mean: float = -1,
        PGB_embed_tsne_1_mean: float = -1,
):
    set_seed(seed)

    # 存储所有类别所有样本的embedding、labels、names
    df_embeds = pd.DataFrame()
    # 存储某一样本的embedding、labels、names（每一行代表一个orf）
    unified_sample_dict = {}

    label_dict ={
        0: "PGB:0",
        1: "RCtrlB:0",
    }

    # 如果负样本中心已经计算过，则不处理负样本embedding
    if PGB_embed_tsne_0_mean != -1:
        input_dir = ["/home/share/huadjyin/home/sunhaotong/trash/predict_output/ORF/NT_cls_2500/RCtrlB_predict_NTForClassifier/pickles/"]
    # 遍历处理input_dir的每个元素
    for index, txt_or_pickles in enumerate(input_dir):
        # 兼容，输入为txt列表或者pickles列表
        if txt_or_pickles.endswith(".txt"):
            with open(txt_or_pickles, "r") as f:
                paths = f.readlines()
        elif txt_or_pickles.rstrip("/").endswith("pickles"):
            paths = glob.glob(os.path.join(txt_or_pickles, "*.pkl"))
        else:
            raise ValueError("input_dir should be .txt or /pickles")
        # 遍历每个样本（遍历pkl文件）
        for pkl_path in paths:
            with open(pkl_path.rstrip(), 'rb') as file_path:
                sample_dict = pickle.load(file_path)
            # 处理embedding
            if 'model_predict' in sample_dict:
                unified_sample_dict['embedding'] = sample_dict['model_predict']['embedding']
            elif 'embedding' in sample_dict:
                unified_sample_dict['embedding'] = sample_dict['embedding']
            else:
                raise ValueError("sample_dict should have 'model_predict' or 'embedding' key")
            # 处理names
            unified_sample_dict["names"] = os.path.basename(pkl_path.rstrip("/"))
            # 处理labels
            if 'labels' in sample_dict:
                label = int(sample_dict['labels'][0])
            elif 'seqs_labels' in sample_dict:
                label = int(sample_dict['seqs_labels'][0])
            elif 'sample_label' in sample_dict:
                label = int(sample_dict['sample_label'])
            else:
                raise ValueError("sample_dict should have 'labels' or 'seqs_labels' or 'sample_label' key")
            unified_sample_dict["labels"] = label
            if unified_sample_dict["labels"] == 0:
                unified_sample_dict["labels"] = label_dict[index * 2]
            elif unified_sample_dict["labels"] == 1:
                unified_sample_dict["labels"] = label_dict[index * 2 + 1]
            else:
                print(f"error!{os.path.basename(txt_or_pickles).split('.')[0]} exist other labels!")
            df_embed = pd.DataFrame(unified_sample_dict)
            if sample_number > 1:
                max_sample_number = min(df_embed.shape[0], sample_number)
                df_embed = df_embed.sample(n=max_sample_number, random_state=seed)
            df_embeds = pd.concat([df_embeds, df_embed], axis=0)
    # 保证图例顺序
    df_embeds = df_embeds.sort_values(by='labels')
    embed_arr = np.stack(df_embeds["embedding"].values)
    # 当出现除以0或者inf的情况时，需设置init="random"
    reducer = TSNE(n_components=2, random_state=seed, perplexity=10)
    embedding_2d = reducer.fit_transform(embed_arr)
    df_embeds["tsne_0"] = embedding_2d[:, 0].tolist()
    df_embeds["tsne_1"] = embedding_2d[:, 1].tolist()
    # 如果负样本中心未计算过，则计算负样本中心
    if PGB_embed_tsne_0_mean == -1:
        # 计算PGB_embed中心
        df_pgb_embeds = df_embeds[df_embeds['labels'] == 'PGB:0']
        PGB_embed_tsne_0_mean = df_pgb_embeds['tsne_0'].mean()
        PGB_embed_tsne_1_mean = df_pgb_embeds['tsne_1'].mean()
        with open("negtive_center.txt", "w") as f:
            f.write(f"{PGB_embed_tsne_0_mean}\n")
            f.write(f"{PGB_embed_tsne_1_mean}\n")
        print("negative_center has been saved in the file center.txt")
    # 得到df_rctrlb_embeds中离PGB_embed中心最近的selected_RCtrlB_num个点
    df_rctrlb_embeds = df_embeds[df_embeds['labels'] == 'RCtrlB:0']
    rctrlb_tsne_0 = df_rctrlb_embeds['tsne_0'].values
    rctrlb_tsne_1 = df_rctrlb_embeds['tsne_1'].values
    # 计算给定点与df中每个点的欧氏距离
    distances = np.sqrt((rctrlb_tsne_0 - PGB_embed_tsne_0_mean) ** 2 + (rctrlb_tsne_1 - PGB_embed_tsne_1_mean) ** 2)
    # 根据距离对索引进行排序
    sorted_indices = np.argsort(distances)
    # 根据索引对df排序
    df_rctrlb_embeds = df_rctrlb_embeds.iloc[sorted_indices]
    closest_names = df_rctrlb_embeds['names'].tolist()
    # 列表去重，选择前selected_RCtrlB_num个最近的普通菌
    closest_names = list(dict.fromkeys(closest_names))[:selected_RCtrlB_num]
    with open(save_closest_names_path, "w") as f:
        for item in closest_names:
            f.write(item + '\n')
    # 保存普通菌过滤后的embedding
    for sample_name in os.listdir(RCtrlB_pkls_path):
        if sample_name in closest_names:
            sample_path = os.path.join(RCtrlB_pkls_path, sample_name)
            save_path = os.path.join(filter_RCtrlB_pkls_path, sample_name)
            shutil.copy(sample_path, save_path)
    # 复制logs/config_tree.txt，保证数据可溯源
    RCtrlB_config_path = RCtrlB_pkls_path.rstrip("/").rstrip("pickles") + "logs/"
    filter_RCtrlB_config_path = filter_RCtrlB_pkls_path.rstrip("/").rstrip("pickles") + "logs/"
    os.makedirs(filter_RCtrlB_config_path)
    shutil.copy(RCtrlB_config_path + 'config_tree.txt', filter_RCtrlB_config_path + 'config_tree.txt')




if __name__ == '__main__':
    # cls
    input_dir = [
        "/home/share/huadjyin/home/sunhaotong/trash/predict_output/ORF/NT_cls_2500/PGB_predict_NTForClassifier/pickles/",
        "/home/share/huadjyin/home/sunhaotong/trash/predict_output/ORF/NT_cls_2500/RCtrlB_predict_NTForClassifier/pickles/",
    ]
    sample_number = 10
    selected_RCtrlB_num = 3000
    PGB_embed_tsne_0_mean = -3.7767412844340544
    PGB_embed_tsne_1_mean = 37.78790770096805

    RCtrlB_pkls_path = "/home/share/huadjyin/home/sunhaotong/trash/predict_output/ORF/NT_cls_2500/RCtrlB_predict_NTForClassifier/pickles/"
    filter_RCtrlB_pkls_path = f"/home/share/huadjyin/home/sunhaotong/trash/predict_output/ORF/NT_cls_2500/{selected_RCtrlB_num}_closest_RCtrlB_predict_NTForClassifier/pickles/"
    if not os.path.exists(filter_RCtrlB_pkls_path):
        os.makedirs(filter_RCtrlB_pkls_path)
    save_closest_names_path = f"/home/share/huadjyin/home/sunhaotong/trash/predict_output/ORF/NT_cls_2500/closest_names/{selected_RCtrlB_num}_closest_names.txt"

    main(
        input_dir=input_dir,
        sample_number=sample_number,
        selected_RCtrlB_num=selected_RCtrlB_num,
        save_closest_names_path=save_closest_names_path,
        PGB_embed_tsne_0_mean=PGB_embed_tsne_0_mean,
        PGB_embed_tsne_1_mean=PGB_embed_tsne_1_mean,
    )


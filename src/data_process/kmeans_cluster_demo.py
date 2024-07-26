import shutil
import numpy as np
import logging
from sklearn.cluster import KMeans
import pickle
import glob
import os
from tqdm import tqdm


# 读取pickle文件
def load_data(file_path):
    samples_data = []
    for file in glob.glob(file_path.rstrip("/") + "/*.pkl"):
        with open(file, 'rb') as f:
            sample_data = pickle.load(f)
            small_sample_data = {}
            small_sample_data["embedding"] = sample_data['model_predict']['embedding']
            # print(small_sample_data["embedding"].shape)
            small_sample_data["sample_name"] = sample_data["sample_name"]
            samples_data.append(small_sample_data)
    # 返回字典列表，一个字典是一个样本
    return samples_data

def KMeans_cluster(
        positive_pkls_path: str,
        negative_pkls_path: str,
        RCtrlB_pkls_path: str,
        RCtrlB_sample_path: str,
        filter_RCtrlB_sample_path: str,
        seed=42,
):
    np.random.seed(seed)

    # 加载样本的embedding
    positive_data = load_data(positive_pkls_path)
    negative_data = load_data(negative_pkls_path)
    print("加载样本的embedding")

    # 计算正样本和负样本的embedding的中心
    all_orf_embedding = []
    for sample_data in tqdm(positive_data):
        for orf_embedding in sample_data['embedding']:
            all_orf_embedding.append(orf_embedding)
    positive_center = np.mean(np.array(all_orf_embedding), axis=0)
    del positive_data
    del all_orf_embedding

    all_orf_embedding = []
    for sample_data in tqdm(negative_data):
        for orf_embedding in sample_data['embedding']:
            all_orf_embedding.append(orf_embedding)
    negative_center = np.mean(np.array(all_orf_embedding), axis=0)
    del negative_data
    del all_orf_embedding

    with open("new_center.txt", "w") as f:
        f.write(f"{list(positive_center)}\n")
        f.write(f"{list(negative_center)}\n")

    print("正负样本的embedding中心已保存在当前目录下new_center.txt文件。")



if __name__ == '__main__':
    seed = 42
    # predict pkls path
    positive_pkls_path = "/home/share/huadjyin/home/sunhaotong/trash/predict_output/ORF/NT_cls_2500/GPB_predict_NTForClassifier/pickles/"
    negative_pkls_path = "/home/share/huadjyin/home/sunhaotong/trash/predict_output/ORF/NT_cls_2500/PGB_predict_NTForClassifier/pickles/"
    RCtrlB_pkls_path = "/home/share/huadjyin/home/sunhaotong/trash/predict_output/ORF/NT_cls_2500/RCtrlB_predict_NTForClassifier/pickles/"
    # sample path
    RCtrlB_sample_path = "/home/share/huadjyin/home/s_sukui/02_data/07_genomics_data/Probiotics/ORF/RCtrlPGB_GPB/sample_task/RCtrlB/"
    filter_RCtrlB_sample_path = "/home/share/huadjyin/home/s_sukui/02_data/07_genomics_data/Probiotics/ORF/RCtrlPGB_GPB/sample_task/filter_RCtrlB/"
    # cluster
    KMeans_cluster(
        positive_pkls_path=positive_pkls_path,
        negative_pkls_path=negative_pkls_path,
        RCtrlB_pkls_path=RCtrlB_pkls_path,
        RCtrlB_sample_path=RCtrlB_sample_path,
        filter_RCtrlB_sample_path=filter_RCtrlB_sample_path,
        seed=seed)

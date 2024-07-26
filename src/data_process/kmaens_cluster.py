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
    if not os.path.exists("/home/share/huadjyin/home/sunhaotong/01_genomicsLLM-sukui/center.txt"):
        # 加载正负样本的embedding
        positive_data = load_data(positive_pkls_path)
        negative_data = load_data(negative_pkls_path)
        # 计算正样本和负样本的embedding的中心
        all_orf_embedding = []
        for sample_data in tqdm(positive_data):
            for orf_embedding in sample_data['embedding']:
                all_orf_embedding.append(orf_embedding)
        positive_center = np.mean(np.array(all_orf_embedding), axis=0)

        all_orf_embedding = []
        for sample_data in tqdm(negative_data):
            for orf_embedding in sample_data['embedding']:
                all_orf_embedding.append(orf_embedding)
        negative_center = np.mean(np.array(all_orf_embedding), axis=0)

        with open("/home/share/huadjyin/home/sunhaotong/01_genomicsLLM-sukui/center.txt", "w") as f:
            f.write(f"{list(positive_center)}\n")
            f.write(f"{list(negative_center)}\n")
        print("正负样本的embedding中心已保存在当前目录下center.txt文件。")
    else:
        # 读取center.py文件获取正负样本的中心
        with open("/home/share/huadjyin/home/sunhaotong/01_genomicsLLM-sukui/center.txt", "r") as f:
            positive_center = f.readline().strip().lstrip("[").rstrip("]").split(', ')
            positive_center = np.array([float(item) for item in positive_center])
            negative_center = f.readline().strip().lstrip("[").rstrip("]").split(', ')
            negative_center = np.array([float(item) for item in negative_center])

    # 加载RCtrlB样本的embedding
    RCtrlB_data = load_data(RCtrlB_pkls_path)
    print("已加载RCtrlB样本的embedding")


    for sample_data in tqdm(RCtrlB_data):
        sample_embedding = sample_data['embedding']
        # 使用KMeans进行聚类
        kmeans = KMeans(n_clusters=2, n_init='auto', init=[positive_center, negative_center], random_state=seed).fit(sample_embedding)
        sample_labels = kmeans.labels_
        # 保证靠近positive_center的样本被标记为正样本
        if sample_labels[0] == 1:
            distances_to_positive = np.linalg.norm(sample_embedding[0] - positive_center)
            distances_to_negative = np.linalg.norm(sample_embedding[0] - negative_center)
            if distances_to_positive > distances_to_negative:
                for label in sample_labels:
                    if label == 0:
                        label = 1
                    else:
                        label = 0
        elif sample_labels[0] == 0:
            distances_to_positive = np.linalg.norm(sample_embedding[0] - positive_center)
            distances_to_negative = np.linalg.norm(sample_embedding[0] - negative_center)
            if distances_to_positive < distances_to_negative:
                for label in sample_labels:
                    if label == 0:
                        label = 1
                    else:
                        label = 0
        else:
            raise ValueError("The first sample's label is not 0 or 1.")
        # 如果某样本正orf的数量大于负orf的数量，则标记为正样本
        if list(sample_labels).count(1)*2 > len(sample_labels):
            sample_data["cluster_label"] = 1
        else:
            sample_data["cluster_label"] = 0
    print("RCtrlB的聚类结果已得到。")

    # 对于第三类样本，将聚类为负样本的保留, 将聚类为正样本的过滤掉。
    filter_name = []
    for sample_data in RCtrlB_data:
        if sample_data["cluster_label"] == 0:
            filter_name.append(sample_data["sample_name"])
    proportion = len(filter_name)/len(RCtrlB_data)
    print("未过滤的样本占比为：", proportion)
    # 保存filter_name
    with open("filter_name_rerverse.txt", "w") as f:
        for item in filter_name:
            # 写入元素，每个元素后面加上换行符
            f.write(item + '\n')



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

import shutil
import numpy as np
import logging
from sklearn.cluster import KMeans
import pickle
import glob
import os
from tqdm import tqdm



# 读取当前目录下的filter_name.txt文件
filter_name = []
with open("/home/share/huadjyin/home/sunhaotong/01_genomicsLLM-sukui/closest_names.txt", "r") as f:
    for line in f:
        filter_name.append(line.strip())

RCtrlB_pkls_path = "/home/share/huadjyin/home/sunhaotong/trash/predict_output/ORF/NT_cls_2500/RCtrlB_predict_NTForClassifier/pickles/"
filter_RCtrlB_pkls_path = "/home/share/huadjyin/home/sunhaotong/trash/predict_output/ORF/NT_cls_2500/closest_RCtrlB_predict_NTForClassifier/pickles/"


for sample_name in os.listdir(RCtrlB_pkls_path):
    if sample_name in filter_name:
    # if sample_name.rstrip(".pkl") in filter_name:
        sample_path = os.path.join(RCtrlB_pkls_path, sample_name)
        save_path = os.path.join(filter_RCtrlB_pkls_path, sample_name)
        shutil.copy(sample_path, save_path)


import argparse
import glob
import json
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

'''
output_dir:
/home/share/huadjyin/home/sunhaotong/trash/tsne_analysis/
├── 500split
│   ├── nt_lora_500split（输入是txt列表或者pickles列表，默认sample_num=100）
│   │   ├── RCtrlB_GPB_manual_and_wet_tsne.png              # test_gpb_manual、test_wet两个数据集predict的embedding的tsne聚类图
│   │   ├── RCtrlB_GPB_test_manual_tsne.png                 # test_manual一个数据集predict的embedding的tsne聚类图
│   │   └── RCtrlB_GPB_tsne.png                             # test、test_gpb_manual、test_wet三个数据集predict的embedding的tsne聚类图
│   └── NT_Evo_test_dataset_500split（输入是txt列表或者pickles列表，默认sample_num=100）
│       ├── test_predict_EvoForClassifier_tsne.png
│       ├── test_predict_EvoLoraForClassifier_tsne.png
│       ├── test_predict_NTForClassifier_tsne.png
│       └── test_predict_NTLoraForClassifier_tsne.png
├── ORF
│   ├── nt_lora_ORF（输入是txt列表或者pickles列表，因线程问题sample_num=80） 
│   │   └── NT_lora_3_test_sample_num=80.png                # test、test_gpb_manual、test_wet三个数据集predict的embedding的tsne聚类图      
│   └── NT_ST_test_dataset_ORF                              # test一个数据集predict的embedding的tsne聚类图
│       ├── test_predict_NTForClassifier_tsne.png
│       ├── test_predict_NTLoraForClassifier_tsne.png
│       ├── test_predict_SampleTransForClassifier_tsne.png
│       └── test_predict_SampleTransForClassifier_tsne_no_finetune.png
└── trash   

    
'''

# def parse_args():
#     parse = argparse.ArgumentParser(description='Probiotic data analysis')
#     # input_dir doesn't end with /
#     parse.add_argument("-ipd", '--input_dir', type=str, help='input_dir',
#                        default="/home/share/huadjyin/home/s_sukui/liner/data/model_predict/ST/test_predict_SampleTransForClassifier/pickles")
#     parse.add_argument("-opd", '--output_dir', type=str, help='output_dir',
#                        default="/home/share/huadjyin/home/sunhaotong/newest/genomicsLLM-sukui/outputs/Tsne_analysis")
#     parse.add_argument("-seed", '--seed', type=int, default=42, help='seed')
#     parse.add_argument("-sn", '--sample_number', type=int, default=100, help='sample size of each pkl file')
#     args = parse.parse_args()
#     return args

def main(
        input_dir: list,
        output_dir: str,
        dataset_names: list,
        seed: int = 42,
        sample_number: int = 100,

    ):
    set_seed(seed)

    # 存储所有类别所有样本的embedding、labels、names
    df_embeds = pd.DataFrame()
    # 存储某一样本的embedding、labels、names（每一行代表一个orf）
    unified_sample_dict = {}

    # 用于图例
    label_dict = {}
    for i, label in enumerate(dataset_names):
        for j in range(2):
            key = i * 2 + j
            value = f"{label}:{j}"
            label_dict[key] = value

    # 存储输入设置，保证数据可溯源
    config_dict = {}
    config_dict["input_dir"] = input_dir
    config_dict["model_name"] = []
    config_dict["pooling"] = []
    config_dict["max_length"] = []

    # # 读取候选菌绘图
    # with open("/home/share/huadjyin/home/wangchuyao1/gllm/data/CtrlB_name/20240715/train/CtrlB_data.json", "r") as f:
    #     data = json.load(f)
    # candidate_name = [i["data_name"] + ".pkl" for i in data["CtrlB_data"]]

    # 遍历处理input_dir的每个元素
    for index, txt_or_pickles in enumerate(input_dir):
        # 兼容，输入为txt列表或者pickles列表
        if txt_or_pickles.endswith(".txt"):
            with open(txt_or_pickles, "r") as f:
                paths = f.readlines()
                config_path = "/".join(paths[0].split("/")[:-2]) + "/logs/config_tree.txt"
        elif txt_or_pickles.rstrip("/").endswith("pickles"):
            paths = glob.glob(os.path.join(txt_or_pickles, "*.pkl"))
            config_path = "/".join(txt_or_pickles.rstrip("/").split("/")[:-1]) + "/logs/config_tree.txt"
        else:
            raise ValueError("input_dir should be .txt or /pickles")
        # config_dict
        with open(config_path, "r") as f:
            config_tree = f.readlines()
            config_tree = [line.strip() for line in config_tree]
            for line in config_tree:
                if "pooling" in line:
                    config_dict["pooling"].append(line.split(": ")[1])
                if "max_length" in line:
                    config_dict["max_length"].append(line.split(": ")[1])
                if "Classifier" in line and "_name_" in line:
                    config_dict["model_name"].append(line.split(": ")[1])
        # 遍历每个样本（遍历pkl文件）
        for pkl_path in paths:
            # 处理names
            unified_sample_dict["names"] = os.path.basename(pkl_path.rstrip("/"))
            # if unified_sample_dict["names"] not in candidate_name:
            #     continue
            with open(pkl_path.rstrip(), 'rb') as file_path:
                sample_dict = pickle.load(file_path)
            # 处理embedding
            if 'model_predict' in sample_dict:
                unified_sample_dict['embedding'] = sample_dict['model_predict']['embedding']
            elif 'embedding' in sample_dict:
                unified_sample_dict['embedding'] = sample_dict['embedding']
            else:
                raise ValueError("sample_dict should have 'model_predict' or 'embedding' key")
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
    plt.figure(figsize=(12, 12))
    ax = sns.scatterplot(x="tsne_0", y="tsne_1", hue="labels", data=df_embeds, palette="Set2")
    name = f"model={config_dict['model_name']}_pooling={config_dict['pooling']}_maxlength={config_dict['max_length']}"
    # 数据溯源
    with open(os.path.join(output_dir, f'{name}_config.txt'), 'w') as file:
        for key, value in config_dict.items():
            file.write(f'{key}: {value}\n')
    plt.title(f'{name} TSNE')
    plt.legend()
    # plt.legend().set_visible(False)
    plt.savefig(os.path.join(output_dir, f"{name}.png"))
    logger.info("tsne image save to: {}".format(os.path.join(output_dir, f"{name}.png")))

if __name__ == '__main__':
    # '''
    # txt 500split
    # '''
    # input_dir = [
    #     "/home/share/huadjyin/home/s_sukui/02_data/07_genomics_data/Probiotics/integrations/nt_lora/RCtrlB_GPB/test.txt",
    #     "/home/share/huadjyin/home/s_sukui/02_data/07_genomics_data/Probiotics/integrations/nt_lora/RCtrlB_GPB/test_gpb_manual.txt",
    #     "/home/share/huadjyin/home/s_sukui/02_data/07_genomics_data/Probiotics/integrations/nt_lora/RCtrlB_GPB/test_gpb_wet.txt",
    # ]

    # '''
    # txt ORF
    # '''
    # input_dir = [
    #     "/home/share/huadjyin/home/s_sukui/02_data/07_genomics_data/Probiotics/ORF/RCtrlPGB_GPB/predict_task/NT_lora/test.txt",
    #     "/home/share/huadjyin/home/s_sukui/02_data/07_genomics_data/Probiotics/ORF/RCtrlPGB_GPB/predict_task/NT_lora/test_manual.txt",
    #     "/home/share/huadjyin/home/s_sukui/02_data/07_genomics_data/Probiotics/ORF/RCtrlPGB_GPB/predict_task/NT_lora/test_wet.txt",
    # ]

    # '''
    # pickles ORF
    # '''
    # input_dir = [
    #     "/home/share/huadjyin/home/s_sukui/liner/data/model_predict/NT/test_predict_NTLoraForClassifier/pickles/",
    #     "/home/share/huadjyin/home/s_sukui/liner/data/model_predict/NT/test_manual_predict_NTLoraForClassifier/pickles/",
    #     "/home/share/huadjyin/home/s_sukui/liner/data/model_predict/NT/test_wet_predict_NTLoraForClassifier/pickles/",
    # ]

    # # last
    # input_dir = [
    #     "/home/share/huadjyin/home/sunhaotong/trash/predict_output/ORF/NT_last_4500/test_predict_NTForClassifier/pickles/",
    #     "/home/share/huadjyin/home/sunhaotong/trash/predict_output/ORF/NT_last_4500/test_wet_predict_NTForClassifier/pickles/",
    # ]

    # cls
    input_dir = [
        "/home/share/huadjyin/home/s_sukui/liner/data/model_predict/NT/train_predict_NTLoraForClassifier/pickles",
        # "/home/share/huadjyin/home/sunhaotong/trash/predict_output/ORF/NT_cls_2500/PGB_predict_NTForClassifier/pickles/",
        # "/home/share/huadjyin/home/sunhaotong/trash/predict_output/ORF/NT_cls_2500/RCtrlB_predict_NTForClassifier/pickles/",
    ]
    input_dir = [input_dir] if type(input_dir) == str else input_dir
    # 得到dataset_names = ['test', 'test_gpb_manual', 'test_wet']，用于创建图例
    dataset_names = []
    if input_dir[0].rstrip("/").endswith("pickles"):
        for txt_or_pickles in input_dir:
            dataset_names.append(txt_or_pickles.rstrip('/').split('/')[-2])
        dataset_names = ['_'.join(dataset.split('_')[:-2]) for dataset in dataset_names]
    elif input_dir[0].endswith(".txt"):
        for txt_or_pickles in input_dir:
            dataset_names.append(txt_or_pickles.split('/')[-1].split('.')[0])
    else:
        raise ValueError("input_dir should be .txt or /pickles")
    output_dir = "/home/share/huadjyin/home/sunhaotong/trash/tsne_analysis/ORF/"
    os.makedirs(output_dir, exist_ok=True)
    sample_number = 30
    main(input_dir=input_dir, output_dir=output_dir, dataset_names=dataset_names, sample_number=sample_number)


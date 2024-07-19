import argparse
import glob
import os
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

def parse_args():
    parse = argparse.ArgumentParser(description='Probiotic data analysis')
    # input_dir doesn't end with /
    parse.add_argument("-ipd", '--input_dir', type=str, help='input_dir',
                       default="/home/share/huadjyin/home/s_sukui/liner/data/model_predict/ST/test_predict_SampleTransForClassifier/pickles")
    parse.add_argument("-opd", '--output_dir', type=str, help='output_dir',
                       default="/home/share/huadjyin/home/sunhaotong/trash/tsne_analysis_for_txt/nt_lora_500split/")
    parse.add_argument("-seed", '--seed', type=int, default=42, help='seed')
    parse.add_argument("-sn", '--sample_number', type=int, default=100, help='sample size of each pkl file')
    args = parse.parse_args()
    return args

def main():
    args = parse_args()
    set_seed(args.seed)
    logger.info(f"args: {args}")

    # 用于图例
    label_dict = {
        0: "test:0",
        1: "test:1",
        2: "test_gpb_manual:0",
        3: "test_gpb_manual:1",
        4: "test_gpb_wet:1",
    }

    # 500split
    args.input_dir = [
        # "/home/share/huadjyin/home/s_sukui/02_data/07_genomics_data/Probiotics/integrations/nt_lora/RCtrlB_GPB/test.txt",
        "/home/share/huadjyin/home/s_sukui/02_data/07_genomics_data/Probiotics/integrations/nt_lora/RCtrlB_GPB/test_gpb_manual.txt",
        "/home/share/huadjyin/home/s_sukui/02_data/07_genomics_data/Probiotics/integrations/nt_lora/RCtrlB_GPB/test_gpb_wet.txt",
    ]
    # # ORF
    # input_dir = [
    #     "/home/share/huadjyin/home/s_sukui/02_data/07_genomics_data/Probiotics/ORF/RCtrlPGB_GPB/predict_task/NT_lora/test.txt",
    #     "/home/share/huadjyin/home/s_sukui/02_data/07_genomics_data/Probiotics/ORF/RCtrlPGB_GPB/predict_task/NT_lora/test_manual.txt",
    #     "/home/share/huadjyin/home/s_sukui/02_data/07_genomics_data/Probiotics/ORF/RCtrlPGB_GPB/predict_task/NT_lora/test_wet.txt",
    # ]
    # 存储所有类别所有样本的embedding、labels、names
    df_embeds = pd.DataFrame()
    # 存储某一样本的embedding、labels、names（每一行代表一个orf）
    unified_sample_dict = {}
    for txt_file in args.input_dir:
        if txt_file.endswith(".txt"):
            with open(txt_file, "r") as f:
                paths = f.readlines()
            # 遍历每个样本的pkl文件
            for pkl_path in paths:
                with open(pkl_path.rstrip(), 'rb') as file_path:
                    sample_dict = pickle.load(file_path)
                if 'model_predict' not in sample_dict:
                    unified_sample_dict['embedding'] = sample_dict['embedding']
                else:
                    unified_sample_dict['embedding'] = sample_dict['model_predict']['embedding']
                unified_sample_dict["names"] = [os.path.basename(pkl_path.rstrip("/"))] * len(
                    unified_sample_dict["embedding"])

                if 'labels' in sample_dict:
                    label = sample_dict['labels'][0]
                elif 'seqs_labels' in sample_dict:
                    label = sample_dict['seqs_labels'][0]
                elif 'sample_label' in sample_dict:
                    label = sample_dict['sample_label']

                if os.path.basename(txt_file) == 'test.txt':
                    unified_sample_dict["labels"] = label_dict[label]
                elif os.path.basename(txt_file) == 'test_gpb_manual.txt' or os.path.basename(txt_file) == 'test_manual.txt':
                    unified_sample_dict["labels"] = label
                    if unified_sample_dict["labels"] == 0:
                        unified_sample_dict["labels"] = label_dict[2]
                    elif unified_sample_dict["labels"] == 1:
                        unified_sample_dict["labels"] = label_dict[3]
                    else:
                        print(f"error!{os.path.basename(txt_file).split('.')[0]} exist other labels!")
                elif os.path.basename(txt_file) == 'test_gpb_wet.txt' or os.path.basename(txt_file) == 'test_wet.txt':
                    unified_sample_dict["labels"] = label_dict[4]
                df_embed = pd.DataFrame(unified_sample_dict)
                if args.sample_number > 1:
                    max_sample_number = min(df_embed.shape[0], args.sample_number)
                    df_embed = df_embed.sample(n=max_sample_number, random_state=args.seed)
                df_embeds = pd.concat([df_embeds, df_embed], axis=0)
    embed_arr = np.stack(df_embeds["embedding"].values)
    # 当出现除以0或者inf的情况时，需设置init="random"
    reducer = TSNE(n_components=2, random_state=args.seed, perplexity=10)
    embedding_2d = reducer.fit_transform(embed_arr)
    df_embeds["tsne_0"] = embedding_2d[:, 0].tolist()
    df_embeds["tsne_1"] = embedding_2d[:, 1].tolist()

    plt.figure(figsize=(12, 12))
    ax = sns.scatterplot(x="tsne_0", y="tsne_1", hue="labels", data=df_embeds,
                         palette="Set2")
    name = os.path.basename(os.path.dirname(args.input_dir[0].rstrip("/")))
    plt.title(f'{name} TSNE')
    plt.legend()
    # plt.legend().set_visible(False)
    plt.savefig(os.path.join(args.output_dir, f"{name}_manual_and_wet_tsne.png"))
    logger.info("tsne image save to: {}".format(os.path.join(args.output_dir, f"{name}_tsne.png")))



    # if args.input_dir.endswith(".txt"):
    #     with open(args.input_dir, "r") as f:
    #         paths = f.readlines()
    #     # 保存所有样本的embedding、labels、names
    #     unified_embed_pkl = {}
    #     # 遍历每个样本的pkl文件
    #     for pkl_path in paths:
    #         with open(pkl_path.rstrip(), 'rb') as file_path:
    #             sample_dict = pickle.load(file_path)
    #         if 'model_predict' not in sample_dict:
    #             unified_embed_pkl['embedding'] = sample_dict['embedding']
    #         else:
    #             unified_embed_pkl['embedding'] = sample_dict['model_predict']['embedding']
    #         unified_embed_pkl["names"] = [os.path.basename(pkl_path.rstrip("/"))] * len(unified_embed_pkl["embedding"])
    #         if 'labels' in sample_dict:
    #             label = sample_dict['labels'][0]
    #         elif 'seqs_labels' in sample_dict:
    #             label = sample_dict['seqs_labels'][0]
    #         elif 'sample_label' in sample_dict:
    #             label = sample_dict['sample_label']
    #         unified_embed_pkl["labels"] = label
    #
    #         df_embed = pd.DataFrame(unified_embed_pkl)
    #         if args.sample_number > 1:
    #             max_sample_number = min(df_embed.shape[0], args.sample_number)
    #             df_embed = df_embed.sample(n=max_sample_number, random_state=args.seed)
    #         df_embeds = pd.concat([df_embeds, df_embed], axis=0)
    #
    # embed_arr = np.stack(df_embeds["embedding"].values)
    # # 当出现除以0或者inf的情况时，需设置init="random"
    # reducer = TSNE(n_components=2, random_state=args.seed, perplexity=10)
    # embedding_2d = reducer.fit_transform(embed_arr)
    # df_embeds["tsne_0"] = embedding_2d[:, 0].tolist()
    # df_embeds["tsne_1"] = embedding_2d[:, 1].tolist()
    #
    # plt.figure(figsize=(12, 12))
    # ax = sns.scatterplot(x="tsne_0", y="tsne_1", hue="labels", style="names", data=df_embeds,
    #                      palette="Set2")
    # name = os.path.basename(os.path.dirname(args.input_dir.rstrip("/")))
    # plt.title(f'{name} TSNE')
    # plt.legend().set_visible(False)
    # plt.savefig(os.path.join(args.output_dir, f"{name}_tsne.png"))
    # logger.info("tsne image save to: {}".format(os.path.join(args.output_dir, f"{name}_tsne.png")))



    # else:
    #
    #
    #
    #
    # embed_pkl_paths = glob.glob(os.path.join(args.input_dir, "*.pkl"))
    #
    # unified_embed_pkl = {}
    # df_embeds = pd.DataFrame()
    # for embed_pkl_path in tqdm(embed_pkl_paths):
    #     # TODO 这里需要和predict的pkl字段进行统一， 获取label，embedding，name @王楚遥负责
    #
    #     embed_pkl = np.load(embed_pkl_path, allow_pickle=True)
    #     unified_embed_pkl["embedding"] = embed_pkl['model_predict']['embedding']
    #     unified_embed_pkl["labels"] = embed_pkl['seqs_labels']
    #     unified_embed_pkl["names"] = [os.path.basename(embed_pkl_path.rstrip("/"))] * len(unified_embed_pkl["embedding"])
    #     # embedding标准化，避免出现除以0或inf的情况
    #     # # 将嵌套列表转换为NumPy数组
    #     # data_array = np.array(unified_embed_pkl["embedding"])
    #     # # 使用 StandardScaler 进行标准化
    #     # scaler = StandardScaler()
    #     # normalized_data = scaler.fit_transform(data_array)
    #     # # 将NumPy数组转换为嵌套列表
    #     # nested_list = normalized_data.tolist()
    #     df_embed = pd.DataFrame(unified_embed_pkl)
    #     if args.sample_number > 1:
    #         max_sample_number = min(df_embed.shape[0], args.sample_number)
    #         df_embed = df_embed.sample(n=max_sample_number, random_state=args.seed)
    #     df_embeds = pd.concat([df_embeds, df_embed], axis=0)
    #
    # embed_arr = np.stack(df_embeds["embedding"].values)
    # # 当出现除以0或者inf的情况时，需设置init="random"
    # reducer = TSNE(n_components=2, random_state=args.seed, perplexity=10)
    # embedding_2d = reducer.fit_transform(embed_arr)
    # df_embeds["tsne_0"] = embedding_2d[:, 0].tolist()
    # df_embeds["tsne_1"] = embedding_2d[:, 1].tolist()
    #
    # # # 过滤离群点
    # # X = df_embeds[['tsne_0', 'tsne_1']].values
    # # # 使用DBSCAN算法识别离群点
    # # db = DBSCAN(eps=10, min_samples=10)  # 这里的eps和min_samples参数需要根据数据调整
    # # labels = db.fit_predict(X)
    # # # 将标签添加到DataFrame中
    # # df_embeds['dbscan_label'] = labels
    # # # 过滤掉离群点，-1表示离群点
    # # df_embeds_no_outliers = df_embeds[df_embeds['dbscan_label'] != -1]
    #
    # plt.figure(figsize=(12, 12))
    # ax = sns.scatterplot(x="tsne_0", y="tsne_1", hue="labels", style="names", data=df_embeds,
    #                      palette="Set2")
    # name = os.path.basename(os.path.dirname(args.input_dir))
    # plt.title(f'{name} TSNE')
    # plt.legend().set_visible(False)
    # plt.savefig(os.path.join(args.output_dir, f"{name}_tsne.png"))
    # logger.info("tsne image save to: {}".format(os.path.join(args.output_dir, f"{name}_tsne.png")))


if __name__ == '__main__':
    main()

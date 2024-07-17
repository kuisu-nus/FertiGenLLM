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


def parse_args():
    parse = argparse.ArgumentParser(description='Probiotic data analysis')
    # input_dir doesn't end with /
    parse.add_argument("-ipd", '--input_dir', type=str, help='input_dir',
                       default="/home/share/huadjyin/home/s_sukui/liner/data/model_predict/ST/test_predict_SampleTransForClassifier/pickles")
    parse.add_argument("-opd", '--output_dir', type=str, help='output_dir',
                       default="/home/share/huadjyin/home/sunhaotong/newest/genomicsLLM-sukui/outputs/Tsne_analysis_ORF")
    parse.add_argument("-seed", '--seed', type=int, default=42, help='seed')
    parse.add_argument("-sn", '--sample_number', type=int, default=100, help='sample size of each pkl file')
    args = parse.parse_args()
    return args


def main():
    args = parse_args()
    set_seed(args.seed)
    logger.info(f"args: {args}")
    embed_pkl_paths = glob.glob(os.path.join(args.input_dir, "*.pkl"))

    unified_embed_pkl = {}
    df_embeds = pd.DataFrame()
    for embed_pkl_path in tqdm(embed_pkl_paths):
        # TODO 这里需要和predict的pkl字段进行统一， 获取label，embedding，name @王楚遥负责

        embed_pkl = np.load(embed_pkl_path, allow_pickle=True)
        unified_embed_pkl["embedding"] = embed_pkl['model_predict']['embedding']
        unified_embed_pkl["labels"] = embed_pkl['seqs_labels']
        unified_embed_pkl["names"] = [os.path.basename(embed_pkl_path)] * len(unified_embed_pkl["embedding"])
        # embedding标准化，避免出现除以0或inf的情况
        # # 将嵌套列表转换为NumPy数组
        # data_array = np.array(unified_embed_pkl["embedding"])
        # # 使用 StandardScaler 进行标准化
        # scaler = StandardScaler()
        # normalized_data = scaler.fit_transform(data_array)
        # # 将NumPy数组转换为嵌套列表
        # nested_list = normalized_data.tolist()
        df_embed = pd.DataFrame(unified_embed_pkl)
        if args.sample_number > 1:
            max_sample_number = min(df_embed.shape[0], args.sample_number)
            df_embed = df_embed.sample(n=max_sample_number, random_state=args.seed)
        df_embeds = pd.concat([df_embeds, df_embed], axis=0)

    embed_arr = np.stack(df_embeds["embedding"].values)
    # 当出现除以0或者inf的情况时，需设置init="random"
    reducer = TSNE(n_components=2, random_state=args.seed, perplexity=10, init="random")
    embedding_2d = reducer.fit_transform(embed_arr)
    df_embeds["tsne_0"] = embedding_2d[:, 0].tolist()
    df_embeds["tsne_1"] = embedding_2d[:, 1].tolist()

    # 过滤离群点
    X = df_embeds[['tsne_0', 'tsne_1']].values
    # 使用DBSCAN算法识别离群点
    db = DBSCAN(eps=10, min_samples=10)  # 这里的eps和min_samples参数需要根据数据调整
    labels = db.fit_predict(X)
    # 将标签添加到DataFrame中
    df_embeds['dbscan_label'] = labels
    # 过滤掉离群点，-1表示离群点
    df_embeds_no_outliers = df_embeds[df_embeds['dbscan_label'] != -1]

    plt.figure(figsize=(12, 12))
    ax = sns.scatterplot(x="tsne_0", y="tsne_1", hue="labels", style="names", data=df_embeds_no_outliers,
                         palette="Set2")
    name = os.path.basename(os.path.dirname(args.input_dir))
    plt.title(f'{name} TSNE')
    plt.legend().set_visible(False)
    plt.savefig(os.path.join(args.output_dir, f"{name}_tsne.png"))
    logger.info("tsne image save to: {}".format(os.path.join(args.output_dir, f"{name}_tsne.png")))


if __name__ == '__main__':
    main()

import argparse
import glob
import os
import sys

root_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.insert(0, root_path)

import numpy as np
import pandas as pd
import seaborn as sns

from transformers import set_seed
from matplotlib import pyplot as plt
from sklearn.manifold import TSNE

from src.self_logger import logger


def parse_args():
    parse = argparse.ArgumentParser(description='Probiotic data analysis')
    parse.add_argument("-ebd", '--embed_dir', type=str, help='embed_dir',
                       default="/home/share/huadjyin/home/s_sukui/03_project/01_GeneLLM/genomicsLLM/outputs/Probiotic/test_gpb_manual_predict_NTLoraForClassifier/pkls")
    parse.add_argument("-opd", '--output_dir', type=str, help='output_dir',
                       default="/home/share/huadjyin/home/s_sukui/03_project/01_GeneLLM/genomicsLLM/outputs/Probiotic/test_gpb_manual_predict_NTLoraForClassifier")
    parse.add_argument("-seed", '--seed', type=int, default=42, help='embed_dir')
    parse.add_argument("-sn", '--sample_size', type=int, default=100, help='embed_dir')
    args = parse.parse_args()
    return args


def main():
    args = parse_args()
    set_seed(args.seed)
    logger.info(f"args: {args}")
    embed_pkl_paths = glob.glob(os.path.join(args.embed_dir, "*.pkl"))

    df_embeds = pd.DataFrame()
    for embed_pkl_path in embed_pkl_paths:
        # TODO 这里需要和predict的pkl字段进行统一， 获取label，embedding，name @王楚遥负责
        embed_pkl = np.load(embed_pkl_path, allow_pickle=True)
        df_embed = pd.DataFrame(embed_pkl.values()).sample(args.sample_size, random_state=args.seed)
        df_embeds = pd.concat([df_embeds, df_embed], axis=0)

    embed_arr = np.stack(df_embeds["embedding"].values)
    reducer = TSNE(n_components=2, random_state=args.seed, perplexity=10)
    embedding_2d = reducer.fit_transform(embed_arr)
    df_embeds["tsne_0"] = embedding_2d[:, 0].tolist()
    df_embeds["tsne_1"] = embedding_2d[:, 1].tolist()

    plt.figure(figsize=(12, 12))
    ax = sns.scatterplot(x="tsne_0", y="tsne_1", hue="label", data=df_embeds)
    name = os.path.basename(args.embed_dir)
    plt.title(f'{name} TSNE')
    # plt.legend()
    plt.savefig(os.path.join(args.output_dir, "tsne.png"))
    logger.info("tsne image save to: {}".format(os.path.join(args.output_dir, "tsne.png")))


if __name__ == '__main__':
    main()

import argparse
import glob
import os
import sys

from transformers import set_seed

root_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.insert(0, root_path)

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
from sklearn.metrics import adjusted_rand_score, silhouette_score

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


def tsne_cluster(embedding: np.ndarray, labels: np.ndarray, name="TSNE", seed=42, save_path=None):
    np.random.seed(seed)
    logger.info(f"embedding shape: {embedding.shape}, label shape: {labels.shape}")
    logger.info("label classes: {}".format(np.unique(labels)))
    index2label = {index: str(label) for index, label in enumerate(np.unique(labels))}
    label2index = {label: index for index, label in index2label.items()}

    n_clusters = len(np.unique(labels))
    kmeans = KMeans(n_clusters=n_clusters, random_state=seed)
    predicted_labels = kmeans.fit_predict(embedding)

    ari = adjusted_rand_score(labels, predicted_labels)
    logger.info(f"Adjusted Rand Index (ARI): {ari}")

    label_indexs = [label2index[str(index)] for index in labels]
    silhouette_avg = silhouette_score(embedding, np.array(label_indexs))
    logger.info(f"Silhouette Score: {silhouette_avg}")

    # TSNE reduce dimension
    reducer = TSNE(n_components=2, random_state=seed, perplexity=10)
    embedding_2d = reducer.fit_transform(embedding)

    colors = ['red', 'green', 'blue', 'orange', 'purple']
    labels_unique = np.unique(labels)[:len(colors)]
    logger.info(f"show first {len(colors)} labels")

    # show figure
    plt.figure(figsize=(12, 12))
    for i, label in enumerate(labels_unique):
        sns.scatterplot(
            embedding_2d[labels == label, 0],
            embedding_2d[labels == label, 1],
            color=colors[i],
            label=f"{label}",
            s=50
        )

    plt.title(f'{name}. ARI:{ari:.2f}, Silhouette:{silhouette_avg:.2f}')
    plt.xlabel('TSNE Dimension 1')
    plt.ylabel('TSNE Dimension 2')
    plt.legend()
    if save_path is not None and os.path.exists(os.path.dirname(save_path)):
        logger.info(f"{name} image save to: {save_path}")
        plt.savefig(save_path)


def main():
    args = parse_args()
    set_seed(args.seed)
    logger.info(f"args: {args}")
    embed_pkl_paths = glob.glob(os.path.join(args.embed_dir, "*.pkl"))

    df_embeds = pd.DataFrame()
    for embed_pkl_path in embed_pkl_paths:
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
    plt.savefig(os.path.join(args.output_dir, "tsne.png"))
    logger.info("tsne image save to: {}".format(os.path.join(args.output_dir, "tsne.png")))


if __name__ == '__main__':
    main()

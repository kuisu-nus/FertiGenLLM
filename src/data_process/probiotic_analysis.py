import glob
import os.path

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from src.self_logger import logger


def group_static(dir_path: str, save_path: str):
    """score group static"""
    logger.info(f"start group static: {dir_path}")
    probiotic_predict_files = glob.glob(f"{dir_path}/*CNGB*_500_no_lap.csv")
    plt.style.use('ggplot')

    plt.figure(figsize=(10, 6))
    df_groups = pd.DataFrame({"group": [5, 6, 7, 8, 9]})
    for file in probiotic_predict_files:
        name = os.path.basename(file).split("_500_no_lap.csv")[0].split("test_result_")[1].split(".filter")[0]
        df = pd.read_csv(file, header=0)
        df["group"] = df["prob_value"].apply(lambda x: int(x * 10))

        df_probs = np.asarray(df["prob_2"].tolist())  # It's the probability of a growth fragment
        sns.kdeplot(df_probs, label=name)

        df_group = df[df["predicts"] == 1][["prob_value", "group"]].groupby("group").count()
        df_group.rename(columns={"prob_value": name}, inplace=True)
        df_groups = pd.merge(df_groups, df_group.round(), on="group", how="left")
    plt.legend()
    plt.xlabel('Probability Value')
    plt.ylabel('Density')
    plt.title('KDE Plot of Different Samples')
    plt.savefig(os.path.join(save_path, "probs_distribution.png"))

    # 绘制>0.5的片段分布
    # plt.figure(figsize=(10, 6))
    # df_groups.to_csv(os.path.join(save_path, "group_static.csv"), index=False)
    # gpb_group = df_groups.to_dict(orient="list")
    # counts =[]
    # groups = []
    # names = []
    # group = gpb_group.pop("group")
    # for name, count in gpb_group.items():
    #     counts.extend(count)
    #     names.extend([name for _ in range(len(count))])
    #     groups.extend(group)
    # df_gpb_group = pd.DataFrame({"group": groups, "count": counts, "name": names})
    # # TODO 自动绘制分布图还未完成
    # sns.histplot(df[df["predicts"] == 1], x="prob_value", hue="group", multiple="stack")
    # plt.savefig(os.path.join(save_path, "gpb_group_distribution.png"))



def show_group_static(dir_path: str, save_path: str):
    """score group static"""
    logger.info(f"start group static: {dir_path}")
    probiotic_predict_files = glob.glob(f"{dir_path}/*CNGB*_500_no_lap.csv")
    plt.style.use('ggplot')

    results = {"names": [], "probs": [], "labels": []}
    for file in probiotic_predict_files:
        name = os.path.basename(file).split("_500_no_lap.csv")[0].split("test_result_")[1].split(".filter")[0]
        df = pd.read_csv(file, header=0)

        probs = df["prob_2"].tolist()
        labels = df["labels"].tolist()
        names = [name for _ in range(len(probs))]
        results["probs"].extend(probs)
        results["labels"].extend(labels)
        results["names"].extend(names)

    df_result = pd.DataFrame(results)
    grid = sns.FacetGrid(df_result, col="names", hue="names", col_wrap=5, height=3, sharex=True, sharey=True)
    grid.map(sns.kdeplot, "probs")
    grid.fig.tight_layout(w_pad=1)
    plt.xlabel('Probability Value')
    plt.ylabel('Density')
    plt.title('KDE Plot of Different Samples')
    plt.savefig(os.path.join(save_path, "show_group_static.png"))


if __name__ == '__main__':
    path = "/home/share/huadjyin/home/s_sukui/03_project/01_GeneLLM/genomicsLLM/outputs/Test_GPB/low/low_classifier_NTLoraForClassifier/"
    save_path = "/home/share/huadjyin/home/s_sukui/03_project/01_GeneLLM/genomicsLLM/outputs/Test_GPB/low/low_classifier_NTLoraForClassifier/"
    group_static(path, save_path)
    show_group_static(path, save_path)

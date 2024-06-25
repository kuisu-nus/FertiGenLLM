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

    df_groups = pd.DataFrame({"group": [5, 6, 7, 8, 9, 10]})
    for file in probiotic_predict_files:
        name = os.path.basename(file).split("_500_no_lap.csv")[0].split("test_result_")[1]
        df = pd.read_csv(file, header=0)
        df["group"] = df["prob_value"].apply(lambda x: int(x * 10))

        df_probs = np.asarray(df["prob_2"].tolist())  # It's the probability of a growth fragment
        sns.distplot(df_probs, label=name)

        df_group = df[df["predicts"] == 1][["prob_value", "group"]].groupby("group").count()
        df_group.rename(columns={"prob_value": name}, inplace=True)
        df_groups = pd.merge(df_groups, df_group.round(), on="group", how="left")
    plt.legend()
    plt.xlabel('Probability Value')
    plt.ylabel('Density')
    plt.title('KDE Plot of Different Samples')
    plt.savefig(os.path.join(save_path, "probs_distribution.png"))
    df_groups.to_csv(os.path.join(save_path, "group_static.csv"), index=False)


if __name__ == '__main__':
    path = "/home/share/huadjyin/home/s_sukui/03_project/01_GeneLLM/genomicsLLM/outputs/Test_GPB/low/low_classifier_NTLoraForClassifier/"
    save_path = "/home/share/huadjyin/home/s_sukui/03_project/01_GeneLLM/genomicsLLM/outputs/Test_GPB/low/low_classifier_NTLoraForClassifier/"
    group_static(path, save_path)

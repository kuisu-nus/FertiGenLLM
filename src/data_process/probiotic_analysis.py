# -*- coding: utf-8 -*
import argparse
import glob
import os.path
import sys
from typing import Optional

root_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.insert(0, root_path)

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from src.self_logger import logger


def parse_args():
    parse = argparse.ArgumentParser(description='Probiotic data analysis')
    parse.add_argument("-np", '--negative_path', required=True, type=str, help='negative_path')
    parse.add_argument("-pp", '--positive_path', default=None, type=str, help='positive_path')
    parse.add_argument("-sp", '--save_path', required=True, type=str, help='save path')
    args = parse.parse_args()
    return args


# TODO: 根据预测结果输出的pkl文件，进行相关统计分析，这里需要和王楚遥确定输入的字段，相关适配由@孙浩童完成
def group_static(negative_dir_path: str, save_path: str, positive_dir_path: Optional[str] = None):
    """score group static, 绘制直方图"""
    logger.info(f"start group static: negative_dir_path: {negative_dir_path}")
    negative_files = glob.glob(f"{negative_dir_path}/predict_result_*_500_no_lap.csv")
    if positive_dir_path is not None:
        logger.info(f"start group static: positive_dir_path: {positive_dir_path}")
        positive_files = glob.glob(f"{positive_dir_path}/predict_result_*_500_no_lap.csv")
    else:
        positive_files = []
    logger.info(f"negative_files: {len(negative_files)}, positive_files: {len(positive_files)}")
    probiotic_predict_files = negative_files + positive_files

    plt.style.use('ggplot')
    plt.figure(figsize=(10, 6))

    df_results = pd.DataFrame()
    for file in probiotic_predict_files:
        name = os.path.basename(file).split("_500_no_lap.csv")[0].split("predict_result_")[1].split(".filter")[0]
        df = pd.read_csv(file, header=0)
        df["name"] = [name for _ in range(len(df))]
        df["prob_group"] = df["prob_1"].apply(lambda x: int(x * 10))
        df_results = pd.concat([df_results, df], axis=0)

    df_results.to_csv(os.path.join(save_path, "all_predicts.csv"), index=False)
    grid = sns.FacetGrid(df_results, col="labels", hue="name", col_wrap=2, height=6, sharex=True, sharey=True)
    grid.map(sns.kdeplot, "prob_1")
    # grid.add_legend(adjust_subtitles=False)

    plt.savefig(os.path.join(save_path, "probs_distribution.png"))

    # plt probs distribution in [0.6~1.0]
    grid = sns.FacetGrid(df_results[df_results["prob_group"] > 5], row="labels", col="prob_group", hue="name",
                         height=6, sharex=True, sharey=True)  # 当出现异常峰的时候，需要将sharey设置为False
    # grid.set(ylim=(0, 100))
    grid.map(sns.kdeplot, "prob_1")
    # grid.add_legend(adjust_subtitles=True)
    # plt.legend()

    plt.savefig(os.path.join(save_path, "probs_distribution_0.6_1.0.png"))


def show_group_static(dir_path: str, save_path: str):
    """score group static"""
    logger.info(f"start group static: {dir_path}")
    probiotic_predict_files = glob.glob(f"{dir_path}/*CNGB*_500_no_lap.csv")
    plt.style.use('ggplot')

    results = {"names": [], "probs": [], "labels": []}
    for file in probiotic_predict_files:
        name = os.path.basename(file).split("_500_no_lap.csv")[0].split("test_result_")[1].split(".filter")[0]
        df = pd.read_csv(file, header=0)

        probs = df["prob_1"].tolist()
        labels = df["labels"].tolist()
        names = [name for _ in range(len(probs))]
        results["probs"].extend(probs)
        results["labels"].extend(labels)
        results["names"].extend(names)

    df_result = pd.DataFrame(results)
    grid = sns.FacetGrid(df_result, col="names", hue="names", col_wrap=5, height=3, sharex=True, sharey=True)
    grid.map(sns.kdeplot, "probs")
    grid.set(ylim=(0, 300))
    grid.add_legend()

    grid.fig.tight_layout(w_pad=1)
    plt.xlabel('Probability Value')
    plt.ylabel('Density')
    plt.title('KDE Plot of Different Samples')
    plt.savefig(os.path.join(save_path, "show_group_static.png"))


def main():
    args = parse_args()
    logger.info(f"args: {args}")
    os.makedirs(args.save_path, exist_ok=True)
    group_static(args.negative_path, args.save_path, args.positive_path, )
    # show_group_static(args.positive_path, args.save_path)


if __name__ == '__main__':
    # negative_path = "D:/03_data/11_MAT_DATA/06_data/probiotics/low/result/"
    # positive_path = "D:/03_data/11_MAT_DATA/06_data/probiotics/high/result/"
    # save_path = "D:/03_data/11_MAT_DATA/06_data/probiotics/"
    # group_static(negative_path, positive_path, save_path)
    main()
    # show_group_static(positive_path, save_path)

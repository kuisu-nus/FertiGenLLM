#!/usr/bin/python
# coding: gbk
import os
import pandas as pd
import matplotlib.pyplot as plt
import pickle
import numpy as np
import sys
import seaborn as sns
import random
import tqdm
import glob


'''
NT-V2
-------------------------500_split----------------------------
dataset                    dict                                                                                 select_column
test.txt                   dict_keys(['embedding', 'predict_1', 'predicts', 'prob'])                            --> predict_1
test_gpb_manual.txt        dict_keys(['sample_name', 'seqs_paths', 'seqs_labels', 'model_predict'])             --> model_predict 
                           --> model_predict --> dict_keys(['embedding', 'predict_1', 'predicts', 'prob'])      --> predict_1
test_gpb_wet.txt           dict_keys(['paths', 'labels', 'predict_1', 'predicts', 'prob_1', 'embedding'])       --> predict_1
train.txt                  dict_keys(['paths', 'labels', 'predict_1', 'predicts', 'prob_1', 'embedding'])       --> predict_1
-------------------------500_split----------------------------
predict_pkl_or_txt = "/home/share/huadjyin/home/s_sukui/02_data/07_genomics_data/Probiotics/integrations/nt_lora/RCtrlB_GPB/test.txt"
save_path = '/home/share/huadjyin/home/sunhaotong/trash/feature_score/500split/feature_score_of_all_500split_predict_1/NT_lora/' 保存了predict_1的概率分布图
save_path = '/home/share/huadjyin/home/sunhaotong/trash/feature_score/500split/feature_score_of_all_500split/NT_lora/' 保存了prob_1/prob的概率分布图
'''



'''
以NT-V2为例
---------------------------ORF--------------------------------
dataset                    dict                                                                                 select_column
test[...].pkl              dict_keys(['sample_name', 'prob', 'sample_label'])                                   --> prob
test_manual[...].pkl       dict_keys(['sample_name', 'prob', 'sample_label'])                                   --> prob
test_wet[...].pkl          dict_keys(['sample_name', 'prob', 'sample_label'])                                   --> prob
train[...].pkl             dict_keys(['sample_name', 'prob', 'sample_label'])                                   --> prob
---------------------------ORF--------------------------------
predict_pkl_or_txt = "q"
save_path = '/home/share/huadjyin/home/sunhaotong/trash/feature_score/ORF/feature_score_of_all_ORF/NT_lora/' 保存了prob的概率分布图
'''


def select_from_box(sorted_list, num_to_select=100, num_boxes=10, random_seed=42):
    random.seed(random_seed)
    selected_list = []
    # 确保输入列表的长度至少为100
    if len(sorted_list) < num_to_select:
        raise ValueError("输入的列表长度不足以选择100个数字")
    # 计算每个箱子的数字数量
    num_per_box = len(sorted_list) // num_boxes
    # 创建箱子，并将原始列表分割到这些箱子中
    boxes = [list(sorted_list[i * num_per_box:(i + 1) * num_per_box]) for i in range(num_boxes)]
    # 从每个箱子中随机抽取10个数字
    for box in boxes:
        selected_list = selected_list + random.sample(box, 10)  # random.sample函数用于随机抽样
    return selected_list

def original_code():
    # 以下是原版代码，批量处理models_folder_path下所有模型（NT\ST）的每个数据集预测结果的pkl文件
    # 以NT（实际为NTlora）为例，其文件夹下有
    # test_manual_predict_NTLoraForClassifier.pkl
    # test_predict_NTLoraForClassifier.pkl
    # test_wet_predict_NTLoraForClassifier.pkl
    # train_predict_NTLoraForClassifier.pkl
    # val_predict_NTLoraForClassifier.pkl
    # 依次处理以上5个文件后，将结果保存在save_path下的NT文件夹中，然后再进入ST文件夹处理
    models_folder_path = "/home/share/huadjyin/home/s_sukui/liner/data/ml_input/20240711/"
    save_path = ""
    for model_folder in os.listdir(models_folder_path):
        # if model_folder != 'NT':
        #     continue
        model_path = os.path.join(models_folder_path, model_folder)
        os.makedirs(os.path.join(save_path, model_folder), exist_ok=True)
        # 确保是文件夹
        count = 0
        if os.path.isdir(model_path):
            # 遍历该模型文件夹中的所有pkl文件
            for csv_file in os.listdir(model_path):
                if csv_file.endswith('.pkl'):
                    # if not csv_file.startswith('test_manual'):
                    #     continue
                    file_path = os.path.join(model_path, csv_file)
                    with open(file_path, 'rb') as file_path:
                        data_list = pickle.load(file_path)
                    # 创建一个空的DataFrame，列名为index, label, score1, score2, ..., score100
                    df = pd.DataFrame()
                    # 遍历列表中的每个字典元素
                    for i, item in enumerate(data_list):
                        # 提取prob数组并排序
                        prob_values = np.sort(item['prob'])
                        # print(f"第{i}个样本的特征数目为{len(prob_values)}")
                        # # # TODO: 绘制样本所有ORF片段的特征分数分布
                        # # test_function()
                        # # 创建直方图
                        # plt.figure(figsize=(10, 6))
                        # plt.hist(prob_values, bins=10, alpha=0.75)  # bins参数定义了直方图的箱数，alpha定义了透明度
                        # # 添加标题和标签
                        # plt.title('Histogram Example')
                        # plt.xlabel('Value')
                        # plt.ylabel('Frequency')
                        # # 显示图形
                        # plt.show()
                        # plt.savefig(f'feature_score_{csv_file.split(".")[0]}_label={item["sample_label"]}_i={i}.png')
                        # 如果直接选前50和后50，就注释掉下面这行代码
                        # prob_values = select_from_box(prob_values)
                        # first_half = prob_values[:50]
                        # second_half = prob_values[-50:]
                        # 将处理后的prob值添加到DataFrame中
                        df1 =pd.DataFrame({
                            'name': i,
                            'label': item['sample_label'],
                            # **{j: value for j, value in enumerate(first_half)},
                            # **{j+50: value for j, value in enumerate(second_half)}
                            **{j: value for j, value in enumerate(prob_values)},
                        }, index = [i])
                        df = pd.concat([df, df1], ignore_index=True)
                    # name,label,score1,score2,...,score100
                    # 1,0,88,92,...
                    # 2,1,75,85,...
                    # ...
                    # 为了绘图，我们需要将数据转换为一个长格式，而不是宽格式
                    df = pd.melt(df, id_vars=['name', 'label'], var_name='score_name', value_name='score')
                    # name, label, score_name, score
                    # 1, 0, score1, 88
                    # 1, 0, score2, 92
                    # ...
                    # 2, 1, score1, 75
                    # 2, 1, score2, 85
                    # ...
                    # 去除异常值
                    df = df[df['score'] != -1]
                    df.dropna(subset=['score'], inplace=True)
                    df.reset_index(inplace=True, drop=True)
                    plt.style.use('ggplot')
                    # 创建一个空的图形
                    plt.figure(figsize=(10, 6))
                    # 创建一个FacetGrid对象，以index为行，label为列
                    g = sns.FacetGrid(df, col='label', hue='name', col_wrap=2, height=6, sharex=True, sharey=True)
                    # 绘制每个分数列的分布图
                    g.map(sns.kdeplot, 'score')  # 你需要将'分数列名'替换为实际的列名
                    # 设置图例和标题
                    # plt.legend()
                    # plt.title(f'Model: {model_folder}, File: {csv_file}')
                    plt.show()
                    # 保存图像
                    plt.savefig(os.path.join(save_path, model_folder, 'feature_score_' + csv_file).replace('.pkl', '.png'))
                    # 关闭当前图形，以避免图像重叠
                    plt.close()
                    # # 分区间作图
                    # # plt probs distribution in [0.6~1.0]
                    # df["score_group"] = df["score"].apply(lambda x: int(x * 10))
                    # grid = sns.FacetGrid(df[df["score_group"] > 5], row="label", col="score_group", hue="name", height=6, sharex=True, sharey=False)
                    # # 当出现异常峰的时候，需要将sharey设置为False
                    # # grid.set(ylim=(0, 100))
                    # grid.map(sns.kdeplot, "score")
                    # # grid.add_legend(adjust_subtitles=True)
                    # # plt.legend()
                    # plt.savefig(os.path.join(save_path, model_folder, 'feature_score_0.6_1.0_' + csv_file).replace('.csv', '.png'))

def get_txt_input(input_dir: str, save_txt_path: str = None):
    # 以下代码用于将predict结果的pickles文件路径写入txt文件
    # 后面也许会用到筛选，因此备份

    # # 处理test_wet和test_manual
    # input_dir = [
    #     "/home/share/huadjyin/home/wangchuyao1/gllm/data/model_predict/20240725/Ctrl305_NT/test_wet_NT_Probiotic_Classifier_NTLoraForClassifier/pickles/",
    # ]
    # # 如果不筛选，就上下（上：input_dir，下：candidate_dirs）对应，如下
    # candidate_dirs = [
    #     "/home/share/huadjyin/home/s_sukui/02_data/07_genomics_data/Probiotics/ORF/GPB400_PGB_CtrlB305/sample_task/test_wet/",
    # ]
    # txt_file_save_path = "/home/share/huadjyin/home/sunhaotong/trash/ml_input/orf_nt_cls_2500/GPB400_PGB_CtrlB305/"
    # for index, candidate_dir in enumerate(candidate_dirs):
    #     candidate_names = []
    #     pkl_list = []
    #     dataset_sample_names = glob.glob(f'{candidate_dir}/*')
    #     dataset_sample_names = ['.'.join(os.path.basename(name).split('.')[:-1]) for name in dataset_sample_names]
    #     candidate_names = [name + '.pkl' for name in dataset_sample_names]
    #     input_sample_names = os.listdir(input_dir[index])
    #     for pkl in input_sample_names:
    #         pkl_path = os.path.join(input_dir[index], pkl)
    #         if pkl in candidate_names:
    #             pkl_list.append(pkl_path)
    #     # 将pkl_list写入txt文件
    #     with open(f'{txt_file_save_path}/{candidate_dir.rstrip("/").split("/")[-1]}.txt', 'w') as f:
    #         for pkl in pkl_list:
    #             f.write(pkl + '\n')


    # # 处理test
    # input_dir = [
    #     "/home/share/huadjyin/home/wangchuyao1/gllm/data/model_predict/20240725/PGB_GPB/NT/test_classifier_NTLoraForClassifier/pickles/",
    # ]
    # # 此处是从GPB、PGB、RCtrlB中筛选test中的样本来绘制特征分数分布图
    # candidate_dir = "/home/share/huadjyin/home/s_sukui/02_data/07_genomics_data/Probiotics/ORF/PGB_GPB_80/sample_task/test/"
    # # 如果不筛选，则上下对应，即
    # # candidate_dir = [
    # #     "/home/share/huadjyin/home/s_sukui/02_data/07_genomics_data/Probiotics/ORF/PGB_GPB_80/sample_task/GPB/",
    # #     "/home/share/huadjyin/home/s_sukui/02_data/07_genomics_data/Probiotics/ORF/PGB_GPB_80/sample_task/PGB/"
    # # ]
    # txt_file_save_path = "/home/share/huadjyin/home/sunhaotong/trash/ml_input/orf_nt_cls_2500/PGB_GPB_80/"
    # candidate_names = []
    # pkl_list = []
    # dataset_sample_names = glob.glob(f'{candidate_dir}/*')
    # dataset_sample_names = ['.'.join(os.path.basename(name).split('.')[:-1]) for name in dataset_sample_names]
    # candidate_names = [name + '.pkl' for name in dataset_sample_names]
    # for pkls_path in input_dir:
    #     input_sample_names = os.listdir(pkls_path)
    #     for pkl in input_sample_names:
    #         pkl_path = os.path.join(pkls_path, pkl)
    #         if pkl in candidate_names:
    #             pkl_list.append(pkl_path)
    # # 将pkl_list写入txt文件
    # with open(f'{txt_file_save_path}/{candidate_dir.rstrip("/").split("/")[-1]}.txt', 'w') as f:
    #     for pkl in pkl_list:
    #         f.write(pkl + '\n')
    #
    pkl_list = []
    input_sample_names = os.listdir(input_dir)
    for pkl in input_sample_names:
        pkl_path = os.path.join(input_dir, pkl)
        pkl_list.append(pkl_path)
    # 将pkl_list写入txt文件
    save_txt_file_path = f'{save_txt_path}/{"_".join(input_dir.rstrip("/").split("/")[-2].split("_")[:-2])}.txt'
    with open(save_txt_file_path, 'w') as f:
        for pkl in pkl_list:
            f.write(pkl + '\n')
    return save_txt_file_path

def main(predict_pkl_or_txt: str, save_feature_score_path: str):
    # 对输入txt和pkl做兼容处理
    if os.path.basename(predict_pkl_or_txt.rstrip("/")).endswith(".txt"):
        data_list = []
        with open(predict_pkl_or_txt, 'r') as file:
            paths = file.readlines()
        # 遍历每个样本的pkl文件
        for pkl_path in paths:
            with open(pkl_path.rstrip(), 'rb') as file_path:
                sample_dict = pickle.load(file_path)
            if 'model_predict' in sample_dict:
                sample_dict['prob'] = sample_dict['model_predict']['prob']
                # print(sample_dict['prob'])
            else:
                sample_dict['prob'] = sample_dict['prob']
                # print(sample_dict['prob'])
            data_list.append(sample_dict)
    elif os.path.basename(predict_pkl_or_txt.rstrip("/")).endswith(".pkl"):
        with open(predict_pkl_or_txt, 'rb') as file_path:
            data_list = pickle.load(file_path)

    # 创建一个空的DataFrame，列名为index, label, score1, score2, ..., score100
    df = pd.DataFrame()
    # 遍历列表中的每个字典元素
    for i, item in tqdm.tqdm(enumerate(data_list)):
        prob_values = np.sort(item['prob'])
        if 'labels' in item:
            label = item['labels'][0]
        elif 'seqs_labels' in item:
            label = item['seqs_labels'][0]
        elif 'sample_label' in item:
            label = item['sample_label']
        # print(f"第{i}个样本的特征数目为{len(prob_values)}")
        df1 = pd.DataFrame({
            'name': i,
            'label': label,
            **{j: value for j, value in enumerate(prob_values)},
        }, index=[i])
        df = pd.concat([df, df1], ignore_index=True)
    df = pd.melt(df, id_vars=['name', 'label'], var_name='score_name', value_name='score')
    df = df[df['score'] != -1]
    df.dropna(subset=['score'], inplace=True)
    df.reset_index(inplace=True, drop=True)
    plt.style.use('ggplot')
    plt.figure(figsize=(10, 6))
    g = sns.FacetGrid(df, col='label', hue='name', col_wrap=2, height=6, sharex=True, sharey=True)
    g.map(sns.kdeplot, 'score')
    name = os.path.basename(predict_pkl_or_txt.rstrip("/"))
    plt.show()
    plt.savefig(os.path.join(save_feature_score_path, 'feature_score_' + name).replace('.txt', '.png').replace('.pkl', '.png'))
    plt.close()


    # 分区间作图，如果不需要就注释掉
    # plt probs distribution in [0.6~1.0]
    df["score_group"] = df["score"].apply(lambda x: int(x * 10))
    grid = sns.FacetGrid(df[df["score_group"] > 5], row="label", col="score_group", hue="name", height=6, sharex=True, sharey=False)
    # 当出现异常峰的时候，需要将sharey设置为False
    grid.map(sns.kdeplot, "score")
    plt.savefig(os.path.join(save_feature_score_path, 'feature_score_0.6_1.0_' + name).replace('.txt', '.png').replace('.pkl', '.png'))


if __name__ == '__main__':
    input_dir = "/home/share/huadjyin/home/wangchuyao1/gllm/data/model_predict/20240725/PGB_GPB/NT/test_classifier_NTLoraForClassifier/pickles/"
    # 保存输入txt文件的路径
    save_txt_path = "/home/share/huadjyin/home/sunhaotong/trash"
    predict_pkl_or_txt = get_txt_input(input_dir=input_dir, save_txt_path=save_txt_path)
    save_feature_score_path = "/home/share/huadjyin/home/sunhaotong/trash/feature_score/ORF/nt_cls_2500_ORF/"
    main(predict_pkl_or_txt, save_feature_score_path)
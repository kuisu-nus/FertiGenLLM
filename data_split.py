import os
import random
from multiprocessing import Pool

import numpy as np
import tqdm


def write_txt(path, strs, header_flag=False):
    with open(path, "a+") as f:
        if header_flag:
            f.write('\n')
        f.write(strs)


def _write_full_path_data(full_path: str, data_name: str, _save_path: str):
    """
    probiotics_data_process的写入模块
    Args:
        full_path:
        data_name:
        _save_path:

    Returns:

    """
    data_path = os.path.join(full_path, data_name)
    data_path = [os.path.join(data_path, i) for i in os.listdir(data_path)]

    txt_path = os.path.join(_save_path, f"{data_name.replace('_1000_fifth_lap', '')}.txt")
    flag = os.path.exists(txt_path)
    write_txt(txt_path, "\n".join(data_path), flag)


def write_call(data_path: str, _save_path: str, data_name: str = None):
    pool = Pool()
    data_names = os.listdir(data_path)
    for i in tqdm.tqdm(data_names):
        pool.apply_async(_write_full_path_data, args=(data_path, i, _save_path,))
    print(f"sample_task {data_name} write to {_save_path}")
    pool.close()
    pool.join()


def probiotics_data_process(_orf_path: str = None, _sp1000_path: str = None, _save_path: str = None,
                            _species_name_dir: dict = None):
    """
    file from _orf_path and _sp1000_path species_name_dir[k] to _save_path _species_name_dir[v]
    Args:
        _orf_path:
        _sp1000_path:
        _save_path:
        _species_name_dir:

    Returns:

    """
    for k, v in _species_name_dir.items():
        if _orf_path:
            orf_full_path = os.path.join(_orf_path, k)
            if not os.path.exists(orf_full_path):
                print(f"{orf_full_path} or not exist orf pass {v} ")
                continue

            os.makedirs(os.path.join(_save_path, v), exist_ok=True)
            write_call(orf_full_path, os.path.join(_save_path, v), "orf")
        if _sp1000_path:
            sp1000_full_path = os.path.join(_sp1000_path, k)
            if not os.path.exists(sp1000_full_path):
                print(f" {sp1000_full_path} not exist split1K pass {v} ")
                continue

            os.makedirs(os.path.join(_save_path, v), exist_ok=True)
            write_call(sp1000_full_path, os.path.join(_save_path, v), "sp1000")


def split_list_by_ratio(lst, ratios):
    """
    使用numpy将列表按照给定比例随机切分。

    :param lst: 原始列表。
    :param ratios: 一个元组或列表，表示切分后各部分的比例。
    :return: 按照比例切分的列表。
    """
    ratios = np.array(ratios)
    assert np.sum(ratios) == 1, "比例不为1"
    np.random.shuffle(lst)
    return np.split(lst, [int(len(lst) * ratios[0]), int(len(lst) * (ratios[0] + ratios[1]))])


def open_and_write(open_path, save_path):
    """
    打开一个文件，写入另一个文件
    Args:
        open_path:
        save_path:

    Returns:

    """
    with open(open_path, "r") as f:
        write_txt(save_path, f.read())


def probiotics_data_split(sample_path: str, species_name: list, ratios=(0.8, 0.1, 0.1)):
    """
    split to train,test,val
    Args:
        sample_path:
        species_name:
        ratios:

    Returns:
    """
    # 获取所有样本
    all_data_name = []
    for specie in species_name:
        specie_path = os.path.join(sample_path, specie)
        specie_data_name = [os.path.join(specie_path, i) for i in os.listdir(specie_path)]
        all_data_name = all_data_name + specie_data_name
    train, val, test = split_list_by_ratio(all_data_name, ratios)

    pool = Pool()

    os.makedirs(os.path.join(sample_path, "train"), exist_ok=True)
    for i in tqdm.tqdm(train):
        pool.apply_async(open_and_write, args=(i, os.path.join(sample_path, "train", os.path.basename(i)),))
    print(f"sample_task train write to {sample_path}")

    os.makedirs(os.path.join(sample_path, "test"), exist_ok=True)
    for i in tqdm.tqdm(test):
        pool.apply_async(open_and_write, args=(i, os.path.join(sample_path, "test", os.path.basename(i)),))
    print(f"sample_task test write to {sample_path}")

    os.makedirs(os.path.join(sample_path, "val"), exist_ok=True)
    for i in tqdm.tqdm(val):
        pool.apply_async(open_and_write, args=(i, os.path.join(sample_path, "val", os.path.basename(i)),))
    print(f"sample_task val write to {sample_path}")

    pool.close()
    pool.join()


def sample_2_seq(sample_path: str, seq_path: str):
    flag = False
    for i in tqdm.tqdm(os.listdir(sample_path)):
        with open(os.path.join(sample_path, i), "r") as f:
            write_txt(seq_path, f.read(), flag)
        flag = True
    print(f"seq_task test write to {seq_path}")


def _write_predict_2_integration(data_dir: str, integration_path: str, dir_name: str):
    save_names = dir_name.split("_")
    if save_names[0] == "test" and save_names[1] in ["manual", "wet"]:
        save_name = save_names[0] + "_" + save_names[1]
    else:
        save_name = save_names[0]
    save_path = os.path.join(integration_path, f"{save_name}.txt")
    pickles_path = [os.path.join(data_dir, pickle) for pickle in os.listdir(data_dir)]
    write_txt(save_path, "\n".join(pickles_path))


def predict_2_integration(predict_path: str, integration_path: str):
    os.makedirs(integration_path, exist_ok=True)
    predict_dirs = os.listdir(predict_path)
    pool = Pool()
    for i in predict_dirs:
        data_dir = os.path.join(predict_path, i, "pickles")
        if not os.path.exists(data_dir):
            print(f"{data_dir} not exists pass")
            continue
        pool.apply_async(_write_predict_2_integration, args=(data_dir, integration_path, i,))
    pool.close()
    pool.join()


def set_random(seed: int = 42):
    np.random.seed(seed)
    random.seed(seed)


if __name__ == '__main__':
    # ORF_path = "/home/share/huadjyin/home/s_kangqiang/Data/Plant_Soil_Probiotics/Preprocessing_ORF_Filtered/"
    sp1000_path = "/home/share/huadjyin/home/s_kangqiang/Data/Plant_Soil_Probiotics/Cutting_Seq_1000split_fifthoverlap/"
    save_path = "/home/share/huadjyin/home/s_sukui/02_data/07_genomics_data/Probiotics/split_1000/"
    species_name_dir = {
        "Growth-promoting_Bacteria": "GPB",
        "Low-scoring_Bacteria": "RCtrlB",
        "High-low-scoring_Bacteria": "test_manual",
        "Wet-test_Bacteria": "test_wet",
        "Pathogenic_Bacteria": "PGB",
    }
    # 数据切分
    # 指定参与切分的数据
    species_name = ["GPB", "RCtrlB", "PGB"]
    ratios = [0.8, 0.1, 0.1]

    # 需要转换到seq_task的数据集
    seq_list = ["train", "val", "test"]

    # 初始化
    set_random(42)
    sample_task_path = os.path.join(save_path, "sample_task")
    seq_task_path = os.path.join(save_path, "seq_task")
    os.makedirs(sample_task_path, exist_ok=True)
    os.makedirs(seq_task_path, exist_ok=True)

    # 构建数据集
    probiotics_data_process(None, sp1000_path, sample_task_path, species_name_dir)

    # 数据切分
    probiotics_data_split(sample_task_path, species_name, ratios)

    # sample_task转换到seq_task
    pool = Pool()
    for i in seq_list:
        pool.apply_async(sample_2_seq,
                         args=(os.path.join(sample_task_path, i), os.path.join(seq_task_path, f"{i}.txt"),))
    pool.close()
    pool.join()

    # 片段预测结果到神经网络输入（Integration_task0
    # ptd = "/home/share/huadjyin/home/wangchuyao1/data/predict_task/"
    # itd = "/home/share/huadjyin/home/wangchuyao1/data/NT_Integration_task/"
    # predict_2_integration(ptd, itd)

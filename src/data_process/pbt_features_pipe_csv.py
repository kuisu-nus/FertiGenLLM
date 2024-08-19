import argparse
import os
import pickle
from multiprocessing import Process

import numpy as np


def parse_args():
    parse = argparse.ArgumentParser(description='Build machine learning Probiotic data ')
    parse.add_argument("-dp", '--data_path', required=True, type=str, help='pickle data directory')
    parse.add_argument("-sp", '--save_path', required=True, type=str, help='save path')
    _args = parse.parse_args()
    return _args


def data_transform(data_directory: str, save_directory: str, name: str):
    data = []
    entries = os.listdir(os.path.join(data_directory, name, 'pickles'))
    for entry in entries:
        full_path = os.path.join(data_directory, name, 'pickles', entry)
        if os.path.isfile(full_path):

            if os.path.splitext(full_path)[-1] != 'pkl':
                with open(full_path, 'rb') as file:
                    pkl_data = pickle.load(file)
                local_data = {"sample_name": pkl_data["sample_name"],
                              "prob": np.sort(pkl_data["model_predict"]["prob"]),
                              "sample_label": pkl_data["seqs_labels"][0]}
                data.append(local_data)
            else:
                print(f'file {full_path} not a pkl file skip it')
    with open(os.path.join(save_directory, f'{name}.pkl'), "wb") as f:
        pickle.dump(data, f)
    print(f"save {name} to {os.path.join(save_directory, f'{name}.pkl')}")


def main(data_directory, save_directory):
    data_name = []
    entries = os.listdir(data_directory)

    # 获取所有目录
    for entry in entries:
        full_path = os.path.join(data_directory, entry)
        if os.path.isdir(full_path):
            data_name.append(entry)
    threads = []
    for name in data_name:
        thread = Process(target=data_transform, args=(data_directory, save_directory, name,))
        thread.start()
        threads.append(thread)
    for thread in threads:
        thread.join()


if __name__ == '__main__':
    args = parse_args()
    print(f"{args=}")
    os.makedirs(args.save_path, exist_ok=True)
    assert os.path.exists(args.data_path), f"{args.data_path=} but not exist"
    main(args.data_path, args.save_path)

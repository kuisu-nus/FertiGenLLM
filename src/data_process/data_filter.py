import argparse
import json
import os
import pickle

import numpy as np


class NpEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super(NpEncoder, self).default(obj)


def parse_args():
    parse = argparse.ArgumentParser(description='Build machine learning Probiotic data ')
    parse.add_argument("-dp", '--data_path', required=True, type=str, help='pickle data directory')
    parse.add_argument("-sp", '--save_path', required=True, type=str, help='save path')
    parse.add_argument("-tp", '--threshold_predict', required=False, default=0.5, type=float,
                       help='Prediction accuracy threshold')
    parse.add_argument("-tn", '--threshold_num', required=False, default=0.5, type=int,
                       help='Threshold for predicting the correct number')
    _args = parse.parse_args()
    return _args


def data_filter(data_directory, save_directory, threshold_predict, threshold_num):
    CtrlB_data = []
    count = 0

    entries = os.listdir(data_directory)
    for entry in entries:
        full_path = os.path.join(data_directory, entry)
        if os.path.isfile(full_path):

            if os.path.splitext(full_path)[-1] != 'pkl':
                with open(full_path, 'rb') as file:
                    pkl_data = pickle.load(file)
                local_data = {"sample_name": pkl_data["sample_name"],
                              "prob": pkl_data["model_predict"]["prob"],
                              "sample_label": pkl_data["seqs_labels"][0]}
                # if local_data["sample_label"] == 0:
                #     continue
                c = np.sum(local_data["prob"] >= threshold_predict) / len(local_data["prob"])
                if c >= threshold_num:
                    CtrlB_data.append({
                        'data_name': local_data["sample_name"],
                        "positive_num": c
                    })
                count += 1
            else:
                print(f'file {full_path} not a pkl file skip it')

    with open(os.path.join(save_directory, "CtrlB_data.json"), "w") as f:
        json.dump({
            "CtrlB_data": CtrlB_data,
            "sample_num": count,
            "CtrlB_data_num": len(CtrlB_data),
            "CtrlB_data_proportion": len(CtrlB_data) / count
        }, f, cls=NpEncoder)
    os.makedirs(save_directory, exist_ok=True)
    print(f"save CtrlB_data.json to {os.path.join(save_directory, 'CtrlB_data.json')}")


if __name__ == '__main__':
    args = parse_args()
    print(f"{args=}")
    os.makedirs(args.save_path, exist_ok=True)
    assert os.path.exists(args.data_path), f"{args.data_path=}  not exist"
    data_filter(args.data_path, args.save_path, args.threshold_predict, args.threshold_num)

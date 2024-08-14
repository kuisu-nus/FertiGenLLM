import itertools
import json
import os
import statistics
from multiprocessing import Queue, Manager, Process

from tqdm import tqdm

num_process = os.cpu_count() - 10
print(f'using {num_process} cores')


def all_possible_seq(k):
    return list(map(lambda x: ''.join(x), itertools.product("AGCT", repeat=k)))


def get_dict(seq, fine_feature_list, start, end):
    init_dict = {seg: 0 for seg in fine_feature_list}
    for k in range(start, end):
        for x in range(len(seq) - k + 1):
            key = seq[x: x + k]
            if key not in init_dict.keys():
                continue
            else:
                init_dict[key] += 1
    l = sum(init_dict.values())
    for k in init_dict.keys():
        init_dict[k] /= l

    values = list(init_dict.values())
    mean = statistics.mean(values)
    std = statistics.stdev(values)
    for key in init_dict:
        value = init_dict[key]
        normalized_value = (value - mean) / std
        init_dict[key] = normalized_value

    return init_dict


def feat2str(int_float_dict):
    feat_str = ''
    for index, value in int_float_dict.items():
        feat_str += str(index) + ':' + str(value) + ' '
    return feat_str


# 以下所有函数均为运行用辅助函数
def get_feat_str_list(seq_list, feat_str_list, queue, filename_list, fine_feature_list, start, end):
    for seq, filename in zip(seq_list, filename_list):
        feat_dict = get_dict(seq, fine_feature_list, start, end)
        # #给kmer序列标号并创建字典
        # #创建index和tf的字典
        feat_dict = {i: value for i, (ATCG, value) in enumerate(feat_dict.items())}
        feat_str = feat2str(feat_dict)
        feat_str_list.append(feat_str)
        # print(filename)
        queue.put(1)


def tqdm_listener(total: int, queue: Queue):
    pbar = tqdm(total=total)
    while True:
        if not queue.empty():
            k = queue.get()
            if k == 1:
                pbar.update(1)
            else:
                break
    pbar.close()


def process_feat(seq_list, filename_list, fine_feature_list, start, end):
    manager = Manager()
    # all_feat_str_list = manager.list()
    feat_str_list = manager.list()
    tqdm_queue = manager.Queue()
    # iter_count = manager.Value('i', 0)
    len(seq_list)

    batch_size = len(seq_list) // num_process
    batches = [seq_list[i:i + batch_size] for i in range(0, len(seq_list), batch_size)]
    filename_batches = [filename_list[i:i + batch_size] for i in range(0, len(seq_list), batch_size)]

    tqdm_process = Process(target=tqdm_listener, args=(len(seq_list), tqdm_queue))
    tqdm_process.start()

    # start all process
    processes = []

    for batch, fb in zip(batches, filename_batches):
        p = Process(target=get_feat_str_list,
                    args=(batch, feat_str_list, tqdm_queue, fb, fine_feature_list, start, end))
        processes.append(p)
        p.start()

    # wait all finish
    for p in processes:
        p.join()

    tqdm_queue.put(-1)
    tqdm_process.join()
    return list(feat_str_list)


def data_pipeline(folder_path, fine_feature_list, start, end):
    dirs = [path for path in sorted(os.listdir(folder_path))]
    seq_list = []
    filename_list = []
    for input_file in dirs:
        # for input_file in dirs:
        with open(os.path.join(folder_path, input_file)) as seqs:
            dna_seq = seqs.read()
            seq_list.append(dna_seq)
            filename_list.append(input_file)
    return process_feat(seq_list, filename_list, fine_feature_list, start, end)


def gen_data(folder_path_0, folder_path_1, save_path, fine_feature_list, start, end):
    # 从数据集生成数据
    probio_feat_list = data_pipeline(folder_path_0, fine_feature_list, start, end)
    nonprobio_feat_list = data_pipeline(folder_path_1, fine_feature_list, start, end)

    with open(save_path, 'w') as f:
        for feat_str in probio_feat_list:
            f.write(str(0) + '\t' + feat_str + '\n')
        for feat_str in nonprobio_feat_list:
            f.write(str(1) + '\t' + feat_str + '\n')


def split_data(data_path):
    # train、test切分
    import random
    random.seed(42)
    with open(os.path.join(data_save_path, "data.tsv"), 'r') as f:
        lines = f.readlines()
        random.shuffle(lines)
        split_point = int(0.9 * len(lines))
        train_data = lines[:split_point]
        test_data = lines[split_point:]

    with open(os.path.join(data_save_path, "train_data.tsv"), 'w') as f1:
        f1.writelines(train_data)
    with open(os.path.join(data_save_path, "test_data.tsv"), 'w') as f2:
        f2.writelines(test_data)


def feature_pipline(score_path, nums, save_path):
    # 挑选评分前nums的keys保存
    feature_dict = {}
    with open(score_path, 'r') as f:
        lines = f.readlines()
        for line in lines:
            split_data = line.split(':')
            key = int(split_data[0])
            value = float(split_data[1].strip())
            feature_dict[key] = value
    feature_dict = dict(sorted(feature_dict.items(), key=lambda item: item[1], reverse=True))
    keys = [fine_feature_list[k] for k in list(feature_dict.keys())[:nums]]
    with open(save_path, 'w') as f:
        json.dump(keys, f)


if __name__ == '__main__':

    folder_path_0 = '/home/share/huadjyin/home/s_sukui/02_data/07_genomics_data/iProbiotic/test0/'
    folder_path_1 = '/home/share/huadjyin/home/s_sukui/02_data/07_genomics_data/iProbiotic/test1/'
    data_save_path = "/home/share/huadjyin/home/wangchuyao1/gllm/code/iprobiotics/model1"

    fnums = 2048
    start, end = 5, 9
    end = end + 1

    # 第一种方法，生成所有的fine_feature_list组合,用svm训练
    fine_feature_list = []
    for k in range(start, end):
        fine_feature_list = fine_feature_list + all_possible_seq(k)

    # 第二种方法，加载前 fnums 个fine_feature_list组合
    # fsocre_path_sorted="/home/share/huadjyin/home/wangchuyao1/gllm/code/iprobiotics/data_select/sorted_fine_feature.json"
    # with open(fsocre_path_sorted, 'r') as f:
    #     fine_feature_list = json.load(f)

    print("generate data")
    gen_data(folder_path_0, folder_path_1, os.path.join(data_save_path, "data.tsv"), fine_feature_list, start, end)
    print("split data")
    split_data({data_save_path})

    # 运行fselect.py进行训练获得fscore
    # python fselect.py {data_save_path}/train_data.tsv {data_save_path}/test_data.tsv

    # 保存score前nums的特征
    # fsocre_path = './model3/train_data.tsv.fscore'
    # fsocre_path_sorted = "data_select/sorted_fine_feature.json"
    # feature_pipline(fsocre_path, fnums, fsocre_path_sorted)

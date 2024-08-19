import itertools
import json
import os
import pickle
import statistics
from multiprocessing import Queue, Manager, Process, Pool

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
def get_feat_str_list(seq_list, feat_str_list, queue, filename_list, fine_feature_list, start, end, label):
    """
    创建特征
    """
    for seq, filename in zip(seq_list, filename_list):
        feat_dict = get_dict(seq.replace("\n", ""), fine_feature_list, start, end)
        # #给kmer序列标号并创建字典
        # #创建index和tf的字典
        feat_dict = {i: value for i, (ATCG, value) in enumerate(feat_dict.items())}
        feat_str = feat2str(feat_dict)
        feat_str_list.append({
            "file_name": filename,
            "feat_str": str(label) + '\t' + feat_str
        })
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


def process_feat(seq_list, filename_list, fine_feature_list, start, end, label):
    manager = Manager()
    # all_feat_str_list = manager.list()
    feat_str_list = manager.list()
    tqdm_queue = manager.Queue()
    # iter_count = manager.Value('i', 0)

    batch_size = len(seq_list) // num_process
    batches = [seq_list[i:i + batch_size] for i in range(0, len(seq_list), batch_size)]
    filename_batches = [filename_list[i:i + batch_size] for i in range(0, len(seq_list), batch_size)]

    tqdm_process = Process(target=tqdm_listener, args=(len(seq_list), tqdm_queue))
    tqdm_process.start()

    # start all process
    processes = []

    for batch, fb in zip(batches, filename_batches):
        p = Process(target=get_feat_str_list,
                    args=(batch, feat_str_list, tqdm_queue, fb, fine_feature_list, start, end, label))
        processes.append(p)
        p.start()

    # wait all finish
    for p in processes:
        p.join()

    tqdm_queue.put(-1)
    tqdm_process.join()
    return list(feat_str_list)


def data_pipeline(folder_path, fine_feature_list, start, end, label):
    """

    Returns: list :[{"file_name":****, "feat_str": label + '\t' + feat_str}]

    """
    dirs = [path for path in sorted(os.listdir(folder_path))]
    seq_list = []
    filename_list = []
    for input_file in dirs:
        # for input_file in dirs:
        with open(os.path.join(folder_path, input_file)) as seqs:
            dna_seq = seqs.read()
            seq_list.append(dna_seq)
            filename_list.append(input_file)
    return process_feat(seq_list, filename_list, fine_feature_list, start, end, label)


def load_fna_data(folder_path_0, folder_path_1, save_path, fine_feature_list, start, end, split=True):
    # 从数据集生成数据
    all_list = []
    all_list = all_list + data_pipeline(folder_path_0, fine_feature_list, start, end, label=0)
    all_list = all_list + data_pipeline(folder_path_1, fine_feature_list, start, end, label=1)

    if split:
        import random
        random.seed(42)
        random.shuffle(all_list)
        split_point = int(0.9 * len(all_list))
        train_data = all_list[:split_point]
        test_data = all_list[split_point:]
        write_data(save_path, "train", train_data)
        write_data(save_path, "test", test_data)
    else:
        write_data(save_path, "data", all_list)


def write_data(save_path, data_name, list):
    name_list = []
    with open(os.path.join(save_path, f"{data_name}.tsv"), 'w') as f:
        for feat_str in list:
            f.write(feat_str["feat_str"] + "\n")
            name_list.append(feat_str["file_name"])

    with open(os.path.join(save_path, f"{data_name}_name.json"), 'w') as f:
        json.dump(name_list, f)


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


def _load_one_pkl_data(folder_path, file_name, feat_str_list, tqdm_queue, fine_feature_list, start, end):
    with open(os.path.join(folder_path, file_name), "r") as f:
        lines = f.readlines()

    # 读取一个菌所有pkl的Seq拼接
    seq = []
    for pkl_name in lines:
        with open(pkl_name.strip(), "rb") as f:
            pkl = pickle.load(f)
            try:
                seq.append(pkl["Seq"])
            except KeyError:
                seq.append(pkl["seq"])
    try:
        label = pkl["Label"]
    except KeyError:
        label = pkl["label"]
    seq = "".join(seq)
    get_feat_str_list([seq], feat_str_list, tqdm_queue, [file_name], fine_feature_list, start, end,label)


def _load_pkl_data_dir(folder_path, fine_feature_list, start, end):
    file_list = os.listdir(folder_path)
    # 初始化
    manager = Manager()
    feat_str_list = manager.list()
    tqdm_queue = manager.Queue()
    tqdm_process = Process(target=tqdm_listener, args=(len(file_list), tqdm_queue))
    tqdm_process.start()

    pool = Pool(num_process)
    for file_name in file_list:
        pool.apply_async(_load_one_pkl_data,
                         args=(folder_path, file_name, feat_str_list, tqdm_queue, fine_feature_list, start, end,))
    pool.close()
    pool.join()
    tqdm_queue.put(-1)
    tqdm_process.join()
    return list(feat_str_list)


def load_pkl_data(folder_path_train, folder_path_test, save_path, fine_feature_list, start, end):
    if folder_path_train:
        data_list = _load_pkl_data_dir(folder_path_train, fine_feature_list, start, end)
        write_data(save_path, "train", data_list)
    if folder_path_test:
        data_list = _load_pkl_data_dir(folder_path_test, fine_feature_list, start, end)
        write_data(save_path, "test", data_list)


if __name__ == '__main__':

    fnums = 2048
    start, end = 8, 8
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
    # 数据处理方法第一种，按示例数据，每个文件中只包含序列，文件夹分位0，1
    # folder_path_0 = '/home/share/huadjyin/home/s_sukui/02_data/07_genomics_data/iProbiotic/test0/'
    # folder_path_1 = '/home/share/huadjyin/home/s_sukui/02_data/07_genomics_data/iProbiotic/test1/'
    # data_save_path = "/home/share/huadjyin/home/wangchuyao1/gllm/code/genomicsLLM/iProbiotics/iProbioticsData"
    # load_fna_data(folder_path_0, folder_path_1, data_save_path, fine_feature_list, start, end, True)

    # 数据处理方法第二种，按自己的sample_task的pkl数据，每个文件中只包含pkl路径
    folder_path_train = "/home/share/huadjyin/home/s_sukui/02_data/07_genomics_data/Probiotics/split_1000/sample_task/train/"
    folder_path_test = "/home/share/huadjyin/home/s_sukui/02_data/07_genomics_data/Probiotics/split_1000/sample_task/test/"
    data_save_path = "/home/share/huadjyin/home/wangchuyao1/gllm/code/genomicsLLM/iProbiotics/iProbioticsData/sp1k"
    load_pkl_data(folder_path_train, folder_path_test, data_save_path, fine_feature_list, start, end)

    # 运行fselect.py进行训练获得fscore
    # python fselect.py {data_save_path}/train_data.tsv {data_save_path}/test_data.tsv

    # 保存score前nums的特征
    # fsocre_path = './model3/train_data.tsv.fscore'
    # fsocre_path_sorted = "data_select/sorted_fine_feature.json"
    # feature_pipline(fsocre_path, fnums, fsocre_path_sorted)

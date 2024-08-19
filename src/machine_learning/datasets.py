import math
import pickle

import numpy as np
from torch.utils.data import Dataset

from src.self_logger import logger


class BaseDataset(Dataset):
    """
    机器学习数据集基类，继承该类并实现特征提取和数据读取方法
    """

    def __init__(self, data_path):
        logger.info(f"loading data from {data_path}")
        self.data_path = data_path
        self.datas, self.labels ,self.names= [], [],[]
        self._read_data()
        self.len = len(self.datas)

    def __len__(self):
        return self.len

    def __getitem__(self, idx):
        return_list=[self.datas[idx]]
        label=self.labels[idx] if self.labels else None
        return_list.append(label)
        if self.names:
            return_list.append(self.names[idx])
        return return_list

    def _read_data(self):
        raise NotImplementedError

    def _select_features(self, features):
        raise NotImplementedError


class ProbioticDataset(BaseDataset):
    def __init__(self, data_path,return_name=False, feature_function=None, **kwargs):
        super().__init__(data_path)
        self.feature_function = feature_function
        self._select_features(feature_function, **kwargs)
        self.return_name=return_name

    def _read_data(self):
        datas, labels,names = [], [],[]
        with open(self.data_path, 'rb') as file:
            pkl_data = pickle.load(file)
        for item in pkl_data:
            names.append(item['sample_name'])
            datas.append(item['prob'])
            labels.append(item['sample_label'])
        if self.return_name:
            self.datas, self.labels,self.names= datas, labels,names
        else:
            self.datas, self.labels = datas, labels

    def _select_features(self, feature_function=None, **kwargs):
        if feature_function == 'minmax':
            self.datas = self.minmax_feature(self.datas, kwargs['MIN'], kwargs['MAX'])

        elif feature_function == 'bin':
            from sklearn.preprocessing import KBinsDiscretizer

            # strategy can use 'quantile'  'uniform' 'kmeans'
            est = KBinsDiscretizer(n_bins = kwargs['n_bins'], encode = 'ordinal', strategy = kwargs['strategy'],
                                   subsample = None)
            self.datas = self.bin_feature(self.datas, est, **kwargs)

        elif callable(feature_function):
            self.datas = feature_function(self.datas, **kwargs)
        else:
            raise TypeError(f"{feature_function} not support! \n use minmax with kwargs['MIN'], kwargs['MAX'].\n "
                            f"bin with kwargs['n_bins'] kwargs['strategy'] kwargs['select_function'] and other \n"
                            f" or use callable feature_function ")

    @staticmethod
    def minmax_feature(datas, _min, _max):
        result_datas = []
        for _data in datas:
            feature_top, feature_tail = _max, _min
            if len(_data) < _max + _min:
                feature_top = math.floor(len(_data) / 2)
                feature_tail = len(_data) - feature_top
            result = np.full(_max + _min, -1.0)
            result[:feature_top] = _data[:feature_top]
            result[-feature_tail:] = _data[-feature_tail:]
            result_datas.append(result)
        return result_datas

    @staticmethod
    def bin_feature(datas, est, n_bins, **kwargs):
        result_datas = []
        for _data in datas:
            # get bin index
            if len(_data) == 1:
                _data = _data.reshape(1, -1)
            else:
                _data = _data.reshape(-1, 1)
            data_bin_index = est.fit_transform(_data).T[0]

            data_bin_list = []
            for bin_index in range(n_bins):
                # select features
                each_bin_data = _data.reshape(-1)[data_bin_index == bin_index]
                select_function = kwargs['select_function']

                if select_function == 'min':
                    select_num = kwargs['select_num']
                    if len(each_bin_data) >= select_num:
                        feature = np.partition(each_bin_data, select_num)[0:select_num]
                    else:
                        result = np.full(select_num, -1.0)
                        result[:len(each_bin_data)] = each_bin_data
                        feature = result

                elif select_function == 'max':
                    select_num = kwargs['select_num']
                    if len(each_bin_data) >= select_num:
                        feature = np.partition(each_bin_data, select_num)[-select_num:]
                    else:
                        result = np.full(select_num, -1.0)
                        result[:len(each_bin_data)] = each_bin_data
                        feature = result
                
                elif select_function == 'random':
                    import random
                    select_num = kwargs['select_num']
                    if len(each_bin_data) >= select_num:
                        feature = np.random.choice(each_bin_data, size=select_num, replace=False)
                    else:
                        result = np.full(select_num, -1.0)
                        result[:len(each_bin_data)] = each_bin_data
                        feature = result

                elif select_function == 'mean':
                    if len(each_bin_data) > 0:
                        feature = [np.mean(each_bin_data)]
                    else:
                        feature = [-1]

                elif select_function == 'median':
                    if len(each_bin_data) > 0:
                        feature = [np.median(each_bin_data)]
                    else:
                        feature = [-1]
                else:
                    raise TypeError(f"{select_function} not support! \n use min,max,mean,median")
                data_bin_list.append(feature)

            result_datas.append(np.concatenate(data_bin_list))
        return result_datas


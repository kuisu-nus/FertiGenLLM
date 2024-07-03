import os
import math

import numpy as np
import pandas as pd


from utils import read_data

MAX, MIN = 50, 50

quantile_flag=True
QUANTILE= [0.75, 0.25]


# TODO 这个数据前处理的方法，放到data_process里面，注意不要包含特征选择等相关操作，只是将数据准备供Dataset直接使用
data_directory = '/home/share/huadjyin/home/s_sukui/liner/data/test/ST'
save_directory = '/home/share/huadjyin/home/s_sukui/liner/liner/202407021359/ST'

data_name = []
entries = os.listdir(data_directory)

for entry in entries:
    full_path = os.path.join(data_directory, entry)
    if os.path.isdir(full_path):
        data_name.append(entry)

for name in data_name:
    entries = os.listdir(os.path.join(data_directory, name))
    df_result = pd.DataFrame()
    for entry in entries:
        full_path = os.path.join(data_directory, name, entry)
        if os.path.isfile(full_path):

            data, label = read_data(full_path, sep = ',', header = 0, label = 'labels')
            data = data['prob_1']
            data = data.sort_values(ascending = False)

            if quantile_flag:
                quantiles = np.quantile(data, QUANTILE,axis=0)
                data = data[(data <= quantiles[0]) & (data >= quantiles[1])]

            data_len=len(data)
            if data_len<MAX+MIN:
                feature_top = data.head(math.ceil(data_len/2))
                feature_tail = data.tail(math.floor(data_len/2))         
            else:
                feature_top = data.head(MAX)
                feature_tail = data.tail(MIN) 
                                
            result = np.full(MAX+MIN, -1.0)
            result[:len(feature_top)] = feature_top.to_numpy()
            try:
                result[-len(feature_tail):] = feature_tail.to_numpy()
            except ValueError:
                pass
            result = pd.DataFrame(result.reshape(1, -1))
            result['label'] = label[0]
            result['index'] = f'{name}/{entry}'
            df_result = pd.concat([df_result, result], axis = 0)
    df_result = df_result.set_index('index')
    df_result.to_csv(os.path.join(save_directory, f'{name}.csv'))

  

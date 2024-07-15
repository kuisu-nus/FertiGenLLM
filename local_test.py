# import numpy as np
#
# import numpy as np
# from sklearn.preprocessing import KBinsDiscretizer
#
# # 定义一个列表，其中包含不同长度的数组
# array_list = []
#
# # 定义数组长度的范围
# lengths = [1, 5, 10, 20, 50]  # 你可以根据需要修改这个列表
#
# # 循环创建不同长度的数组并添加到列表中
# for length in lengths:
#     # 创建一个长度为length的随机整数数组，这里使用0到100作为随机数的范围
#     array = np.random.randint(0, 100, size = length)
#     array_list.append(array)
#
# # 打印结果
# # est = KBinsDiscretizer(n_bins = 5, encode = 'ordinal', strategy = 'quantile')
# est = KBinsDiscretizer(n_bins = 5, encode = 'ordinal', strategy = 'uniform',subsample=None)
# lists=[]
# for i, array in enumerate(array_list):
#
#     print(f"Array {i + 1}: {array}")
#
# for i, array in enumerate(array_list):
#     if len(array)==1:
#         array=array.reshape(1, -1)
#     else:
#         array=array.reshape(-1, 1)
#     x=est.fit_transform(array).T[0]
#     lists.append(x)
#
# print(lists[4])
# print(lists[4]==7)
# print(array_list[4][lists[4]==7])
# import numpy as np

# array1 = np.array([1, 2, 3])
# array2 = np.array([4, 5, 6])
# array3 = np.array([7, 8, 9])

# # 使用concatenate函数合并数组
# combined_array = np.concatenate((array1, array2, array3))
# print(combined_array)
# 3
import pickle
import pandas as pd

with open('/home/share/huadjyin/home/s_sukui/liner/data/dbug/ST/test_predict_SampleTransForClassifier/pickles/GCA_001747445.1.pkl', "rb") as f:
    a=pickle.load(f)
print(a["model_predict"]["prob"])
# import pandas as pd
# from src.utils.util import compute_metrics
# class A:
#     def __init__(self) -> None:
#         s=pd.read_csv('/home/share/huadjyin/home/s_sukui/liner/data/model_results/seq_task_ST_Probiotic_Classifier_SampleTransForClassifier/test_result_test.csv')
#         self.predictions=s['predicts']
#         self.label_ids=s['labels']
# a=A()
# print(a.predictions)
# confus_matrix = compute_metrics(a)
# print("test confusion matrix: \n" + str(confus_matrix))
import os

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_regression
from matplotlib import pyplot
from sklearn.metrics import r2_score, mean_absolute_error
from skimage.metrics import mean_squared_error
from sklearn.metrics import matthews_corrcoef, f1_score, accuracy_score, recall_score, precision_score

def one_hot(data: pd.DataFrame, tokenizer: dict, nan_token="d"):
    for key, value in tokenizer:
        data = data.replace(key, value)
    data = data.fillna(nan_token)
    data = pd.get_dummies(data)
    return data


def normalization(data: pd.DataFrame):
    return (data - data.min()) / (data.max() - data.min())


def vt_feature_selection(data: pd.DataFrame, threshold=0.5):
    """删除方差阈值 < 0.5"""

    sel = VarianceThreshold(threshold = threshold)
    sel.fit(data)
    select_idx = sel.get_support(True)

    return select_idx


def custom_f_regression(data: pd.DataFrame, label):
    data_fill = data.fillna(-1)
    sel = SelectKBest(score_func = f_regression, k = min(10, data.shape[-1]))
    sel.fit(data_fill, label)
    pvalues = list(sel.pvalues_)
    return pvalues


def linear_regression(data: pd.DataFrame, label):
    data_fill = data.fillna(-1)
    data_fill = sm.add_constant(data_fill)
    lr_model = sm.OLS(label, data_fill).fit()
    return list(lr_model.pvalues.iloc[1:])


def read_data(path: str, start_colum: int = None, label=None, sep=None, **kwargs):
    assert os.path.exists(path), f"{path} is not exits"

    if os.path.basename(path).endswith("xlsx"):
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path, sep = sep, **kwargs)
    if start_colum:
        df = df.iloc[:, start_colum:]

    if label:
        return df.drop(label, axis = 1), df[label]
    return df


def select_features(df_feature_train, label_train, select_feature=None, max_features_num=512):
    if select_feature == "p-value":
        X_snp_names = [name for name in df_feature_train.columns.values if "snp" in name]
        X_otu_names = [name for name in df_feature_train.columns.values if "OTU" in name]
        X_snp_pvalue = custom_f_regression(data = df_feature_train[X_snp_names], label = label_train)
        X_otu_pvalue1 = linear_regression(data = df_feature_train[X_otu_names[:500]], label = label_train)
        X_otu_pvalue2 = linear_regression(data = df_feature_train[X_otu_names[500:]], label = label_train)
        pvalue_dict = {"name": X_snp_names + X_otu_names, "pvalue": X_snp_pvalue + X_otu_pvalue1 + X_otu_pvalue2}
        pvalue_df = pd.DataFrame(pvalue_dict)
        r_pvalue = pvalue_df.sort_values(by = ["pvalue"])
        r_pvalue = r_pvalue[r_pvalue["pvalue"] < 0.05]
        pvalue_df.sort_values(by = ["pvalue"], inplace = True)
        select_feature_names = r_pvalue["name"].to_list()[:max_features_num]
    else:
        sel = SelectKBest(score_func = f_regression, k = min(max_features_num, df_feature_train.shape[-1]))
        sel = sel.fit(df_feature_train.fillna(-1), label_train)
        select_feature_names = df_feature_train.columns[sel.get_support(True)]
    return select_feature_names


def show_fig(y_dict: dict, y_label: str = None, title: str = None):
    fig, ax = pyplot.subplots()
    for label, y in y_dict.items():
        epochs = len(y)
        x_axis = range(0, epochs)
        ax.plot(x_axis, y, label = label)
        ax.legend()
    pyplot.ylabel(y_label)
    pyplot.title(title)
    pyplot.show()
    pass


def eval(predict, label):
    assert len(predict) == len(label), f"predict nums: {len(predict)} != label nums: {len(label)}"

    r2 = r2_score(label, predict)
    mse = mean_squared_error(label, predict)
    rmse = np.sqrt(mean_squared_error(label, predict))
    mae = mean_absolute_error(label, predict)
    return {"r2": r2, "mse": mse, "rmse": rmse, "mae": mae}


def compute_metrics(label,predict):
    """Computes Matthews correlation coefficient (MCC score) for binary classification"""


    r = {'mcc_score': matthews_corrcoef(label,predict),
         'f1_score': f1_score(label,predict),
         'accuracy_score': accuracy_score(label,predict),
         'recall_score': recall_score(label,predict),
         'precision_score': precision_score(label,predict), }
    return r

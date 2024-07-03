import os.path
import random
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.machine_learning.model import MLTrainer, MLClassModel
from src.machine_learning.utils import read_data, compute_metrics
from src.self_logger.base import logger, init_logger

import xgboost
from sklearn import linear_model
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import ExtraTreeClassifier


def param_grid_to_list(param_grid):
    if param_grid is not None:
        for k, v in param_grid.items():
            param_grid[k] = v if isinstance(v, list) else [v, ]

    return param_grid


if __name__ == '__main__':
    # TODO run.py拉到外面去，这个是与具体的任务相关的，不应该放在machine_learning里面

    data_path = '/home/share/huadjyin/home/s_sukui/liner/liner/202407021359/EVO'

    # 模型指定
    # model_list = [
    #     # {'model' : xgboost.XGBClassifier(), 'param_grid' : {'colsample_bytree': 0.7, 'gamma': 0.4, 'learning_rate': 0.1, 'max_depth': 5, 'min_child_weight': 2,
    #     #           'n_estimators': 150, 'objective': 'binary:logistic', 'reg_alpha': 0, 'reg_lambda': 1,
    #     #           'subsample': 0.7, }},
    #     {'model': linear_model.LogisticRegression()},
    #     {'model': RandomForestClassifier()},
    #     # {'model' : KNeighborsClassifier() },
    #     # {'model' : GaussianNB() },
    #     # {'model' : ExtraTreeClassifier() },
    # ]

    model_list = [
        # {'model' : xgboost.XGBClassifier(), 'param_grid' : {'colsample_bytree': 0.7, 'gamma': 0.4, 'learning_rate': 0.1, 'max_depth': 5, 'min_child_weight': 2,
        #           'n_estimators': 150, 'objective': 'binary:logistic', 'reg_alpha': 0, 'reg_lambda': 1,
        #           'subsample': 0.7, }},
        {'model': "linear"},
        {'model': "random_forest"},
        # {'model' : KNeighborsClassifier() },
        # {'model' : GaussianNB() },
        # {'model' : ExtraTreeClassifier() },
    ]

    analyze_path = os.path.join(data_path, 'analyze')
    try:
        os.makedirs(analyze_path)
    except FileExistsError:
        import warnings

        warnings.warn(f'{analyze_path} exist may be overwritten', category=UserWarning)

    init_logger(
        svr_name="ml_log",
        log_path=os.path.join(analyze_path, 'ml_log.log'),
    )
    logger.info(f'data at {data_path} , save result {analyze_path}')

    """
    数据构建
    data={
        'train':[{'data':[],'label':[],name:'file_name'}],
        'val':[{'data':[],'label':[],name:'file_name'}],
        'test':[{'data':[],'label':[],name:'file_name'},{'data':[],'label':[],name:'file_name'}],        
        }
    """
    data = {}
    files = os.listdir(data_path)
    for file in files:
        full_path = os.path.join(data_path, file)
        if os.path.isfile(full_path):
            try:
                local_data, local_label = read_data(full_path, label='label', sep=',', header=0, index_col='index')
            except KeyError as e:
                print(f'{full_path} not a valid file skip it ,error message {e}')
            name = file.split('_')[0].lower()
            dit = {}
            dit['data'] = local_data
            dit['label'] = local_label
            dit['name'] = file
            data[name] = data.get(name, []) + [dit]
    logger.debug(f'{data=}')

    for model_class in model_list:
        model = MLClassModel(
            model_name=model_class['model'],
            param_grid=param_grid_to_list(model_class.get('param_grid', None)))
        # TODO 这里的Dataset需要完善
        trainer = MLTrainer(
            model=model
        )
        logger.info('-' * 70)
        logger.info(f'{trainer.model_name=}')
        train_result = trainer.train(x_train=data['train'][0]['data'], y_train=data['train'][0]['label'])
        logger.info(f'{train_result=}')
        for data_test in data['test']:
            predict_result = trainer.predict(x_test=data_test['data'])
            predict_proba_result = trainer.predict_proba(x_test=data_test['data'])[:, 1]

            logger.info(f"{data_test['name']} \n {predict_result=} \n  {predict_proba_result=}")
            logger.info(
                f"{data_test['name']} classification report \n {classification_report(data_test['label'], predict_result)}")
            logger.info(f"{data_test['name']} compute metrics {compute_metrics(data_test['label'], predict_result)}")
            logger.info(f"{data_test['name']} confusion matrix {confusion_matrix(data_test['label'], predict_result)}")

            result = pd.concat([data_test['label'].reset_index(), pd.DataFrame({'predict_result': predict_result}),
                                pd.DataFrame({'predict_proba_result': predict_proba_result})], axis=1)
            save_path = os.path.join(analyze_path, f"{trainer.model_name}_{data_test['name']}")
            result.to_csv(save_path)
            logger.info(f"{data_test['name']} predict result save to {save_path} ")

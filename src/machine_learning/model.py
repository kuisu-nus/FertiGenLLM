from typing import Optional

import numpy as np
import torch
from sklearn import linear_model
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import r2_score, mean_absolute_error, matthews_corrcoef, f1_score, accuracy_score, precision_score, \
    recall_score
from sklearn.model_selection import GridSearchCV
from torch.utils.data import DataLoader, Dataset
from transformers import DataCollator
from xgboost import XGBClassifier

from ..self_logger.base import logger


class MLClassModel(object):
    def __init__(self, model_name, param_grid: dict = None, cv: int = 5):
        self.param_grid = param_grid if param_grid is not None else {}
        self.model_name = model_name
        self.cv = cv

        if self.model_name == "xgboost_classifier":
            self.model = XGBClassifier()
        elif self.model_name == "random_forest_classifier":
            self.model = RandomForestClassifier()
        elif self.model_name == "elasticnet":
            self.model = linear_model.ElasticNet()
        elif self.model_name == "logistic_regression":
            self.model = linear_model.LogisticRegression()
        else:
            TypeError(f"{self.model_name} not support!")

        # check param grid
        GridSearchCV(self.model, self.param_grid, cv=self.cv)

    def fit(self, x_train, y_train, **kwargs):
        self.model, result = self._gridsearch_cv(x_train, y_train, **kwargs)
        return result

    def eval(self, x_val, y_val) -> dict:
        y_pred = self.predict(x_val)
        y_pred = np.asarray(y_pred)

        return self.compute_metrics(y_pred, y_val)

    def predict(self, x_test):
        return self.model.predict(x_test)

    def predict_proba(self, x_test):
        return self.model.predict_proba(x_test)

    def _gridsearch_cv(self, input_features, labels, **kwargs):
        logger.info(f"model: {self.model}; param_grid: \n{self.param_grid}")
        grid_search = GridSearchCV(self.model, self.param_grid, cv=self.cv)
        grid_search.fit(input_features, labels)
        # logger.info("Best Parameters: ", str(grid_search.best_params_))
        # logger.info("Best Score: ", str(grid_search.best_score_))
        best_model = grid_search.best_estimator_
        best_model.fit(input_features, labels)
        return best_model, {"best_params": str(grid_search.best_params_), "best score": grid_search.best_score_}

    @staticmethod
    def compute_metrics(predictions, labels) -> dict:
        """Computes Matthews correlation coefficient (MCC score) for binary classification"""
        # preds = np.argmax(predictions, axis=-1)
        r = {
            'mcc_score': matthews_corrcoef(labels, predictions),
            'f1_score': f1_score(labels, predictions),
            'accuracy_score': accuracy_score(labels, predictions),
            'recall_score': recall_score(labels, predictions),
            'precision_score': precision_score(labels, predictions),
        }
        return r


class MLTrainer:
    def __init__(
            self,
            model: MLClassModel,
            train_dataset=None,
            eval_dataset=None,
            data_collator: Optional[DataCollator] = None,
            cv=5,
    ):
        self.model: MLClassModel = model
        self.cv = cv
        self.train_dataset: Dataset = train_dataset
        self.eval_dataset: Dataset = eval_dataset
        self.model_name = self.model.model_name
        self.data_collator = data_collator if data_collator is not None else self._data_collator

    def train(self, **kwargs):
        input_features, labels = self.data_collator(self.train_dataset)
        result = self.model.fit(input_features, labels, **kwargs)
        return result

    def eval(self, **kwargs):
        input_features, labels = self.data_collator(self.eval_dataset)
        _pred = self.predict(input_features)
        result = self.model.compute_metrics(_pred, labels)
        return result

    def predict(self, x_test: Dataset):
        return self.model.predict(x_test)

    def predict_proba(self, x_test):
        return self.model.predict_proba(x_test)

    @staticmethod
    def _data_collator(dataset: Dataset):
        loader = DataLoader(dataset, batch_size=len(dataset))
        input_features, labels = next(iter(loader))
        input_features, labels = input_features.numpy(), labels.numpy()
        return input_features, labels

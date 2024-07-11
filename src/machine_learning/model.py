import json
import os
from typing import Optional

import joblib
import numpy as np
from sklearn import linear_model
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import matthews_corrcoef, f1_score, accuracy_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV
from torch.utils.data import DataLoader, Dataset
from transformers import DataCollator, set_seed
from xgboost import XGBClassifier

from ..self_logger.base import logger


class MLClassModel(object):
    def __init__(self, model_name, param_grid: dict = None, cv: int = 5):
        self.param_grid = param_grid if param_grid is not None else {}
        self.model_name = model_name
        self.cv = cv

        if self.model_name == "XGBClassifier":
            self.model = XGBClassifier()
        elif self.model_name == "RandomForestClassifier":
            self.model = RandomForestClassifier()
        elif self.model_name == "ElasticNet":
            self.model = linear_model.ElasticNet()
        elif self.model_name == "LogisticRegression":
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
        grid_search = GridSearchCV(self.model, self.param_grid, cv=self.cv, **kwargs)
        grid_search.fit(input_features, labels)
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
            train_dataset: Optional[Dataset] = None,
            eval_dataset: Optional[Dataset] = None,
            data_collator: Optional[DataCollator] = None,
            seed: int = 42,
            overwrite_output_dir: bool = False,
            resume_from_checkpoint: Optional[str] = None,
            output_dir: Optional[str] = None,
            logging_dir: Optional[str] = None,
            save_model: Optional[bool] = False,
    ):
        self.model: MLClassModel = model
        self.train_dataset: Dataset = train_dataset
        self.eval_dataset: Dataset = eval_dataset
        self.model_name = self.model.model_name
        self.data_collator = data_collator if data_collator is not None else self._data_collator
        self.seed = seed

        self.overwrite_output_dir: bool = overwrite_output_dir
        self.resume_from_checkpoint: Optional[str] = resume_from_checkpoint
        self.output_dir: Optional[str] = output_dir
        self.logging_dir: Optional[str] = logging_dir
        self.save_model: Optional[bool] = save_model if self.output_dir is not None else False

        self.init_trainer()

    def set_seed(self, seed: Optional[int] = None):
        if seed is None:
            seed = self.seed
        set_seed(seed=seed)

    def init_trainer(self):
        self.set_seed(self.seed)

        if self.output_dir is not None:
            #TODO 判断overwrite_output_dir？
            if not self.overwrite_output_dir:
                checkpoint = os.path.join(self.output_dir, "model.pkl")
                if self.resume_from_checkpoint is not None and os.path.exists(self.resume_from_checkpoint):
                    checkpoint = self.resume_from_checkpoint
                self._load_model(checkpoint)

    def train(self, train_dataset: Optional[Dataset] = None, resume_from_checkpoint: Optional[str] = None,save_model: Optional[bool] = None,**kwargs):
        if train_dataset is None:
            train_dataset = self.train_dataset
        if resume_from_checkpoint is None:
            self._load_model(resume_from_checkpoint)
        input_features, labels = self.data_collator(train_dataset)
        result = self.model.fit(input_features, labels, **kwargs)

        # save model
        if save_model is None:
            save_model=self.save_model
        if save_model and self.output_dir is not None:
            joblib.dump(self.model.model, os.path.join(self.output_dir, "model.pkl"))
        return result

    def eval(self, eval_dataset: Optional[Dataset] = None):
        if eval_dataset is None:
            eval_dataset = self.eval_dataset

        input_features, labels = self.data_collator(eval_dataset)
        _pred = self.predict(input_features)
        result = self.model.compute_metrics(_pred, labels)
        logger.info(f"eval result: \n{json.dumps(result, indent=4, ensure_ascii=False)}")
        return result

    def predict(self, x_test: Dataset):
        return self.model.predict(x_test)

    def predict_proba(self, x_test):
        return self.model.predict_proba(x_test)

    def _load_model(self, model_path: Optional[str] = None):
        if model_path is not None and os.path.exists(model_path):
            logger.info(f"load model from {model_path}")
            self.model.model = joblib.load(model_path)

    @staticmethod
    def _data_collator(dataset: Dataset):
        loader = DataLoader(dataset, batch_size=len(dataset))
        input_features, labels = next(iter(loader))
        input_features, labels = input_features.numpy(), labels.numpy()
        return input_features, labels

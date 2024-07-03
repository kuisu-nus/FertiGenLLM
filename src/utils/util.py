import os

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, matthews_corrcoef, accuracy_score, recall_score, precision_score
import torch.distributed as dist


class EarlyStopper:
    def __init__(self, patience=10, min_delta=1e-6):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.min_loss = np.Inf

    def __call__(self, loss):
        if np.isnan(loss):
            return True

        if loss < self.min_loss:
            self.min_loss = loss
            self.counter = 0
        elif loss > (self.min_loss + self.min_delta):
            self.counter += 1
            if self.counter >= self.patience:
                return True
        return False


def compute_metrics_f1_score(eval_pred):
    """Computes F1 score for binary classification"""
    predictions = np.argmax(eval_pred.predictions, axis=-1)
    references = eval_pred.label_ids
    r = {'f1_score': f1_score(references, predictions)}
    return r


def compute_metrics(eval_pred):
    """Computes Matthews correlation coefficient (MCC score) for binary classification"""
    if type(eval_pred.predictions) is tuple:
        _predictions, _ = eval_pred.predictions
    else:
        _predictions = eval_pred.predictions
    predictions = np.argmax(_predictions, axis=-1)
    references = eval_pred.label_ids
    r = {
        'mcc_score': matthews_corrcoef(references, predictions),
        'f1_score': f1_score(references, predictions),
        'accuracy_score': accuracy_score(references, predictions),
        'recall_score': recall_score(references, predictions),
        'precision_score': precision_score(references, predictions),
    }
    return r


def is_main_process():
    return not dist.is_initialized() or dist.get_rank() == 0


def read_structure_data(path: str, start_colum: int = None, label=None, sep=None, **kwargs):
    assert os.path.exists(path), f"{path} is not exits"

    if os.path.basename(path).endswith("xlsx"):
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path, sep=sep, **kwargs)
    if start_colum:
        df = df.iloc[:, start_colum:]

    if label:
        return df.drop(label, axis=1), df[label]
    return df

import logging

import numpy as np
from sklearn.metrics import f1_score, matthews_corrcoef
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
    predictions = np.argmax(eval_pred.predictions, axis=-1)
    references = eval_pred.label_ids
    r = {
        'mcc_score': matthews_corrcoef(references, predictions),
        'f1_score': f1_score(references, predictions)
    }
    return r


def is_main_process():
    return not dist.is_initialized() or dist.get_rank() == 0


def setup_logger(name: str = __name__, level=logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(level)
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    logger.addHandler(handler)

    # Only log in the main process
    if not is_main_process():
        logger.setLevel(logging.WARNING)

    return logger

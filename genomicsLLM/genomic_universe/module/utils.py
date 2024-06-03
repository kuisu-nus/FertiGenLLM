#!/usr/bin/env python
# -*- coding: UTF-8 -*-
# @Project : genomicsLLM 
# @File    : utils.py
# @Author  : zhangchao
# @Date    : 2024/6/3 16:50 
# @Email   : zhangchao5@genomics.cn
import numpy as np


class EarlyStopper:
    """
    Early stopping to stop the training when the loss does not improve after
    certain epochs.

    Parameters
    ----------
    patience : int
        The number of epochs to wait before stopping the training.
    min_delta : float
        The minimum increase in the loss to qualify as an improvement.

    Examples
    --------
    >>> early_stopper = EarlyStopper(patience=10, min_delta=1e-6)
    >>> for epoch in range(100):
    ...     loss = train()
    ...     if early_stopper(loss):
    ...         print(f'Early stopping on epoch {epoch}')
    ...         break
    """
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

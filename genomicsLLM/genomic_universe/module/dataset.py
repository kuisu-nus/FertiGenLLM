#!/usr/bin/env python
# -*- coding: UTF-8 -*-
# @Project : genomicsLLM 
# @File    : dataset.py
# @Author  : zhangchao
# @Date    : 2024/6/3 16:49 
# @Email   : zhangchao5@genomics.cn
from torch.utils.data import Dataset


class CustomDataset(Dataset):
    """
    Custom dataset class

    Args:
        Dataset (torch.utils.data.Dataset): PyTorch dataset class
    """
    def __init__(self, **kwargs):
        raise NotImplementedError

    def __len__(self):
        raise NotImplementedError

    def __getitem__(self, idx):
        raise NotImplementedError

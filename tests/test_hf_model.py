#!/usr/bin/env python
# -*- coding:utf-8 -*-
import os
import sys
import unittest

from transformers.utils import logging

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
logging.set_verbosity_info()
logger = logging.get_logger(__name__)
logger.setLevel(logging.INFO)

import torch



class TestHfModel(unittest.TestCase):
    def setUp(self) -> None:
        self.device = "cuda:2"

    def test_cuda(self):
        print("cuda is ", torch.cuda.is_available())

    def test_nt(self):
        # test_hf_model.TestHfModel.test_nt
        from transformers import trainer

        from src.models.nt import NtForSequenceClassification, NtConfig, NtTokenizer
        save_dir = "/home/share/huadjyin/home/s_sukui/03_project/01_GeneLLM/genomicsLLM/outputs/trainer"
        config = NtConfig(vocab_size=1024)
        logger.info(f"config: {config}")

        model = NtForSequenceClassification(config=config)
        logger.info((f"model: {model}"))
        model.save_pretrained(os.path.join(save_dir, "nt"))

        vocab_file = "/home/share/huadjyin/home/s_sukui/03_project/01_GeneLLM/genomicsLLM/src/models/dna_lstm/vocab.txt"
        tokenizer = NtTokenizer(vocab_file=vocab_file)





if __name__ == "__main__":
    pass

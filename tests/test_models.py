import sys
import os
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
from torch.utils.data import DataLoader

from src.dataloaders.datasets.evo_tokenizer import EvoCharLevelTokenizer
from src.trainers.loss_fn import GeneLoss


class TestModel(unittest.TestCase):
    def setUp(self) -> None:
        self.device = "cuda:0"

    def test_cuda(self):
        print("cuda is ", torch.cuda.is_available())

    def test_evo_embed(self):
        # test_models.TestModel.test_evo_embed
        from src.models.evo import EvoEmbedding

        model = EvoEmbedding(model_name="evo-1-8k-base", device=self.device)
        self.test_model(model, self.device)

    def test_evo_class(self):
        # test_models.TestModel.test_evo_class
        from src.models.evo import EvoForClassifier

        model = EvoForClassifier(model_name="evo-1-8k-base", device=self.device, num_classes=2)
        self.test_model(model, self.device)

    def test_evo_lora_for_class(self):
        # test_models.TestModel.test_evo_lora_for_class
        from src.models.evo import EvoLoraForClassifier

        model = EvoLoraForClassifier(model_name="evo-1-8k-base", device=self.device, num_classes=2)
        self.test_model(model, self.device)

    def test_evo_with_genomic_benchmark(self):
        # test_models.TestModel.test_evo_with_genomic_benchmark
        from src.models.evo import EvoForClassifier
        from src.dataloaders.datasets.evo_tokenizer import EvoCharLevelTokenizer
        from src.dataloaders.datasets.genomic_bench_dataset import GenomicBenchmarkDataset

        device = "cuda:0"
        batch_size = 1
        model = EvoForClassifier(model_name="evo-1-8k-base", device=device, num_classes=2)
        tokenizer = EvoCharLevelTokenizer(512)

        dest_path = "/home/share/huadjyin/home/s_liulin4/datasets/benchmarkData/Genomic_benchmarks"
        dataset = GenomicBenchmarkDataset(
            dataset_name="human_nontata_promoters",
            split='test',  #
            tokenizer=tokenizer,
            dest_path=dest_path,
            return_mask=False,
        )
        train_loader = DataLoader(
            dataset=dataset,
            batch_size=batch_size,
            collate_fn=dataset.collate_fn,
        )

        self.train_model(train_loader, model, device=device)

    def test_evo_lora_with_gue(self):
        # test_models.TestModel.test_evo_lora_with_gue
        from src.models.evo import EvoForClassifier
        from src.dataloaders.datasets.gue_dataset import GueDataset
        from src.dataloaders.datasets.evo_tokenizer import EvoCharLevelTokenizer

        batch_size = 1
        dest_path = "/home/share/huadjyin/home/s_liulin4/datasets/benchmarkData/DNABERT_GUE/GUE/EMP"
        data_name = "H3"

        dataset = GueDataset(
            dest_path=dest_path,
            tokenizer=EvoCharLevelTokenizer(512),
            dataset_name=data_name,
            split="train",
        )
        train_loader = DataLoader(
            dataset=dataset,
            batch_size=batch_size,
            collate_fn=dataset.collate_fn,
        )

        model = EvoForClassifier(model_name="evo-1-8k-base", device=self.device, num_classes=2)
        self.train_model(train_loader, model, device=self.device)

    def test_hyena_base_model(self):
        # test_models.TestModel.test_hyena_base_model
        import json

        from src.models.hyenadna.standalone_hyenadna import HyenaDNAModel

        use_head = False
        n_classes = 2  # not used for embeddings only
        pretrained_model_name_or_path = "/home/share/huadjyin/home/s_sukui/02_data/01_model/hyenadna-tiny-1k-seqlen-hf/"
        config = json.load(open(os.path.join(pretrained_model_name_or_path, 'config.json'), encoding="utf8"))
        print(config)
        layer = {
            "d_model": 128,
            "l_max": 1024,
            "order": 3
        }

        model = HyenaDNAModel(**config, layer=layer, use_head=use_head, n_classes=n_classes)
        print(model)

    @staticmethod
    def train_model(train_loader, model, device="cuda:0"):
        for i, sample in enumerate(train_loader):
            print(f'#############{i}###################################')
            input_ids, batch_label = sample["input"], sample["label"]
            print('Batch input_ids shape: ', input_ids.shape)
            output = model(input_ids.to(device))
            logist = output.last_hidden_state
            loss = GeneLoss.cross_entropy_loss(
                pred=logist,
                target=batch_label,
            )
            print(f'Batch {i} loss: ', loss)
            print(f'Batch {i} logist: ', logist)
            print(f'Batch {i} label: ', batch_label)
            print('Batch shape (batch, length, vocab): ', logist.shape)
            print('Batch embedding shape (batch, length, embedding_dim): ', output.hidden_states.shape)
            if i > 10: break

    @staticmethod
    def test_model(model, device):
        print(model)
        tokenizer = EvoCharLevelTokenizer(512)

        sequences = ['AGCT', 'ACC']
        input_ids = tokenizer.tokenize_batch(text_batch=sequences)
        input_ids = torch.tensor(input_ids).long()
        output = model(input_ids.to(device))
        logist = output.last_hidden_state
        print('Batch logist: ', logist)
        print('Batch shape (batch, length, vocab): ', logist.shape)
        print('Batch embedding shape (batch, length, embedding_dim): ', output.hidden_states.shape)

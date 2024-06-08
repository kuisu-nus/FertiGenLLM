import sys
import os
import unittest
import logging

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
from torch.utils.data import DataLoader

from src.dataloaders.datasets.evo_tokenizer import EvoCharLevelTokenizer
from src.trainers.loss_fn import GeneLoss

logging.basicConfig(level=logging.INFO)


class TestModel(unittest.TestCase):
    def setUp(self) -> None:
        self.device = "cuda:0"

    def test_cuda(self):
        print("cuda is ", torch.cuda.is_available())

    def test_evo_embed(self):
        # test_models.TestModel.test_evo_embed
        from src.models.evo import EvoEmbedding

        pretrained_model_name_or_path = "/home/share/huadjyin/home/s_sukui/02_data/01_model/evo-1-8k-base"
        model = EvoEmbedding(pretrained_model_name_or_path=pretrained_model_name_or_path, device=self.device)
        self.test_model(model, self.device)

    def test_evo_class(self):
        # test_models.TestModel.test_evo_class
        from src.models.evo import EvoForClassifier

        pretrained_model_name_or_path = "/home/share/huadjyin/home/s_sukui/02_data/01_model/evo-1-8k-base"
        model = EvoForClassifier(
            pretrained_model_name_or_path=pretrained_model_name_or_path,
            device=self.device,
            num_classes=2
        )
        self.test_model(model, self.device)

    def test_evo_lora_for_class(self):
        # test_models.TestModel.test_evo_lora_for_class
        from src.models.evo import EvoLoraForClassifier

        pretrained_model_name_or_path = "/home/share/huadjyin/home/s_sukui/02_data/01_model/evo-1-8k-base"
        model = EvoLoraForClassifier(
            pretrained_model_name_or_path=pretrained_model_name_or_path,
            device=self.device,
            num_classes=2
        )
        self.test_model(model, self.device)

    def test_evo_with_genomic_benchmark(self):
        # test_models.TestModel.test_evo_with_genomic_benchmark
        from src.models.evo import EvoLoraForClassifier
        from src.dataloaders.datasets.evo_tokenizer import EvoCharLevelTokenizer
        from src.dataloaders.datasets.genomic_bench_dataset import GenomicBenchmarkDataset

        batch_size = 1
        pretrained_model_name_or_path = "/home/share/huadjyin/home/s_sukui/02_data/01_model/evo-1-8k-base"
        model = EvoLoraForClassifier(
            pretrained_model_name_or_path=pretrained_model_name_or_path,
            device=self.device,
            num_classes=2
        )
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

        self.train_model(train_loader, model, device=self.device)

    def test_evo_lora_with_gue(self):
        # test_models.TestModel.test_evo_lora_with_gue
        from src.models.evo import EvoLoraForClassifier
        from src.dataloaders.datasets.gue_dataset import GueDataset
        from src.dataloaders.datasets.evo_tokenizer import EvoCharLevelTokenizer

        batch_size = 1
        dest_path = "/home/share/huadjyin/home/s_liulin4/datasets/benchmarkData/DNABERT_GUE/GUE/EMP"
        pretrained_model_name_or_path = "/home/share/huadjyin/home/s_sukui/02_data/01_model/evo-1-8k-base"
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

        model = EvoLoraForClassifier(pretrained_model_name_or_path, device=self.device, num_classes=2)
        self.train_model(train_loader, model, device=self.device)

    def test_hyena_base_model(self):
        # test_models.TestModel.test_hyena_base_model

        from src.models.hyenadna.model import HyenaDNAPreTrainedModel, HyenaDNAModel, HyenaDNAEmbedding

        max_length = 1024
        pretrained_model_name_or_path = "/home/share/huadjyin/home/s_sukui/02_data/01_model/hyenadna/hyenadna-tiny-1k-seqlen-hf/"
        # config = json.load(open(os.path.join(pretrained_model_name_or_path, 'config.json'), encoding="utf8"))
        # print(config)

        # model = HyenaDNAModel(**config, use_head=use_head, n_classes=n_classes)
        # model = HyenaDNAPreTrainedModel.from_pretrained(
        #     pretrained_model_name_or_path
        # )
        model = HyenaDNAEmbedding(model_name_or_path=pretrained_model_name_or_path, device=self.device)
        print(model)

        tokenizer = model.get_tokenizer

        sequence = 'ACTG' * int(max_length / 4)  # add special token in end
        print("sequence length: ", len(sequence))
        tok_seq = tokenizer(sequence)
        tok_seq = tok_seq["input_ids"]  # grab ids

        # place on device, convert to tensor
        tok_seq = torch.LongTensor(tok_seq).unsqueeze(0)  # unsqueeze for batch dim
        tok_seq = tok_seq.to(self.device)

        # prep model and forward
        model.to(self.device)
        model.eval()
        with torch.inference_mode():
            logist = model(tok_seq)
            embeddings = logist.hidden_states

        print(embeddings.shape)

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

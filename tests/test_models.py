import sys
import os
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.trainers.loss_fn import GeneLoss


class TestModel(unittest.TestCase):
    def test_cuda(self):
        import torch
        print("cuda is ", torch.cuda.is_available())

    def test_evo_embed(self):
        from src.models.evo import EvoEmbedding
        from stripedhyena.tokenizer import CharLevelTokenizer
        from src.dataloaders.utils import prepare_batch

        device = "cuda:0"
        model = EvoEmbedding(model_name="evo-1-8k-base", device=device)
        print(model)
        tokenizer = CharLevelTokenizer(512)

        sequences = ['AGCT', 'ACC']
        input_ids, seq_lengths = prepare_batch(
            sequences,
            tokenizer,
            prepend_bos=False,
            device=device,
        )
        output = model(input_ids)
        logist = output.last_hidden_state
        print('Batch logist: ', logist)
        print('Batch shape (batch, length, vocab): ', logist.shape)
        print('Batch embedding shape (batch, length, embedding_dim): ', output.hidden_states.shape)

    def test_evo_class(self):
        from src.models.evo import EvoForClassifier
        from stripedhyena.tokenizer import CharLevelTokenizer
        from src.dataloaders.utils import prepare_batch

        device = "cuda:0"
        model = EvoForClassifier(model_name="evo-1-8k-base", device=device, num_classes=2)
        print(model)
        tokenizer = CharLevelTokenizer(512)

        sequences = ['AGCT', 'ACC']
        input_ids, seq_lengths = prepare_batch(
            sequences,
            tokenizer,
            prepend_bos=False,
            device=device,
        )
        output = model(input_ids)
        logist = output.last_hidden_state
        print('Batch logist: ', logist)
        print('Batch shape (batch, length, vocab): ', logist.shape)
        print('Batch embedding shape (batch, length, embedding_dim): ', output.hidden_states.shape)

    def test_evo_with_genomic_benchmark(self):
        from torch.utils.data import DataLoader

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
        from torch.utils.data import DataLoader

        from src.models.evo import EvoForClassifier
        from src.dataloaders.datasets.gue_dataset import GueDataset
        from src.dataloaders.datasets.evo_tokenizer import EvoCharLevelTokenizer

        device = "cuda:3"
        batch_size = 2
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

        model = EvoForClassifier(model_name="evo-1-8k-base", device=device, num_classes=2)
        self.train_model(train_loader, model, device=device)

    def train_model(self, train_loader, model, device="cuda:0"):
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

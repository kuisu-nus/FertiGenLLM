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
        dest_path = "/home/share/huadjyin/home/s_liulin4/datasets/benchmarkData/Genomic_benchmarks"

        model = EvoLoraForClassifier(
            pretrained_model_name_or_path=pretrained_model_name_or_path,
            device=self.device,
            num_classes=2
        )
        tokenizer = EvoCharLevelTokenizer(512)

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

        from src.models.hyenadna.model import HyenaLoraForClassifier
        from src.dataloaders.datasets.gue_dataset import GueDataset

        batch_size = 2
        pretrained_model_name_or_path = "/home/share/huadjyin/home/s_sukui/02_data/01_model/hyenadna/hyenadna-tiny-1k-seqlen-hf/"
        dest_path = "/home/share/huadjyin/home/s_liulin4/datasets/benchmarkData/DNABERT_GUE/GUE/EMP"

        model = HyenaLoraForClassifier(pretrained_model_name_or_path, device=self.device)
        tokenizer = model.embedding.get_tokenizer

        data_name = "H3"
        dataset = GueDataset(
            dest_path=dest_path,
            tokenizer=tokenizer,
            dataset_name=data_name,
            split="test",
        )
        train_loader = DataLoader(
            dataset=dataset,
            batch_size=batch_size,
            collate_fn=dataset.collate_fn,
        )
        self.train_model(train_loader, model, device=self.device)

    def test_nt_base_model(self):
        # test_models.TestModel.test_nt_base_model

        from src.models.nucleotide_transformer import NTLoraForClassifier
        from src.dataloaders.datasets.gue_dataset import GueDataset

        batch_size = 2
        pretrained_model_name_or_path = "/home/share/huadjyin/home/yinpeng/ljl/NT_space/models/50M_multi_species_v2"
        dest_path = "/home/share/huadjyin/home/s_liulin4/datasets/benchmarkData/DNABERT_GUE/GUE/EMP"

        model = NTLoraForClassifier(pretrained_model_name_or_path, device=self.device)
        tokenizer = model.embedding.get_tokenizer

        data_name = "H3"
        dataset = GueDataset(
            dest_path=dest_path,
            tokenizer=tokenizer,
            dataset_name=data_name,
            split="test",
        )
        train_loader = DataLoader(
            dataset=dataset,
            batch_size=batch_size,
            collate_fn=dataset.collate_fn,
        )
        self.train_model(train_loader, model, device=self.device)

    def test_nt_trainer(self):
        # test_models.TestModel.test_nt_trainer

        from transformers import Trainer
        from transformers import TrainingArguments
        from datasets import load_dataset, Dataset

        from src.trainers.base_trainer import CustomTrainer
        from src.models.nucleotide_transformer import NTLoraForClassifier
        from src.dataloaders.datasets.gue_dataset import GueDataset

        batch_size = 2
        os.environ["WANDB_MODE"] = "offline"
        pretrained_model_name_or_path = "/home/share/huadjyin/home/yinpeng/ljl/NT_space/models/50M_multi_species_v2"
        dest_path = "/home/share/huadjyin/home/s_liulin4/datasets/benchmarkData/DNABERT_GUE/GUE/EMP"
        output_dir = "/home/share/huadjyin/home/s_sukui/03_project/01_GeneLLM/genomicsLLM/outputs/NT50MLoraH3/nt-finetuned-lora"

        model = NTLoraForClassifier(pretrained_model_name_or_path, device=self.device)
        tokenizer = model.embedding.get_tokenizer

        data_name = "H3"
        train_dataset = GueDataset(
            dest_path=dest_path,
            tokenizer=tokenizer,
            dataset_name=data_name,
            split="train",
        )
        test_dataset = GueDataset(
            dest_path=dest_path,
            tokenizer=tokenizer,
            dataset_name=data_name,
            split="test",
        )
        ds_train_promoter = Dataset.from_dict({"input": train_dataset.sequences,
                                               'labels': train_dataset.labels.tolist()})
        ds_test_promoter = Dataset.from_dict({"input": test_dataset.sequences,
                                              'labels': test_dataset.labels.tolist()})

        def tokenize_function(examples):
            outputs = tokenizer(examples["input"])
            return outputs

        train_data = ds_train_promoter.map(
            tokenize_function,
            batched=True,
            remove_columns=["input"],
        )
        test_data = ds_test_promoter.map(
            tokenize_function,
            batched=True,
            remove_columns=["input"],
        )

        args_enhancers = TrainingArguments(
            output_dir=output_dir,
            remove_unused_columns=False,
            evaluation_strategy="steps",
            save_strategy="no",
            learning_rate=5e-4,
            per_device_train_batch_size=8,
            gradient_accumulation_steps=1,
            per_device_eval_batch_size=64,
            num_train_epochs=2,
            logging_steps=100,
            load_best_model_at_end=False,  # Keep the best model according to the evaluation
            metric_for_best_model="mcc_score",  # The mcc_score on the evaluation dataset used to select the best model
            label_names=["labels"],
            dataloader_drop_last=True,
            max_steps=100000,
            label_smoothing_factor=0.1,

        )

        trainer = CustomTrainer(
            model,
            args_enhancers,
            train_dataset=train_data,
            eval_dataset=test_data,
            tokenizer=model.embedding.get_tokenizer,
            # data_collator=dataset.collate_fn,
            # compute_metrics=compute_metrics_mcc,
        )
        train_results = trainer.train()
        print(train_results)

    def test_nt_trainer_lora(self):
        # test_models.TestModel.test_nt_trainer_lora

        from transformers import Trainer
        from transformers import TrainingArguments
        from datasets import Dataset
        import pandas as pd
        from transformers import AutoTokenizer
        from Bio import SeqIO
        import numpy as np

        from src.models.nucleotide_transformer import NTLoraForClassifier

        os.environ["WANDB_MODE"] = "offline"
        pretrained_model_name_or_path = "/home/share/huadjyin/home/yinpeng/ljl/NT_space/models/50M_multi_species_v2"
        output_dir = "/home/share/huadjyin/home/s_sukui/03_project/01_GeneLLM/genomicsLLM/outputs/NT50MLoraH3/nt-finetuned-lora"

        data_name = "H3"
        num_labels_promoter = 2
        train_file = f"/home/share/huadjyin/home/s_liulin4/datasets/benchmarkData/NT_benchmarks/{data_name}/train.fna"
        test_file = f"/home/share/huadjyin/home/s_liulin4/datasets/benchmarkData/NT_benchmarks/{data_name}/test.fna"

        # Load the model
        # model = AutoModelForSequenceClassification.from_pretrained(
        #     pretrained_model_name_or_path,
        #     local_files_only=True,
        #     trust_remote_code=True,
        #     num_labels=num_labels_promoter
        # )
        model = NTLoraForClassifier(
            pretrained_model_name_or_path,
            device=self.device
        )

        print(model)
        model = model.to(self.device)
        print('got model')

        ids = []
        labels = []
        seqs = []

        with open(train_file, "r") as fna_file:
            # Read the FNA sequences using SeqIO.parse()
            sequences = SeqIO.parse(fna_file, "fasta")

            # Create an empty list to store the sequence information
            sequence_table = []

            # Iterate over each sequence in the FNA file
            for sequence in sequences:
                # Access sequence information using its attributes
                name = sequence.id
                ids.append(name)
                description = sequence.description
                labels.append(description)
                seq = str(sequence.seq)
                seqs.append(seq)

                # Append the sequence information to the table list
                sequence_table.append([name, description, seq])
                # if len(ids) > 1000:
                #     break

        labels = [int(s.split('|')[-1]) for s in labels]
        train_dataset_promoter = pd.DataFrame({
            'id': ids,
            'label': labels,
            'sequence': seqs
        })

        print("train data: ", train_dataset_promoter['label'].head())

        ids = []
        labels = []
        seqs = []
        with open(test_file, "r") as fna_file:
            # Read the FNA sequences using SeqIO.parse()
            sequences = SeqIO.parse(fna_file, "fasta")

            # Create an empty list to store the sequence information
            sequence_table = []

            # Iterate over each sequence in the FNA file
            for sequence in sequences:
                # Access sequence information using its attributes
                name = sequence.id
                ids.append(name)
                description = sequence.description
                labels.append(description)
                seq = str(sequence.seq)
                seqs.append(seq)

                # Append the sequence information to the table list
                sequence_table.append([name, description, seq])
                # if len(ids) > 100:
                #     break

        labels = [int(s.split('|')[-1]) for s in labels]
        test_dataset_promoter = pd.DataFrame({
            'id': ids,
            'label': labels,
            'sequence': seqs
        })

        # Get training data
        train_sequences_promoter = train_dataset_promoter['sequence']
        train_labels_promoter = train_dataset_promoter['label']

        # Get test data
        test_sequences_promoter = test_dataset_promoter['sequence']
        test_labels_promoter = test_dataset_promoter['label']

        # Load the tokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            pretrained_model_name_or_path,
            local_files_only=True,
            trust_remote_code=True
        )

        # Promoter dataset
        ds_train_promoter = Dataset.from_dict({"data": train_sequences_promoter, 'labels': train_labels_promoter})
        ds_test_promoter = Dataset.from_dict({"data": test_sequences_promoter, 'labels': test_labels_promoter})

        def tokenize_function(examples):
            outputs = tokenizer(examples["data"])
            return outputs

        # Creating tokenized promoter dataset
        tokenized_datasets_train_promoter = ds_train_promoter.map(
            tokenize_function,
            batched=True,
            remove_columns=["data"],
        )
        tokenized_datasets_test_promoter = ds_test_promoter.map(
            tokenize_function,
            batched=True,
            remove_columns=["data"],
        )

        batch_size = 8
        args_promoter = TrainingArguments(
            output_dir,
            remove_unused_columns=False,
            evaluation_strategy="steps",
            save_strategy="steps",
            learning_rate=1e-5,
            per_device_train_batch_size=batch_size,
            gradient_accumulation_steps=1,
            per_device_eval_batch_size=64,
            num_train_epochs=2,
            logging_steps=100,
            load_best_model_at_end=True,  # Keep the best model according to the evaluation
            # metric_for_best_model="mcc_score",
            label_names=["labels"],
            dataloader_drop_last=True,
            max_steps=1000
        )

        # Define the metric for the evaluation using the f1 score
        for name, param in model.named_parameters():
            if param.requires_grad:
                print(f"optimizer param: {name}: {param.shape}")

        # def compute_metrics_mcc(eval_pred):
        #     """Computes Matthews correlation coefficient (MCC score) for binary classification"""
        #     predictions = np.argmax(eval_pred.predictions, axis=-1)
        #     references = eval_pred.label_ids
        #     r = {'mcc_score': metrics.matthews_corrcoef(references, predictions)}
        #     return r

        trainer = Trainer(
            model.to(self.device),
            args_promoter,
            train_dataset=tokenized_datasets_train_promoter,
            eval_dataset=tokenized_datasets_test_promoter,
            tokenizer=tokenizer,
            # compute_metrics=compute_metrics_mcc
        )

        train_results = trainer.train()
        print(train_results)

    @staticmethod
    def train_model(train_loader, model, device="cuda:0"):
        for i, sample in enumerate(train_loader):
            print(f'#############{i}###################################')
            input_ids, batch_label = sample["input"], sample["label"]
            print('Batch input_ids shape: ', input_ids.shape)
            output = model(input_ids.to(device))
            logist = output.last_hidden_state
            loss = GeneLoss.cross_entropy_loss(
                logist=logist,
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
        input_ids = tokenizer.batch_encode_plus(batch_text_or_text_pairs=sequences)
        input_ids = torch.tensor(input_ids).long()
        output = model(input_ids.to(device))
        logist = output.last_hidden_state
        print('Batch logist: ', logist)
        print('Batch shape (batch, length, vocab): ', logist.shape)
        print('Batch embedding shape (batch, length, embedding_dim): ', output.hidden_states.shape)

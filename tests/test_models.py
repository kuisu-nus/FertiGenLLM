import sys
import os
import unittest
import logging

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
from torch.utils.data import DataLoader

from src.trainers.loss_fn import GeneLoss

logging.basicConfig(level=logging.INFO)


class TestModel(unittest.TestCase):
    def setUp(self) -> None:
        self.device = "cuda:2"

    def test_cuda(self):
        print("cuda is ", torch.cuda.is_available())

    def test_lucaone_class(self):
        # test_models.TestModel.test_lucaone_class
        from src.models.lucaone.lucaone_gplm import LucaGPLM, LucaGPLMConfig
        from src.models.lucaone.common.alphabet import BatchConverter
        from src.models.lucaone.common.alphabet import Alphabet

        pretrained_model_name_or_path = "/home/share/huadjyin/home/s_sukui/02_data/06_datasets/lucaone/lucaone/TrainedCheckPoint/models/lucagplm/v2.0/token_level,span_level,seq_level,structure_level/lucaone_gplm/20231125113045/checkpoint-step5600000/"
        model_config = LucaGPLMConfig.from_json_file(os.path.join(pretrained_model_name_or_path, "config.json"))
        model_config.pretrained_model_name = None
        print(model_config)

        model = LucaGPLM(
            config=model_config, args=None
        ).to(self.device)
        print(model)

        tokenizer = Alphabet.from_predefined(model_config.alphabet)
        batch_data_func = BatchConverter(
            task_level_type='seq_level',
            label_size=157,
            output_mode='multi_class',
            seq_subword=None,
            seq_tokenizer=tokenizer,
            no_position_embeddings=True,
            no_token_type_embeddings=True,
            truncation_seq_length=1502,
            truncation_matrix_length=1502,
            trunc_type='right', atom_tokenizer=None,
            atom_truncation_seq_length=None,
            atom_truncation_matrix_length=None,
            ignore_index=-100,
            non_ignore=False, prepend_bos=True, append_eos=True,
            max_sentence_length=None,
            max_sentences=None, matrix_add_special_token=False
        )
        sequences = [{"seq_type": "gene", "seq": "AGCTN", "vector": None, "matrix": None, "label": None},
                     {"seq_type": "gene", "seq": "ACCT", "vector": None, "matrix": None, "label": None}, ]
        input_ids = batch_data_func(sequences)
        input_ids["attention_mask"] = input_ids.pop("seq_attention_masks")

        output = model(input_ids["input_ids"].to(self.device))
        print(output.hidden_states.shape)

    def test_lucaone_base(self):
        # test_models.TestModel.test_lucaone_class
        from src.models.lucaone.lucaone_gplm import LucaGPLM, LucaGPLMConfig
        from src.models.lucaone.common.alphabet import BatchConverter
        from src.models.lucaone.common.alphabet import Alphabet

        pretrained_model_name_or_path = "/home/share/huadjyin/home/s_sukui/02_data/06_datasets/lucaone/lucaone/TrainedCheckPoint/models/lucagplm/v2.0/token_level,span_level,seq_level,structure_level/lucaone_gplm/20231125113045/checkpoint-step5600000/"
        # TODO： 需要将lucaone_base参照lucaone_glmp进行模型抽离，使其输入seq序列，能够得到预测结果。（seq->lucaone_glm-->embedding-->lucaone_base--> predict in the downtask）@由王楚遥和廖茂鸿同学共同负责实现

    def test_lucaone_embed(self):
        # test_models.TestModel.test_lucaone_embed
        from src.models.lucaone.model import LucaOneEmbedding

        pretrained_model_name_or_path = "/home/share/huadjyin/home/s_sukui/02_data/06_datasets/lucaone/lucaone/TrainedCheckPoint/models/lucagplm/v2.0/token_level,span_level,seq_level,structure_level/lucaone_gplm/20231125113045/checkpoint-step5600000/"
        model = LucaOneEmbedding(
            pretrained_model_name_or_path=pretrained_model_name_or_path,
            device=self.device
        )

        tokenizer = model.get_tokenizer

        sequences = ['AGCTN', 'ACCT']
        input_ids = tokenizer.batch_encode_plus(batch_text_or_text_pairs=sequences, padding=True)["input_ids"]
        input_ids = torch.tensor(input_ids).long()
        output = model(input_ids.to(self.device))
        print('Batch embedding shape (batch, length, embedding_dim): ', output.hidden_states.shape)

    def test_lstm_embedding(self):
        # test_models.TestModel.test_lstm_embedding
        from transformers import PretrainedConfig
        from src.models.dna_cnn.dnn_cnn import CNNEmbedding

        config = {
            "hidden_dim": 512, "vocab_size": 16, "embedding_dim": 512, "max_seq": 512, "device": self.device
        }
        config = PretrainedConfig(**config)

        model = CNNEmbedding(config)
        print(model)
        for name, value in model.named_parameters():
            print(name, value.shape)

        sequences = ['AGCTAGCTAGCTAGCTAGCTAGCT', 'ACCTAGCTAGCTACCTAGCTAGCT']
        input_ids = model.get_tokenizer.batch_encode_plus(batch_text_or_text_pairs=sequences)["input_ids"]
        input_ids = torch.tensor(input_ids).long()
        output = model(input_ids.to(self.device))
        print('Batch embedding shape (batch, length, embedding_dim): ', output.hidden_states.shape)

    def test_dna_lstm_class(self):
        # test_models.TestModel.test_dna_lstm_class
        from src.models.dna_lstm.dna_lstm import LSTMForClassifier

        pretrained_model_name_or_path = "/home/share/huadjyin/home/s_sukui/02_data/01_model/evo-1-8k-base"
        pretrained_model_name_or_path = "/home/share/huadjyin/home/yinpeng/ljl/NT_space/models/50M_multi_species_v2"
        model = LSTMForClassifier(
            pretrained_model_name_or_path=pretrained_model_name_or_path,
            device=self.device,
            num_classes=2
        )
        tokenizer = model.embedding.get_tokenizer
        self.test_model(model, tokenizer, self.device)

    def test_evo_embed(self):
        # test_models.TestModel.test_evo_embed
        from src.models.evo import EvoEmbedding
        from src.models.nucleotide_transformer import NTLoraForClassifier

        # pretrained_model_name_or_path = "/home/share/huadjyin/home/s_sukui/02_data/01_model/evo-1-8k-base"
        # model = EvoEmbedding(pretrained_model_name_or_path=pretrained_model_name_or_path, device=self.device)
        pretrained_model_name_or_path = "/home/share/huadjyin/home/yinpeng/ljl/NT_space/models/50M_multi_species_v2"
        model = NTLoraForClassifier(pretrained_model_name_or_path=pretrained_model_name_or_path, device=self.device)

        tokenizer = model.get_tokenizer

        sequences = ['AGCT', 'ACC']
        input_ids = tokenizer.batch_encode_plus(batch_text_or_text_pairs=sequences)["input_ids"]
        input_ids = torch.tensor(input_ids).long()
        output = model(input_ids.to(self.device))
        print('Batch embedding shape (batch, length, embedding_dim): ', output.hidden_states.shape)

    def test_evo_class(self):
        # test_models.TestModel.test_evo_class
        from src.models.evo import EvoForClassifier
        # from src.models.nucleotide_transformer import NTLoraForClassifier

        pretrained_model_name_or_path = "/home/share/huadjyin/home/s_sukui/02_data/01_model/evo-1-8k-base"
        # pretrained_model_name_or_path = "/home/share/huadjyin/home/yinpeng/ljl/NT_space/models/50M_multi_species_v2"
        model = EvoForClassifier(
            pretrained_model_name_or_path=pretrained_model_name_or_path,
            device=self.device,
            num_classes=2
        )
        tokenizer = model.embedding.get_tokenizer
        self.test_model(model, tokenizer, self.device)

    def test_evo_lora_for_class(self):
        # test_models.TestModel.test_evo_lora_for_class
        from src.models.evo import EvoLoraForClassifier

        pretrained_model_name_or_path = "/home/share/huadjyin/home/s_sukui/02_data/01_model/evo-1-8k-base"
        model = EvoLoraForClassifier(
            pretrained_model_name_or_path=pretrained_model_name_or_path,
            device=self.device,
            num_classes=2
        )
        tokenizer = model.embedding.get_tokenizer
        self.test_model(model, tokenizer, self.device)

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
            collate_fn=dataset.data_collator,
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
            collate_fn=dataset.data_collator,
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
            collate_fn=dataset.data_collator,
        )
        self.train_model(train_loader, model, device=self.device)

    def test_nt_base_model(self):
        # test_models.TestModel.test_nt_base_model

        from src.models.dna_transformer.dna_model import SampleTransForClassifier
        from src.models.jamba import JambaForClassifier
        from src.dataloaders.datasets.gue_dataset import GueDataset

        batch_size = 2
        pretrained_model_name_or_path = "/home/share/huadjyin/home/s_sukui/02_data/01_model/Jamba-tiny-random"
        dest_path = "/home/share/huadjyin/home/s_liulin4/datasets/benchmarkData/DNABERT_GUE/GUE/EMP"

        model = JambaForClassifier(pretrained_model_name_or_path, device=self.device)
        model.to(self.device)
        print(model)
        tokenizer = model.embedding.get_tokenizer

        data_name = "H3"
        dataset = GueDataset(
            dest_path=dest_path,
            tokenizer=tokenizer,
            dataset_name=data_name,
            split="test",
        )
        # train_loader = DataLoader(
        #     dataset=dataset,
        #     batch_size=batch_size,
        #     collate_fn=dataset.data_collator,
        # )
        self.train_model(dataset, model, device=self.device)

    def test_nt_trainer(self):
        # test_models.TestModel.test_nt_trainer

        from transformers import TrainingArguments
        from datasets import Dataset

        from src.trainers.base_trainer import CustomTrainer
        from src.models.nucleotide_transformer import NTLoraForClassifier
        from src.dataloaders.datasets.gue_dataset import GueDataset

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
            # data_collator=dataset.data_collator,
            # compute_metrics=compute_metrics_mcc,
        )
        train_results = trainer.train()
        print(train_results)

    def test_nt_trainer_lora(self):
        # test_models.TestModel.test_nt_trainer_lora

        from transformers import Trainer
        from transformers import TrainingArguments

        from src.utils.util import compute_metrics
        from src.models.nucleotide_transformer import NTLoraForClassifier
        from src.dataloaders.datasets.probiotics_dataset import ProbioticDataset

        os.environ["WANDB_MODE"] = "offline"
        pretrained_model_name_or_path = "/home/share/huadjyin/home/yinpeng/ljl/NT_space/models/50M_multi_species_v2"
        # pretrained_model_name_or_path = "/home/share/huadjyin/home/s_sukui/02_data/01_model/evo-1-8k-base"
        dest_path = "/home/share/huadjyin/home/s_sukui/02_data/07_genomics_data/Probiotics/ORF/RCtrlPGB_GPB/"
        output_dir = "/home/share/huadjyin/home/s_sukui/03_project/01_GeneLLM/genomicsLLM/outputs/NT50MLoraH3/nt-finetuned-lora"

        model = NTLoraForClassifier(
            pretrained_model_name_or_path,
            # device=self.device,
        )
        for name, param in model.named_parameters():
            if param.requires_grad:
                print(f"optimizer param: {name}: {param.shape}")
        print(model)
        print('got model')

        # Load the tokenizer
        tokenizer = model.embedding.get_tokenizer
        data_name = "seq_task"
        train_dataset = ProbioticDataset(
            dest_path=dest_path,
            tokenizer=tokenizer,
            dataset_name=data_name,
            split="train",
            max_length=3000,
        )
        test_dataset = ProbioticDataset(
            dest_path=dest_path,
            tokenizer=tokenizer,
            dataset_name=data_name,
            split="test",
            max_length=3000,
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
            max_steps=1000,
        )

        trainer = Trainer(
            model,
            args_promoter,
            train_dataset=train_dataset,
            eval_dataset=test_dataset,
            tokenizer=tokenizer,
            compute_metrics=compute_metrics,

        )

        train_results = trainer.train()
        print(train_results)

    @staticmethod
    def train_model(train_dataset, model, device=None):
        train_loader = DataLoader(
            dataset=train_dataset,
            batch_size=2,
            collate_fn=train_dataset.data_collator,
        )
        for i, sample in enumerate(train_loader):
            print(f'#############{i}###################################')
            input_ids, batch_label = sample["input_ids"], sample["labels"]
            # input_ids, batch_label = np.array([input_ids]), np.array([batch_label])
            # input_ids, batch_label = torch.tensor(input_ids).long(), torch.tensor(batch_label).long()
            # print('Batch input_ids shape: ', input_ids.shape)
            output = model(
                input_ids=input_ids.to(device),
                labels=batch_label.to(device),
                return_dict=True
            )
            logist = output.logits
            print(f'Batch {i} loss: ', output.loss)
            print(f'Batch {i} logist: ', logist)
            print(f'Batch {i} label: ', batch_label)
            # print('Batch shape (batch, length, vocab): ', logist.shape)
            # print('Batch embedding shape (batch, length, embedding_dim): ', output.hidden_states.shape)
            if i > 10: break

    @staticmethod
    def test_model(model, tokenizer, device):
        print(model)

        sequences = ['AGCT', 'ACCT']
        input_ids = tokenizer.batch_encode_plus(batch_text_or_text_pairs=sequences)["input_ids"]
        input_ids = torch.tensor(input_ids).long()
        output = model(input_ids.to(device), return_dict=True)
        logist = output.logits
        print('Batch logist: ', logist)
        print('Batch shape (batch, length, vocab): ', logist.shape)
        print('Batch embedding shape (batch, length, embedding_dim): ', output.hidden_states.shape)


class TestEvalModel(unittest.TestCase):
    def setUp(self) -> None:
        self.device = "cuda:0"

    def test_eval_nt_model(self):
        # test_models.TestEvalModel.test_eval_nt_model

        from transformers import Trainer
        from transformers import TrainingArguments
        from transformers import DataCollatorWithPadding
        import pandas as pd

        from src import utils
        from src.models.nucleotide_transformer import NTLoraForClassifier
        from src.dataloaders.datasets.probiotics_dataset import ProbioticDataset

        os.environ["WANDB_MODE"] = "offline"
        pretrained_model_name_or_path = "/home/share/huadjyin/home/yinpeng/ljl/NT_space/models/50M_multi_species_v2"
        checkpoint = "/home/share/huadjyin/home/s_sukui/03_project/01_GeneLLM/genomicsLLM/outputs/GPB_classifier_NTLoraForClassifier/checkpoint-6000"
        dest_path = "/home/share/huadjyin/home/s_sukui/02_data/07_genomics_data/Probiotics/samples/RCtrlB_GPB"
        output_dir = "/home/share/huadjyin/home/s_sukui/03_project/01_GeneLLM/genomicsLLM/outputs/GPB_classifier_NTLoraForClassifier/predicts"

        os.makedirs(output_dir, exist_ok=True)
        model = NTLoraForClassifier(
            pretrained_model_name_or_path,
            hidden_size=None,
            device=self.device
        )
        tokenizer = model.embedding.get_tokenizer

        predict_data_name = "test"
        probiotic_name_split = "GCA_905319565.2_500_no_lap"
        predict_dataset = ProbioticDataset(
            dest_path=dest_path,
            tokenizer=tokenizer,
            dataset_name=predict_data_name,
            split=probiotic_name_split,
        )

        # Set up training arguments
        training_args = TrainingArguments(
            output_dir=output_dir,
            logging_dir=output_dir,
            run_name="nt_probiotic_eval",
            label_names=["labels"],
            report_to=["wandb"],
            overwrite_output_dir=True,
            remove_unused_columns=False,
            do_train=False,
            do_eval=False,
            save_total_limit=2,
            per_device_eval_batch_size=256,
            # load_best_model_at_end=True,
            resume_from_checkpoint=checkpoint
        )

        # Set up Trainer
        data_collator = DataCollatorWithPadding(tokenizer)
        trainer = Trainer(
            model=model,
            args=training_args,
            # train_dataset=train_dataset,
            # eval_dataset=test_dataset,
            compute_metrics=utils.util.compute_metrics,
            data_collator=data_collator,
        )

        # Train model
        trainer._load_from_checkpoint(checkpoint)
        prediction_output = trainer.predict(predict_dataset)
        if isinstance(prediction_output.predictions, tuple):
            # output tuple with SequenceClassifierOutput
            predictions, embedding = prediction_output.predictions
        else:
            predictions, embedding = prediction_output.predictions, None
        new_df = pd.DataFrame()
        new_df['pred_label'] = predictions.argmax(-1)
        new_df['pred_0_prob'] = predictions[:, 0]
        new_df['pred_1_prob'] = predictions[:, 1]
        new_df['pred_label_prob'] = predictions.max(-1)
        new_df['true_label'] = prediction_output.label_ids
        new_df.to_csv(os.path.join(output_dir, f"predict_result_{predict_data_name}_{probiotic_name_split}.csv"),
                      header=True)
        with open(os.path.join(output_dir, f"predict_metrics_{predict_data_name}_{probiotic_name_split}.txt"),
                  "w") as f:
            f.write(str(prediction_output.metrics))
        print(prediction_output)


class TestMamba(unittest.TestCase):
    def setUp(self) -> None:
        self.device = "cuda:0"

    def test_mamba_example(self):
        # test_models.TestMamba.test_mamba_example
        import torch
        from mamba_ssm import Mamba2

        batch, length, dim = 2, 64, 64
        x = torch.randn(batch, length, dim).to("cuda:0")
        model = Mamba2(
            # this module uses roughly 3*expand*d_model^2 parameters
            d_model=dim,  # model dimension d_model
            d_state=64,  # SSM state expansion factor, typically 64 or 128
            d_conv=4,  # local convolution width
            expand=2,  # block expansion factor
            headdim=4
        ).to("cuda:0")
        y = model(x)
        assert y.shape == x.shape

    def test_mamba_LLM(self):
        # test_models.TestMamba.test_mamba_LLM
        from transformers import AutoTokenizer
        from transformers import MambaForCausalLM

        os.environ["WANDB_MODE"] = "offline"
        pretrained_model_name_or_path = "/home/share/huadjyin/home/s_sukui/02_data/01_model/mamba-130m-hf"

        model = MambaForCausalLM.from_pretrained(
            pretrained_model_name_or_path,
            device_map=None,
            trust_remote_code=True,
        ).to(self.device)

        tokenizer = AutoTokenizer.from_pretrained(
            pretrained_model_name_or_path,
            trust_remote_code=True
        )
        input_ids = tokenizer("Hey how are you doing?", return_tensors="pt")["input_ids"]
        output = model.generate(input_ids.to(self.device), max_new_tokens=10)
        print(f"output: {output}")
        print(tokenizer.batch_decode(output))

    def test_mamba_base_LLM(self):
        # test_models.TestMamba.test_mamba_base_LLM

        from src.utils.generation import decode
        from src.models.mamba2.model import MambaEmbedding

        pretrained_model_name_or_path = "/home/share/huadjyin/home/s_sukui/02_data/01_model/mamba-130m-hf"

        model = MambaEmbedding(pretrained_model_name_or_path, device=self.device).to(self.device)
        tokenizer = model.tokenizer

        input_ids = tokenizer("Hey how are you doing?", return_tensors="pt")["input_ids"]
        output = decode(
            input_ids=input_ids.to(self.device),
            model=model,
            max_length=50
        )
        print(f"output: {output}")
        print(tokenizer.batch_decode(output.sequences))

    def test_mamba_generation(self):
        # test_models.TestMamba.test_mamba_generation
        from mamba_ssm import MambaLMHeadModel
        from transformers import AutoTokenizer

        pretrained_model_name_or_path = "/home/share/huadjyin/home/s_sukui/02_data/01_model/mamba2-130m"
        dtype = torch.float16

        torch.manual_seed(2357)
        model = MambaLMHeadModel.from_pretrained(pretrained_model_name_or_path, device=self.device, dtype=dtype).to(
            self.device)
        tokenizer = AutoTokenizer.from_pretrained(
            pretrained_model_name_or_path,
            trust_remote_code=True
        )

        input_ids = tokenizer("Hey how are you doing?", return_tensors="pt")["input_ids"]

        out = model.generate(
            input_ids=input_ids.to(self.device), max_length=30, output_scores=True, return_dict_in_generate=True,
            cg=True,  # Can turn off CUDA graph for easier debugging
            # instead of sampling, we take output tokens from x, to get logits for testing
            # For actual generation, don't pass in teacher_outputs
            # teacher_outputs=input_ids,
        )
        out_seqs = out.sequences
        print(f"output: {tokenizer.batch_decode(out_seqs)}")
        # Hey how are you doing?\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n'
        # Mamba2 generate token is not working

    def test_mamba_train(self):
        # test_models.TestMamba.test_mamba_train

        from transformers import DataCollatorForLanguageModeling

        from src.models.mamba2.model import MambaEmbedding, MambaForClassifier, MambaForMaskML
        from src.dataloaders.datasets.gue_dataset import GueDataset

        os.environ["WANDB_MODE"] = "offline"
        pretrained_model_name_or_path = "/home/share/huadjyin/home/s_sukui/02_data/01_model/mamba2-130m"
        dest_path = "/home/share/huadjyin/home/s_liulin4/datasets/benchmarkData/DNABERT_GUE/GUE/EMP"

        model = MambaForMaskML(pretrained_model_name_or_path, device=self.device)
        print(model)

        for name, param in model.named_parameters():
            if param.requires_grad:
                print(f"optimizer param: {name}: {param.shape}")
        print(model)

        # Load the tokenizer
        tokenizer = model.embedding.get_tokenizer
        tokenizer.mask_token = "<mask>"
        data_name = "H3"
        train_dataset = GueDataset(
            dest_path=dest_path,
            tokenizer=tokenizer,
            dataset_name=data_name,
            split="train",
        )
        data_collator = DataCollatorForLanguageModeling(train_dataset.tokenizer)
        train_dataset.data_collator = data_collator

        model = model.to(self.device)
        self.train_model(train_dataset, model, self.device)

    @staticmethod
    def train_model(train_dataset, model, device=None):
        train_loader = DataLoader(
            dataset=train_dataset,
            batch_size=2,
            collate_fn=train_dataset.data_collator,
        )
        for i, sample in enumerate(train_loader):
            print(f'#############{i}###################################')
            input_ids, batch_label = sample["input_ids"], sample["labels"]
            # input_ids, batch_label = np.array([input_ids]), np.array([batch_label])
            # input_ids, batch_label = torch.tensor(input_ids).long(), torch.tensor(batch_label).long()
            # print('Batch input_ids shape: ', input_ids.shape)
            output = model(
                input_ids=input_ids.to(device),
                labels=batch_label.to(device),
                return_dict=True
            )
            logist = output.logits
            print(f'Batch {i} loss: ', output.loss)
            print(f'Batch {i} logist: ', logist)
            print(f'Batch {i} label: ', batch_label)
            # print('Batch shape (batch, length, vocab): ', logist.shape)
            # print('Batch embedding shape (batch, length, embedding_dim): ', output.hidden_states.shape)
            if i > 10: break

    @staticmethod
    def test_model(model, tokenizer, device):
        print(model)

        sequences = ['AGCT', 'ACCT']
        input_ids = tokenizer.batch_encode_plus(batch_text_or_text_pairs=sequences)["input_ids"]
        input_ids = torch.tensor(input_ids).long()
        output = model(input_ids.to(device), return_dict=True)
        logist = output.logits
        print('Batch logist: ', logist)
        print('Batch shape (batch, length, vocab): ', logist.shape)
        print('Batch embedding shape (batch, length, embedding_dim): ', output.hidden_states.shape)


class TestMultiTaskModel(unittest.TestCase):
    def setUp(self) -> None:
        self.device = "cuda:2"

    def test_nt_with_gue(self):
        # test_models.TestMultiTaskModel.test_nt_with_gue
        from src.models.nucleotide_transformer.model import NTForMultiTaskSequence, NTForClassifier
        from src.dataloaders.datasets.gue_dataset import MultiTaskGueDataset

        pretrained_model_name_or_path = "/home/share/huadjyin/home/yinpeng/ljl/NT_space/models/50M_multi_species_v2"
        dest_path = "/home/share/huadjyin/home/s_liulin4/datasets/benchmarkData/DNABERT_GUE/GUE/EMP"

        multi_task = {
            "gue_cls": {
                "type": "class",
                "num_classes": 2,
                "hidden_size": 128,
                "pooling": "cls",
                "loss_type": "cross_entropy",
                "weight": 0.8,
                "label_name": "gue_cls",
            },
            "seq_mlm": {
                "type": "mask",
                "num_classes": 10000,
                "hidden_size": 128,
                "pooling": "original",
                "loss_type": "cross_entropy",
                "weight": 0.2,
                "label_name": "seq_mlm",
            }
        }

        model = NTForMultiTaskSequence(
            pretrained_model_name_or_path=pretrained_model_name_or_path,
            multi_task=multi_task,
            device=self.device
        )
        print(model)
        tokenizer = model.embedding.get_tokenizer

        data_name = "H3"
        dataset = MultiTaskGueDataset(
            dest_path=dest_path,
            tokenizer=tokenizer,
            dataset_name=data_name,
            split="test",
        )
        self.train_model(dataset, model, device=self.device)

    @staticmethod
    def train_model(train_dataset, model, device=None):
        train_loader = DataLoader(
            dataset=train_dataset,
            batch_size=4,
            collate_fn=train_dataset.data_collator,
        )
        for i, sample in enumerate(train_loader):
            print(f'#############{i}###################################')
            input_ids, batch_label = sample["input_ids"], sample["labels"]
            # input_ids, batch_label = np.array([input_ids]), np.array([batch_label])
            # input_ids, batch_label = torch.tensor(input_ids).long(), torch.tensor(batch_label).long()
            # print('Batch input_ids shape: ', input_ids.shape)
            output = model(
                input_ids=input_ids.to(device),
                labels=batch_label,
                return_dict=True
            )
            logist = output.logits
            print(f'Batch {i} loss: ', output.loss)
            print(f'Batch {i} logist: ', logist)
            print(f'Batch {i} label: ', batch_label)
            # print('Batch shape (batch, length, vocab): ', logist.shape)
            # print('Batch embedding shape (batch, length, embedding_dim): ', output.hidden_states.shape)
            if i > 10: break


class TestIntegrationModel(unittest.TestCase):
    def setUp(self) -> None:
        self.device = "cuda:0"

    def test_nt_with_probiotic(self):
        # test_models.TestIntegrationModel.test_nt_with_probiotic

        from src.models.dna_transformer.dna_model import SampleTransForClassifier
        from src.dataloaders.datasets.probiotics_dataset import ProbioticIntegrationDataset

        batch_size = 2
        pretrained_model_name_or_path = "/home/share/huadjyin/home/s_sukui/02_data/01_model/NT_space/models/50M_multi_species_v2/"
        dest_path = "/home/share/huadjyin/home/s_sukui/02_data/07_genomics_data/Probiotics/integrations/nt_lora"

        model = SampleTransForClassifier(pretrained_model_name_or_path, device=self.device)
        print(model)

        dataset = ProbioticIntegrationDataset(
            dest_path=dest_path,
            dataset_name="RCtrlB_GPB",
            split="predict_pkls"
        )

        train_loader = DataLoader(
            dataset=dataset,
            batch_size=batch_size,
            collate_fn=dataset.data_collator,
        )
        self.train_model(train_loader, model, device=self.device)

    @staticmethod
    def train_model(train_loader, model, device=None):
        for i, sample in enumerate(train_loader):
            print(f'#############{i}###################################')
            inputs_embeds, batch_label, attention_mask = sample["inputs_embeds"], sample["labels"], sample[
                "attention_mask"]
            print('Batch input_ids shape: ', inputs_embeds.shape)
            output = model(
                inputs_embeds=inputs_embeds.to(device),
                labels=batch_label.to(device),
                attention_mask=attention_mask.to(device),
                return_dict=True
            )
            logist = output.logits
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

import logging
import os
import sys

sys.path.insert(0, "/home/share/huadjyin/home/s_sukui/03_project/01_GeneLLM/genomicsLLM")

from transformers import TrainingArguments, Trainer, DataCollatorWithPadding
from omegaconf import DictConfig, OmegaConf
import hydra

from src.dataloaders.datasets.gue_dataset import GueDataset
from src.models.nucleotide_transformer import NTLoraForClassifier
from src.models.hyenadna import HyenaLoraForClassifier
from src import utils
from src.utils.train import print_config, process_config

logger = logging.getLogger(__name__)


def train(config: DictConfig):
    model = HyenaLoraForClassifier(
        pretrained_model_name_or_path=config.model.model_name_or_path,
        num_classes=config.model.num_classes,
    )
    print(model)
    for name, param in model.named_parameters():
        if param.requires_grad:
            print(f"optimizer param: {name}: {param.shape}")

    # Load the tokenizer and dataset
    tokenizer = model.embedding.get_tokenizer
    train_dataset = GueDataset(
        dest_path=config.dataset.train_data_file,
        tokenizer=tokenizer,
        dataset_name=config.dataset.data_name,
        split="train",
    )
    eval_dataset = GueDataset(
        dest_path=config.dataset.test_data_file,
        tokenizer=tokenizer,
        dataset_name=config.dataset.data_name,
        split="test",
    )

    # Set up training arguments
    training_args = TrainingArguments(
        output_dir=config.wandb.save_dir,
        logging_dir=config.wandb.save_dir,
        run_name=config.wandb.name,
        label_names=["labels"],
        report_to=["wandb"],
        overwrite_output_dir=True,
        remove_unused_columns=False,
        do_train=True,
        do_eval=True,
        save_total_limit=2,
        load_best_model_at_end=True,
        **config.train,
    )

    # Set up Trainer
    data_collator = DataCollatorWithPadding(tokenizer)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        compute_metrics=utils.util.compute_metrics,
        data_collator=data_collator,
    )

    # Train model
    trainer.train()
    print(trainer)


@hydra.main(config_path="../configs", config_name="config.yaml")
def main(config: OmegaConf):
    # Process config:
    # - register evaluation resolver
    # - filter out keys used only for interpolation
    # - optional hooks, including disabling python warnings or debug friendly configuration

    # Pretty print config using Rich library
    config.wandb.name = f"{config.wandb.name}_{os.path.basename(config.model.model_name_or_path)}"
    config.wandb.save_dir = os.path.join(config.wandb.save_dir, config.wandb.name)
    os.makedirs(config.wandb.save_dir, exist_ok=True)
    config = process_config(config)
    print_config(config, resolve=True)
    if config.wandb:
        os.environ["WANDB_PROJECT"] = config.wandb.project
        os.environ["WANDB_MODE"] = config.wandb.mode
        os.environ["WANDB_RUN_GROUP"] = config.wandb.group
        os.environ["WANDB_JOB_TYPE"] = config.wandb.job_type
        os.environ["WANDB_DIR"] = os.path.join(config.wandb.save_dir)
    train(config)


if __name__ == '__main__':
    main()

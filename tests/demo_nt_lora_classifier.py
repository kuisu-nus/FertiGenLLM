import argparse
import logging
import os
import sys

from transformers import TrainingArguments, Trainer
from omegaconf import DictConfig, OmegaConf
import hydra

sys.path.insert(0, "/home/share/huadjyin/home/s_sukui/03_project/01_GeneLLM/genomicsLLM")

from src.dataloaders.datasets.gue_dataset import GueDataset
from src.utils import train
from src.trainer import EvoClassifierTrainer
from src.models.nucleotide_transformer import NTLoraForClassifier

logger = logging.getLogger(__name__)


def register_parameters():
    parser = argparse.ArgumentParser(description='Protein Sequence Amino Acids Annotation Framework')
    parser.add_argument('--train_data_file', type=str, required=True, help='the path of input dataset')
    parser.add_argument('--test_data_file', type=str, required=True, help='the path of input dataset')
    parser.add_argument('--data_name', type=str, default="H3", required=True, help='the name of task dataset')
    parser.add_argument('--output_home', type=str, required=True, help='the path of output')
    parser.add_argument('--model_name_or_path', type=str, required=True, help='pretrianed pLM model path or name')
    parser.add_argument('--seed', type=int, default=42, help='random seed')
    parser.add_argument('--batch_size', type=int, default=2, help='batch size')
    parser.add_argument('--num_classes', type=int, required=True, help='the number of categories')

    parser.add_argument('--epoch', type=int, default=100)
    parser.add_argument('--learning_rate', type=float, default=5e-5)
    parser.add_argument('--loss_weight', type=float, default=1.)
    parser.add_argument('--patience', type=int, default=1)
    parser.add_argument('--k', type=int, default=16, help='Gradient accumulation parameters')
    parser.add_argument('--lr_decay_step', type=int, default=2, help='Period of learning rate decay')
    parser.add_argument('--lr_decay_gamma', type=float, default=0.99,
                        help='Multiplicative factor of learning rate decay')
    parser.add_argument('--reuse', action='store_true')
    parser.add_argument('--mode', default='best',
                        help='whether to load the optimal model, effective when reuse is true')
    parser.add_argument('--is_trainable', action='store_true',
                        help='Whether the LoRA adapter should be trainable or not.')
    parser.add_argument('--is_valid', action='store_true',
                        help='Whether to verify model performance')

    parser.add_argument('--user_name', type=str, default='sukui', help='wandb register parameter')
    parser.add_argument('--project', type=str, default='evoTune', help='wandb project name')
    parser.add_argument('--group', type=str, default='genomic_benchmark', help='wandb group')
    parser.add_argument('--task', type=str, default='LoraLinearHead', help='wandb name for current task')

    return parser.parse_args()


def train(config: OmegaConf):
    # Process config
    # - register evaluation resolver
    print_config(config, resolve=True)

    args = register_parameters()
    logger.info(f"args:\n{args}")
    if args.is_valid:
        os.environ["WANDB_MODE"] = "offline"

    model = NTLoraForClassifier(
        args.model_name_or_path,
        args.num_classes,
    )
    for name, param in model.named_parameters():
        if param.requires_grad:
            print(f"optimizer param: {name}: {param.shape}")
    print(model)
    print('got model')

    # Load the tokenizer
    tokenizer = model.embedding.get_tokenizer
    train_dataset = GueDataset(
        dest_path=args.train_data_file,
        tokenizer=tokenizer,
        dataset_name=args.data_name,
        split="train",
    )
    test_dataset = GueDataset(
        dest_path=args.test_data_file,
        tokenizer=tokenizer,
        dataset_name=args.data_name,
        split="test",
    )
    task_name = f"{args.data_name}_{os.path.basename(args.model_name_or_path)}_{args.task}"
    output_dir = os.path.join(args.output_home, task_name)
    logger.info(f"output_dir:{output_dir}")
    args_promoter = TrainingArguments(
        output_dir=output_dir,
        remove_unused_columns=False,
        evaluation_strategy="steps",
        save_strategy="steps",
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.k,
        per_device_eval_batch_size=64,
        num_train_epochs=2,
        logging_steps=100,
        load_best_model_at_end=True,  # Keep the best model according to the evaluation
        # metric_for_best_model="mcc_score",
        label_names=["labels"],
        dataloader_drop_last=True,
        max_steps=10000,
    )

    trainer = Trainer(
        model,
        args_promoter,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics_mcc
    )

    train_results = trainer.train()
    print(train_results)


@hydra.main(config_path="../configs", config_name="config.yaml")
def main(config: OmegaConf):
    # Process config:
    # - register evaluation resolver
    # - filter out keys used only for interpolation
    # - optional hooks, including disabling python warnings or debug friendly configuration

    # Pretty print config using Rich library
    train.print_config(config, resolve=True)

    # train(config)


if __name__ == '__main__':
    main()

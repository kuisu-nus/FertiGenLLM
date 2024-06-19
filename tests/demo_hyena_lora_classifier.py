import argparse
import logging
import os
import sys

sys.path.insert(0, "/home/share/huadjyin/home/s_sukui/03_project/01_GeneLLM/genomicsLLM")

from src.models.hyenadna import HyenaLoraForClassifier
from src.trainers.ft_trainer import FTClassifierTrainer


def register_parameters():
    parser = argparse.ArgumentParser(description='Protein Sequence Amino Acids Annotation Framework')
    parser.add_argument('--train_data_file', type=str, required=True, help='the path of input dataset')
    parser.add_argument('--test_data_file', type=str, required=True, help='the path of input dataset')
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


def worker():
    # os.environ["WANDB_MODE"] = "offline"

    args = register_parameters()
    logging.info(f"args:\n{args}")
    if args.is_valid:
        os.environ["WANDB_MODE"] = "offline"

    # initialize trainer class
    trainer = FTClassifierTrainer(output_home=args.output_home, k=args.k)
    model = HyenaLoraForClassifier(
        pretrained_model_name_or_path=args.model_name_or_path,
        num_classes=2,
        hidden_size=None
    )

    # register dataset
    trainer.register_dataset(
        data_files=args.train_data_file,
        mode='train',
        dataset_type='class',
        batch_size=args.batch_size,
        tokenizer=model.embedding.get_tokenizer
    )

    trainer.register_dataset(
        data_files=args.test_data_file,
        mode='test',
        dataset_type='class',
        batch_size=args.batch_size,
        is_valid=args.is_valid,
    )

    trainer.register_model(
        model=model,
        reuse=args.reuse,
        is_trainable=args.is_trainable,
        learning_rate=args.learning_rate,
        mode=args.mode,
        lr_decay_step=args.lr_decay_step,
        lr_decay_gamma=args.lr_decay_gamma
    )

    if not args.is_valid:
        # trainer.print_trainable_parameters()
        trainer.train(**vars(args))
    else:
        trainer.valid_model_performance()


if __name__ == '__main__':
    worker()

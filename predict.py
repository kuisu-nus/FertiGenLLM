import os
import sys
from datetime import datetime

import pandas as pd
import torch
import tqdm

sys.path.insert(0, "/home/share/huadjyin/home/s_sukui/03_project/01_GeneLLM/genomicsLLM")

from transformers.trainer_utils import get_last_checkpoint
from transformers import TrainingArguments, Trainer, DataCollatorWithPadding, set_seed
from omegaconf import DictConfig, OmegaConf
import hydra

from src.utils import registry
from src import utils
from src.utils.train import print_config, process_config
from src.self_logger import logger


def predict(config: DictConfig):
    model = utils.config.instantiate(registry.model, config.model)
    logger.info(model)
    for name, param in model.named_parameters():
        if param.requires_grad:
            logger.info(f"optimizer param: {name}: {param.shape}")

    # Load the tokenizer and dataset
    dataset = utils.config.instantiate(registry.dataset, config.dataset, partial=True)
    tokenizer = model.embedding.get_tokenizer
    train_dataset, test_dataset, val_dataset = None, None, None

    # Set up training arguments
    training_args = TrainingArguments(
        output_dir=config.wandb.save_dir,
        logging_dir=config.wandb.save_dir,
        run_name=config.wandb.name,
        label_names=["labels"],
        report_to=["wandb"],
        remove_unused_columns=False,
        save_total_limit=2,
        load_best_model_at_end=True,
        **config.train,
    )

    # Detecting last checkpoint
    last_checkpoint = None
    if os.path.isdir(config.wandb.save_dir) and config.train.do_train and not config.train.overwrite_output_dir:
        last_checkpoint = get_last_checkpoint(config.wandb.save_dir)
        if last_checkpoint is None and len(os.listdir(config.wandb.save_dir)) > 0:
            raise ValueError(
                f"Output directory ({config.wandb.save_dir}) already exists and is not empty. "
                "Use --overwrite_output_dir to overcome."
            )
        elif last_checkpoint is not None and config.wandb.resume_from_checkpoint is None:
            logger.info(
                f"Checkpoint detected, resuming training at {last_checkpoint}. To avoid this behavior, change "
                "the `--output_dir` or add `--overwrite_output_dir` to train from scratch."
            )
    set_seed(config.train.seed)

    # Set up Trainer
    data_collator = DataCollatorWithPadding(tokenizer)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset if config.train.do_train else None,
        eval_dataset=val_dataset if config.train.do_eval else None,
        compute_metrics=utils.util.compute_metrics,
        data_collator=data_collator,
    )

    # Train model
    checkpoint = None
    if config.train.resume_from_checkpoint is not None:
        checkpoint = config.train.resume_from_checkpoint
    elif last_checkpoint is not None:
        checkpoint = last_checkpoint

    if checkpoint is not None:
        trainer._load_from_checkpoint(checkpoint)

    # Prediction
    if config.dataset.test_split == "*" and config.train.do_predict:
        test_dataset_path = os.path.join(config.dataset.dest_path, config.dataset.dataset_name)
        assert os.path.exists(test_dataset_path), f"test dataset not found: {test_dataset_path}"
        logger.info(f"start predict from: {test_dataset_path}")
        metrics = {
            "test_name": [],
            "test_accuracy_score": [],
            "test_f1_score": [],
            "test_loss": [],
            "test_mcc_score": [],
            "test_precision_score": [],
            "test_recall_score": [],
            "test_runtime": [],
            "test_samples_per_second": [],
            "test_steps_per_second": [],
        }
        for test_split in tqdm.tqdm(os.listdir(test_dataset_path)):
            if ".txt" not in test_split:
                logger.info(f"skip non-txt file: {test_split}")
                continue

            test_split = test_split.split(".txt")[0]
            metrics["test_name"].append(test_split)
            test_dataset = dataset(
                tokenizer=tokenizer,
                split=test_split,
            )
            predictions = trainer.predict(test_dataset)
            probability = torch.nn.functional.softmax(torch.tensor(predictions.predictions), dim=-1).numpy()
            trainer.log_metrics("predict", predictions.metrics)
            trainer.save_metrics("predict", predictions.metrics)
            for key, value in predictions.metrics.items():
                if key in metrics.keys():
                    metrics[key].append(value)

            # save to csv
            test_result = {
                "labels": predictions.label_ids,
                "predict_0": predictions.predictions[:, 0],
                "predict_1": predictions.predictions[:, 1],
                "predict_value": predictions.predictions.max(-1),
                "predicts": predictions.predictions.argmax(-1),
                "prob_1": probability[:, 0],
                "prob_2": probability[:, 1],
                "prob_value": probability.max(-1),
            }
            df_test_result = pd.DataFrame(test_result)
            save_csv_dir = os.path.join(trainer.args.output_dir, f"predict_result_{test_split}.csv")
            df_test_result.to_csv(
                save_csv_dir,
                index=False
            )
            logger.info(f"save result: {save_csv_dir}")

        df_metrics = pd.DataFrame(metrics)
        df_metrics.to_csv(os.path.join(trainer.args.output_dir, "predict_result_metrics.csv"), index=False)

    elif config.dataset.test_split is not None and config.train.do_predict:
        test_dataset = dataset(
            tokenizer=tokenizer,
            split=config.dataset.test_split,
        )
        predictions = trainer.predict(test_dataset)
        # normalization
        probability = torch.nn.functional.softmax(torch.tensor(predictions.predictions), dim=-1).numpy()
        trainer.log_metrics("predict", predictions.metrics)
        trainer.save_metrics("predict", predictions.metrics)

        # save to csv
        test_result = {
            "labels": predictions.label_ids,
            "predict_0": predictions.predictions[:, 0],
            "predict_1": predictions.predictions[:, 1],
            "predict_value": predictions.predictions.max(-1),
            "predicts": predictions.predictions.argmax(-1),
            "prob_1": probability[:, 0],
            "prob_2": probability[:, 1],
            "prob_value": probability.max(-1),
        }
        df_test_result = pd.DataFrame(test_result)
        save_csv_dir = os.path.join(trainer.args.output_dir, f"predict_result_{config.dataset.test_split}.csv")
        df_test_result.to_csv(
            save_csv_dir,
            index=False
        )
        logger.info(f"save result: {save_csv_dir}")

    logger.info("Finished!")


@hydra.main(config_path="configs", config_name="config.yaml", version_base=None)
def main(config: OmegaConf):
    # Process config:
    # - register evaluation resolver
    # - filter out keys used only for interpolation
    # - optional hooks, including disabling python warnings or debug friendly configuration

    # Pretty print config using Rich library
    # NOTE: Timestamp cannot be added, because distributed training will result in inconsistent paths saved by each node
    config.wandb.save_dir = os.path.join(config.wandb.save_dir, config.wandb.name)
    config.wandb.save_dir = os.path.join(config.wandb.save_dir)
    os.makedirs(config.wandb.save_dir, exist_ok=True)
    config = process_config(config)
    print_config(config, resolve=True, save_dir=config.wandb.save_dir)
    if config.wandb:
        os.environ["WANDB_PROJECT"] = config.wandb.project
    os.environ["WANDB_MODE"] = config.wandb.mode
    os.environ["WANDB_RUN_GROUP"] = config.wandb.group
    os.environ["WANDB_JOB_TYPE"] = config.wandb.job_type
    os.environ["WANDB_DIR"] = os.path.join(config.wandb.save_dir)
    os.environ["WANDB_TAGS"] = ",".join(config.wandb.tags)
    predict(config)


if __name__ == '__main__':
    main()

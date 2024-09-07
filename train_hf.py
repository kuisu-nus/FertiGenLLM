import os
import sys

import torch
import pandas as pd
from peft import LoraConfig, get_peft_model, load_peft_weights, get_peft_config

from src.utils.util import print_trainable_parameters

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import hydra
from omegaconf import DictConfig, OmegaConf
from transformers.trainer_utils import get_last_checkpoint
from transformers import TrainingArguments, Trainer, DataCollatorWithPadding, set_seed, \
    AutoModelForSequenceClassification, AutoTokenizer
from transformers.models.esm import EsmForSequenceClassification
from peft.peft_model import PeftModelForSequenceClassification,PeftModelForTokenClassification

from src import utils
from src.utils import registry
from src.utils.train import print_config, process_config
from src.self_logger import logger, init_logger


def train(config: DictConfig = None):
    pretrained_model_name_or_path = "/home/share/huadjyin/home/yinpeng/ljl/NT_space/models/50M_multi_species_v2"
    model, loading_info = AutoModelForSequenceClassification.from_pretrained(
        pretrained_model_name_or_path,
        trust_remote_code=True,
        ignore_mismatched_sizes=True,
        output_loading_info=True
    )
    # missing_keys:current model, unexpected_keys:pretrain weight, mismatched_keys, error_msgs

    lora_config = LoraConfig(
        target_modules=["query"],
        init_lora_weights=False,
        peft_type="LORA",
        modules_to_save=["classifier"]
    )
    # TODO modules_to_save: 指定base model中需要进行参数更新的层。
    model = PeftModelForSequenceClassification(model, lora_config)

    # peft_weight = "/home/share/huadjyin/home/s_sukui/03_project/01_GeneLLM/genomicsLLM/outputs/debugs/H3_classifier_NTLoraForClassifier/checkpoint-300/"
    # peft_w = load_peft_weights(peft_weight)
    # model = get_peft_model(model, lora_config)
    # model.load_adapter()
    # model.print_trainable_parameters()
    # for name, params in model.named_parameters():
    #     if name.replace("base_model.model","") in loading_info["missing_keys"]:
    #         if params.requires_grad == False:
    #             params.requires_grad = True

    tokenizer = AutoTokenizer.from_pretrained(
        pretrained_model_name_or_path,
        trust_remote_code=True
    )
    set_seed(config.train.seed)
    # model = utils.config.instantiate(registry.model, config.model)
    logger.info(model)

    for name, param in model.named_parameters():
        if param.requires_grad:
            logger.info(f"optimizer param: {name}: {param.shape}")

    # Load the tokenizer and dataset
    dataset = utils.config.instantiate(registry.dataset, config.dataset, partial=True)
    train_dataset, test_dataset, eval_dataset = None, None, None
    data_collator = DataCollatorWithPadding(tokenizer)
    if config.dataset.train_split is not None:
        train_dataset = dataset(
            tokenizer=tokenizer,
            split=config.dataset.train_split,
        )
        data_collator = train_dataset.data_collator
    if config.dataset.test_split is not None:
        test_dataset = dataset(
            tokenizer=tokenizer,
            split=config.dataset.test_split,
        )
        data_collator = test_dataset.data_collator
    if config.dataset.val_split is not None:
        eval_dataset = dataset(
            tokenizer=tokenizer,
            split=config.dataset.val_split,
        )
        data_collator = eval_dataset.data_collator

    # Set up training arguments
    training_args = TrainingArguments(
        label_names=["labels"],
        report_to=["wandb"],
        remove_unused_columns=False,
        save_total_limit=2,
        load_best_model_at_end=True,
        **config.train,
    )

    # Detecting last checkpoint
    last_checkpoint = None
    if os.path.isdir(config.train.output_dir) and config.train.do_train and not config.train.overwrite_output_dir:
        last_checkpoint = get_last_checkpoint(config.train.output_dir)
        if last_checkpoint is None and len(os.listdir(config.train.output_dir)) > 1:  # exclude logs file
            logger.warning(
                f"Output directory ({config.train.output_dir}) already exists and is not empty. "
                "Use --overwrite_output_dir to overcome."
            )
        elif last_checkpoint is not None and config.train.resume_from_checkpoint is None:
            logger.info(
                f"Checkpoint detected, resuming training at {last_checkpoint}. To avoid this behavior, change "
                "the `--output_dir` or add `--overwrite_output_dir` to train from scratch."
            )

    # Set up Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset if config.train.do_train else None,
        eval_dataset=eval_dataset if config.train.do_eval else None,
        compute_metrics=utils.util.compute_metrics,
        data_collator=data_collator,
    )

    if config.train.overwrite_output_dir:
        # save init model
        logger.info("save init model in {}".format(os.path.join(trainer.args.output_dir, "checkpoint-0")))
        trainer.save_model(output_dir=os.path.join(trainer.args.output_dir, "checkpoint-0"))

    # Train model
    checkpoint = None
    if config.train.resume_from_checkpoint is not None:
        checkpoint = config.train.resume_from_checkpoint
    elif last_checkpoint is not None:
        checkpoint = last_checkpoint

    if train_dataset is not None and config.train.do_train:
        logger.info("start train...")
        logger.info(f"checkpoint from to train: {checkpoint}")
        if os.path.exists(config.wandb.output_dir):
            with open(os.path.join(config.wandb.output_dir, "train_config_tree.txt"), "w") as fp:
                fp.write(OmegaConf.to_yaml(config, resolve=True))

        train_result = trainer.train(resume_from_checkpoint=checkpoint)
        logger.info(train_result)
        trainer.save_model()


        trainer.log_metrics("train", train_result.metrics)
        trainer.save_metrics("train", train_result.metrics)
        trainer.save_state()
    else:
        logger.info(f"stipe train stage and load ckpt from: {checkpoint}")
        if checkpoint is not None:
            trainer._load_from_checkpoint(checkpoint)

    # Evaluation
    if eval_dataset is not None and config.train.do_eval:
        logger.info("start evaluation...")
        metrics = trainer.evaluate(eval_dataset=eval_dataset)
        trainer.log_metrics("eval", metrics)
        trainer.save_metrics("eval", metrics)
        logger.info("eval result: \n{}".format(metrics))

    # Prediction
    if test_dataset is not None and config.train.do_predict:
        logger.info("start predict...")
        prediction_output = trainer.predict(test_dataset)
        if isinstance(prediction_output.predictions, tuple):
            # output tuple with SequenceClassifierOutput
            predictions, embedding = prediction_output.predictions
        else:
            predictions, embedding = prediction_output.predictions, None

        probability = torch.nn.functional.softmax(torch.tensor(predictions), dim=-1).numpy()

        # save to csv
        test_result = {
            "labels": prediction_output.label_ids,
            "predict_0": predictions[:, 0],
            "predict_1": predictions[:, 1],
            "predicts": predictions.argmax(-1),
            "predict_value": predictions.max(-1),
            "prob_0": probability[:, 0],
            "prob_1": probability[:, 1],
            "prob_value": probability.max(-1),
        }
        df_test_result = pd.DataFrame(test_result)
        df_test_result.to_csv(
            os.path.join(trainer.args.output_dir, f"test_result_{config.dataset.test_split}.csv"),
            index=False
        )

    logger.info("Finished!")


@hydra.main(config_path="configs", config_name="config.yaml", version_base=None)
def main(config: OmegaConf):
    # Process config:
    # - register evaluation resolver
    # - filter out keys used only for interpolation
    # - optional hooks, including disabling python warnings or debug friendly configuration

    # Pretty print config using Rich library
    # NOTE: Timestamp cannot be added, because distributed training will result in inconsistent paths saved by each node

    os.makedirs(config.wandb.output_dir, exist_ok=True)
    os.makedirs(config.wandb.logging_dir, exist_ok=True)
    config = process_config(config)
    init_logger(svr_name="genomicsLLM_Train", log_path=config.wandb.logging_dir)
    print_config(config, resolve=True, save_dir=config.wandb.logging_dir, prefix="train")
    logger.info("start training...")
    if config.wandb:
        os.environ["WANDB_PROJECT"] = config.wandb.project
    os.environ["WANDB_MODE"] = config.wandb.mode
    os.environ["WANDB_RUN_GROUP"] = config.wandb.group
    os.environ["WANDB_JOB_TYPE"] = config.wandb.job_type
    os.environ["WANDB_DIR"] = os.path.join(config.wandb.logging_dir)
    os.environ["WANDB_TAGS"] = ",".join(config.wandb.tags)
    train(config)


if __name__ == '__main__':
    main()

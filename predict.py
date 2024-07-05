import os
import pickle
import sys

root_path = os.path.abspath(os.path.join(os.path.dirname(__file__)))
sys.path.insert(0, root_path)

import torch
import tqdm
import hydra
import pandas as pd
from omegaconf import DictConfig, OmegaConf
from sklearn.metrics import confusion_matrix
from transformers.trainer_utils import get_last_checkpoint
from transformers import TrainingArguments, Trainer, DataCollatorWithPadding, set_seed

from src import utils
from src.utils import registry
from src.utils.train import print_config, process_config
from src.self_logger import logger, init_logger



def predict(config: DictConfig):
    set_seed(config.train.seed)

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
        label_names=["labels"],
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
            raise ValueError(
                f"Output directory ({config.wandb.output_dir}) already exists and is not empty. "
                "Use --overwrite_output_dir to overcome."
            )
        elif last_checkpoint is not None and config.train.resume_from_checkpoint is None:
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
    if config.dataset.test_split is not None and config.train.do_predict:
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
            "test_confusion_matrix": [],
        }
        if config.dataset.test_split == "*":
            test_splits = os.listdir(test_dataset_path)
            test_splits = [name.split(".txt")[0] for name in test_splits if ".txt" in name]
        else:
            test_splits = config.dataset.test_split.split(",")
        logger.info(f"predict data nums: {len(test_splits)}, which including: {test_splits}")

        pickles_dir=os.path.join(config.train.output_dir, "pickles")
        os.makedirs(pickles_dir,exist_ok = True)

        # TODO: 将输出结果保存为pkl文件，按照每个样本/数据集维度进行保存【sample_name, seqs_name:[],seqs_labels:[], model_predict:{seq_predict:[],seq_embeddings:[]}】 @王楚遥负责实现，并给出最终的接口
        for test_split in tqdm.tqdm(test_splits, desc=f"predict sample"):
            local_pickle_dir=os.path.join(pickles_dir,f'{test_split}.pkl')

            metrics["test_name"].append(test_split)
            test_dataset = dataset(
                tokenizer=tokenizer,
                split=test_split,
            )

            prediction_output = trainer.predict(test_dataset)
            if isinstance(prediction_output.predictions, tuple):
                # output tuple with SequenceClassifierOutput
                predictions, embedding = prediction_output.predictions
                # save embedding to pkl
                # embedding_dir = os.path.join(config.train.output_dir, "pkls")
                # if not os.path.exists(embedding_dir):
                #     os.makedirs(embedding_dir)
                # embedding_pkl_path = os.path.join(embedding_dir, f"{test_split}.pkl")
                # with open(embedding_pkl_path, "wb") as f:
                #     embedding_pkl_dict = {}
                #     for path, embedding, labels, predicts in zip(test_dataset.sequences, embedding,
                #                                                  prediction_output.label_ids,
                #                                                  predictions.argmax(-1)):
                #         seq_name = os.path.basename(path).replace(".pkl", "")
                #         embedding_pkl_dict[seq_name] = {"path": path, "label": labels, "predicts": predicts,
                #                                         "embedding": embedding}
                #     pickle.dump(embedding_pkl_dict, f)
                #     del embedding_pkl_dict
            else:
                predictions, embedding = prediction_output.predictions, None

            probability = torch.nn.functional.softmax(torch.tensor(predictions), dim=-1).numpy()
            trainer.log_metrics("predict", prediction_output.metrics)
            trainer.save_metrics("predict", prediction_output.metrics)

            # get confusion matrix
            confu_matrix = confusion_matrix(prediction_output.label_ids, predictions.argmax(-1))
            confu_matrix_str = ""
            _x_idx, _y_idx = confu_matrix.shape
            for x in range(_x_idx):
                for y in range(_y_idx):
                    confu_matrix_str += f"{x}_{y}: {confu_matrix[x][y]:<2}; "
            metrics["test_confusion_matrix"] = confu_matrix_str
            for key, value in prediction_output.metrics.items():
                if key in metrics.keys():
                    metrics[key].append(value)

            #TODO prediction_output.label_ids是同样的值，是否存一个就可以 （sample_label）;原始输出predict_0，predict_1是否需要(直接存predictions？)？

            result_pickle = {
                "sample_name": test_split,
                "seqs_name": test_dataset.sequences,
                "seqs_labels": prediction_output.label_ids,
                "model_predict":{
                    "embedding":embedding,
                    "predict_0": predictions[:, 0],
                    "predict_1": predictions[:, 1],
                    "predicts": predictions.argmax(-1),
                    "prob": probability[:, 1],
                }
            }
            with open(local_pickle_dir, "wb") as f:
                pickle.dump(result_pickle, f)

            logger.info(f"save result: {local_pickle_dir}")
            # save to csv
            # test_result = {
            #     "path": test_split,
            #     "labels": prediction_output.label_ids,
            #     "predict_0": predictions[:, 0],
            #     "predict_1": predictions[:, 1],
            #     "predict_value": predictions.max(-1),
            #     "predicts": predictions.argmax(-1),
            #     "prob_0": probability[:, 0],
            #     "prob_1": probability[:, 1],
            #     "prob_value": probability.max(-1),
            # }
            # df_test_result = pd.DataFrame(test_result)
            # save_csv_dir = os.path.join(trainer.args.output_dir, f"predict_result_{test_split}.csv")
            # df_test_result.to_csv(
            #     save_csv_dir,
            #     index=False
            # )



        df_metrics = pd.DataFrame(metrics)
        _save_path = os.path.join(trainer.args.output_dir, f"all_predict_result_{config.dataset.dataset_name}.csv")
        df_metrics.to_csv(_save_path, index=False)

    else:
        logger.info(f"not valid data split name: {config.dataset.test_split}")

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
    print_config(config, resolve=True, save_dir=config.wandb.logging_dir)
    init_logger(svr_name="genomicsLLM_Train", log_path=config.wandb.logging_dir)

    if config.wandb:
        os.environ["WANDB_PROJECT"] = config.wandb.project
    os.environ["WANDB_MODE"] = config.wandb.mode
    os.environ["WANDB_RUN_GROUP"] = config.wandb.group
    os.environ["WANDB_JOB_TYPE"] = config.wandb.job_type
    os.environ["WANDB_DIR"] = os.path.join(config.wandb.logging_dir)
    os.environ["WANDB_TAGS"] = ",".join(config.wandb.tags)
    predict(config)
# def dbug():
#     import pydevd_pycharm
#     pydevd_pycharm.settrace('localhost', port = 20154, stdoutToServer = True, stderrToServer = True)


if __name__ == '__main__':
    # dbug()
    main()

import json
import os
import sys

root_path = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, root_path)

import hydra
import joblib
import pandas as pd
from omegaconf import OmegaConf, DictConfig
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader
from transformers import set_seed

from src.self_logger import logger, init_logger
from src.utils.train import process_config, print_config
from src.machine_learning.datasets import ProbioticDataset
from src.machine_learning.model import MLClassModel, MLTrainer


def train(config: DictConfig):
    set_seed(config.train.seed)

    data_config = config.dataset
    train_dataset, test_dataset, eval_dataset = None, None, None
    if config.dataset.train_split is not None:
        train_path = os.path.join(data_config.dest_path, data_config.dataset_name, data_config.train_split)
        assert os.path.exists(train_path), f"train path: {train_path} not exists"
        train_dataset = ProbioticDataset(train_path,**data_config)
    if config.dataset.val_split is not None:
        eval_path = os.path.join(data_config.dest_path, data_config.dataset_name, data_config.val_split)
        assert os.path.exists(eval_path), f"val path: {eval_path} not exists"
        eval_dataset = ProbioticDataset(eval_path,**data_config)
    if config.dataset.test_split is not None:
        test_path = os.path.join(data_config.dest_path, data_config.dataset_name, data_config.test_split)
        assert os.path.exists(test_path), f"test path: {test_path} not exists"
        test_dataset = ProbioticDataset(test_path,return_name=True,**data_config)

    if config.train.overwrite_output_dir:
        if os.path.exists(config.train.output_dir):
            os.system(f"rm -rf {config.train.output_dir}")

    model = MLClassModel(**config.model)
    trainer = MLTrainer(
        model=model,
        train_dataset=train_dataset if config.train.do_train else None,
        eval_dataset=eval_dataset if config.train.do_eval else None,
        overwrite_output_dir=config.train.overwrite_output_dir,
        output_dir=config.train.output_dir,
        logging_dir=config.train.logging_dir,
        resume_from_checkpoint=config.train.resume_from_checkpoint,
    )

    if train_dataset is not None and config.train.do_train:
        logger.info("start training ...")
        train_result = trainer.train()
        logger.info(f"train result: \n{json.dumps(train_result, indent=4, ensure_ascii=False)}")
        model_path = os.path.join(config.train.output_dir, "model.pkl")
        joblib.dump(trainer.model.model, model_path)
    else:
        if os.path.exists(os.path.join(config.train.output_dir, "model.pkl")):
            trainer.model.model = joblib.load(os.path.join(config.train.output_dir, "model.pkl"))

    if eval_dataset is not None and config.train.do_eval:
        logger.info("start eval ...")
        eval_result = trainer.eval(eval_dataset)
        logger.info(f"eval result: \n{json.dumps(eval_result, indent=4, ensure_ascii=False)}")

    if test_dataset is not None and config.train.do_predict:
        logger.info("start predict ...")
        test_loader = DataLoader(test_dataset, batch_size=len(test_dataset))
        test_features, test_labels,test_names = next(iter(test_loader))
        test_predicts,test_r= trainer.predict(test_features,test_labels)
        confus_matrix = confusion_matrix(test_labels, test_predicts)
        logger.info(f"test confusion matrix: \n{str(confus_matrix)} \n {str(test_r)}")
        pd.DataFrame({'name':test_names,
                      'predict_proba':trainer.predict_proba(test_features)}).sort_index().to_csv(os.path.join(config.train.output_dir, "result.csv"))


@hydra.main(config_path=os.path.join(root_path, "configs/ml_config"), config_name="ml_config.yaml", version_base=None)
def main(config: OmegaConf):
    os.makedirs(config.wandb.output_dir, exist_ok=True)
    os.makedirs(config.wandb.logging_dir, exist_ok=True)
    init_logger(svr_name="ML_Integration", log_path=config.wandb.logging_dir)

    config = process_config(config)
    print_config(config, resolve=True, save_dir=config.wandb.logging_dir)

    train(config)


if __name__ == '__main__':
    main()

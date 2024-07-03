import os
import sys

import hydra
from omegaconf import OmegaConf, DictConfig
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader

root_path = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
print(root_path)
sys.path.insert(0, root_path)

from src.self_logger import logger, init_logger
from src.utils.train import process_config, print_config
from src.machine_learning.datasets import ProbioticDataset
from src.machine_learning.model import MLClassModel, MLTrainer


def train(config: DictConfig):
    data_config = config.dataset
    train_dataset, test_dataset, eval_dataset = None, None, None
    if config.dataset.train_split is not None:
        train_path = os.path.join(data_config.dest_path, data_config.dataset_name, data_config.train_split)
        assert os.path.exists(train_path), f"train path: {train_path} not exists"
        train_dataset = ProbioticDataset(train_path)
    if config.dataset.val_split is not None:
        eval_path = os.path.join(data_config.dest_path, data_config.dataset_name, data_config.train_split)
        assert os.path.exists(eval_path), f"train path: {eval_path} not exists"
        eval_dataset = ProbioticDataset(eval_path)
    if config.dataset.test_split is not None:
        test_path = os.path.join(data_config.dest_path, data_config.dataset_name, data_config.test_split)
        assert os.path.exists(test_path), f"test path: {test_path} not exists"
        test_dataset = ProbioticDataset(test_path)

    model = MLClassModel(**config.model)
    trainer = MLTrainer(
        model=model,
        train_dataset=train_dataset if config.train.do_train else None,
        eval_dataset=eval_dataset if config.train.do_eval else None,
    )
    trainer.train()

    if train_dataset is not None and config.train.do_train:
        train_result = trainer.train()
        logger.info(f"train result: \n" + "\n".join([f"{k}: {v}" for k, v in train_result.items()]) + "\n")

    if eval_dataset is not None and config.train.do_eval:
        eval_result = trainer.eval(eval_dataset)
        logger.info(f"eval result: \n" + "\n".join([f"{k}: {v}" for k, v in eval_result.items()]) + "\n")

    if test_dataset is not None and config.train.do_predict:
        test_loader = DataLoader(test_dataset, batch_size=len(test_dataset))
        test_features, test_labels = next(iter(test_loader))
        test_predicts = trainer.predict(test_features)
        confus_matrix = confusion_matrix(test_labels, test_predicts)
        logger.info("test confusion matrix: \n" + str(confus_matrix))


@hydra.main(config_path=os.path.join(root_path, "src/machine_learning"), config_name="ml_config.yaml",
            version_base=None)
def main(config: OmegaConf):
    os.makedirs(config.train.output_dir, exist_ok=True)
    os.makedirs(config.train.logging_dir, exist_ok=True)
    init_logger(svr_name="ml", log_path=config.train.logging_dir)

    config = process_config(config)
    print_config(config, resolve=True, save_dir=config.train.logging_dir)

    train(config)


if __name__ == '__main__':
    main()

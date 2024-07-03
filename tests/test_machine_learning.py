import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


class TestModel(unittest.TestCase):
    def setUp(self) -> None:
        self.device = "cuda:3"

    def test_ml_model(self):
        # test_machine_learning.TestModel.test_ml_model
        import torch
        from torch.utils.data import DataLoader
        from sklearn.metrics import confusion_matrix

        from src.machine_learning.model import MLClassModel
        from src.machine_learning.datasets import BreastCancerDataset

        dataset = BreastCancerDataset()
        train_data, eval_data, test_data = torch.utils.data.random_split(dataset, [0.8, 0.1, 0.1])
        train_loader = DataLoader(train_data, batch_size=len(train_data), shuffle=True)
        eval_loader = DataLoader(train_data, batch_size=len(eval_data), shuffle=True)
        test_loader = DataLoader(test_data, batch_size=len(test_data), shuffle=False)

        model = MLClassModel(model_name="RandomForestClassifier", param_grid=None)
        train_input_features, train_labels = next(iter(train_loader))
        result = model.fit(train_input_features, train_labels)
        print("train result: \n" + "\n".join([f"{k}: {v}" for k, v in result.items()]) + "\n")

        eval_input_features, eval_labels = next(iter(eval_loader))
        result = model.eval(eval_input_features, eval_labels)
        print("eval result: \n" + "\n".join([f"{k}: {v}" for k, v in result.items()]) + "\n")

        test_input_features, test_labels = next(iter(test_loader))
        test_predicts = model.predict(test_input_features)
        confus_matrix = confusion_matrix(test_labels, test_predicts)
        print("test confusion matrix: \n" + str(confus_matrix))

    def test_ml_trainer(self):
        # test_machine_learning.TestModel.test_ml_trainer
        import torch
        from torch.utils.data import DataLoader
        from sklearn.metrics import confusion_matrix

        from src.machine_learning.model import MLTrainer
        from src.machine_learning.model import MLClassModel
        from src.machine_learning.datasets import BreastCancerDataset

        dataset = BreastCancerDataset()
        train_data, eval_data, test_data = torch.utils.data.random_split(dataset, [0.8, 0.1, 0.1])

        model = MLClassModel(model_name="RandomForestClassifier", param_grid=None)
        trainer = MLTrainer(model=model, train_dataset=train_data, eval_dataset=eval_data)
        train_result = trainer.train()
        print(f"train result: {train_result}")

        eval_result = trainer.eval()
        print(f"eval result: {eval_result}")

        test_loader = DataLoader(test_data, batch_size=len(test_data))
        test_features, test_labels = next(iter(test_loader))
        test_predicts = trainer.predict(test_features)
        confus_matrix = confusion_matrix(test_labels, test_predicts)
        print("test confusion matrix: \n" + str(confus_matrix))


class TestData(unittest.TestCase):
    def setUp(self) -> None:
        self.device = "cuda:3"

    def test_breast_cancer(self):
        # test_machine_learning.TestData.test_breast_cancer
        from torch.utils.data import DataLoader

        from src.machine_learning.datasets import BreastCancerDataset

        dataset = BreastCancerDataset()
        data = DataLoader(dataset, batch_size=32, shuffle=True)

        for input_features, labels in data:
            print(input_features.shape, labels.shape)

    def test_probiotic_cancer(self):
        # test_machine_learning.TestData.test_probiotic_cancer
        from torch.utils.data import DataLoader

        from src.machine_learning.datasets import ProbioticDataset

        path = "/home/share/huadjyin/home/s_sukui/liner/liner/202407021359/EVO/test_predict_EvoLoraForClassifier.csv"
        dataset = ProbioticDataset(
            path=path,
        )
        data = DataLoader(dataset, batch_size=32, shuffle=True)

        for input_features, labels in data:
            print(input_features.shape, labels.shape)

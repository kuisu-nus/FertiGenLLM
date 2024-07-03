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

        from src.machine_learning.model import MLModel
        from src.machine_learning.datasets import BreastCancerDataset

        dataset = BreastCancerDataset()
        train_size = int(0.8 * len(dataset))
        test_size = len(dataset) - train_size
        train_data, test_data = torch.utils.data.random_split(dataset, [train_size, test_size])
        train_loader = DataLoader(train_data, batch_size=len(train_data), shuffle=True)
        test_loader = DataLoader(test_data, batch_size=len(test_data), shuffle=True)

        model = MLModel(model_name="elasticnet")
        input_features, labels = next(iter(train_loader))
        result = model.fit(input_features, labels)
        print("train result: ", result)

        test_input_features, test_labels = next(iter(test_loader))
        test_result = model.predict(test_input_features)
        print("test_result: ", test_result)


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

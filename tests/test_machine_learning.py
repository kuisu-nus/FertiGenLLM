import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


class TestModel(unittest.TestCase):
    def setUp(self) -> None:
        self.device = "cuda:3"

    def test_ml_model(self):
        # test_machine_learning.TestModel.test_ml_model
        from torch.utils.data import DataLoader
        from sklearn.metrics import confusion_matrix

        from src.machine_learning import MLClassModel,ProbioticDataset

        train_dataset = ProbioticDataset(
            data_path = "/home/share/huadjyin/home/s_sukui/liner/data/ml/202407081659/train_classifier_NTLoraForClassifier.pkl",
            feature_function = 'bin', n_bins = 100, strategy = 'quantile', select_function = 'median')
        test_dataset = ProbioticDataset(
            data_path = "/home/share/huadjyin/home/s_sukui/liner/data/ml/202407081659/test_classifier_NTLoraForClassifier.pkl",
            feature_function = 'bin', n_bins = 100, strategy = 'quantile', select_function = 'median')
        val_dataset = ProbioticDataset(
            data_path = "/home/share/huadjyin/home/s_sukui/liner/data/ml/202407081659/val_classifier_NTLoraForClassifier.pkl",
            feature_function = 'bin', n_bins = 100, strategy = 'quantile', select_function = 'median')

        train_loader = DataLoader(train_dataset, batch_size = len(train_dataset), shuffle = True)
        eval_loader = DataLoader(test_dataset, batch_size = len(test_dataset), shuffle = True)
        test_loader = DataLoader(val_dataset, batch_size = len(val_dataset), shuffle = False)

        model = MLClassModel(model_name = "RandomForestClassifier", param_grid = None)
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
        from torch.utils.data import DataLoader
        from sklearn.metrics import confusion_matrix

        from src.machine_learning import MLTrainer, MLClassModel,ProbioticDataset

        train_dataset = ProbioticDataset(
            data_path = "/home/share/huadjyin/home/s_sukui/liner/data/ml/202407081659/train_classifier_NTLoraForClassifier.pkl",
            feature_function = 'bin', n_bins = 100, strategy = 'quantile', select_function = 'mean')
        test_dataset = ProbioticDataset(
            data_path = "/home/share/huadjyin/home/s_sukui/liner/data/ml/202407081659/test_classifier_NTLoraForClassifier.pkl",
            feature_function = 'bin', n_bins = 100, strategy = 'quantile', select_function = 'mean')
        val_dataset = ProbioticDataset(
            data_path = "/home/share/huadjyin/home/s_sukui/liner/data/ml/202407081659/val_classifier_NTLoraForClassifier.pkl",
            feature_function = 'bin', n_bins = 100, strategy = 'quantile', select_function = 'mean')


        model = MLClassModel(model_name = "RandomForestClassifier", param_grid = None)
        trainer = MLTrainer(model = model, train_dataset = train_dataset, eval_dataset = val_dataset)
        train_result = trainer.train()
        print(f"train result: {train_result}")

        eval_result = trainer.eval()
        print(f"eval result: {eval_result}")

        test_loader = DataLoader(test_dataset, batch_size = len(test_dataset))
        test_features, test_labels = next(iter(test_loader))
        test_predicts = trainer.predict(test_features)
        confus_matrix = confusion_matrix(test_labels, test_predicts)
        print("test confusion matrix: \n" + str(confus_matrix))


class TestData(unittest.TestCase):
    def setUp(self) -> None:
        self.device = "cuda:3"

    def test_probiotic_dataset(self):
        from torch.utils.data import DataLoader

        from src.machine_learning import ProbioticDataset

        dataset = ProbioticDataset(
            data_path = "/home/share/huadjyin/home/s_sukui/liner/data/ml/202407081659/train_classifier_NTLoraForClassifier.pkl",
            feature_function = 'bin', n_bins = 100, strategy = 'quantile', select_function = 'median')
        data = DataLoader(dataset, batch_size = 32, shuffle = True)

        for input_features, labels in data:
            print(input_features.shape, labels.shape)


class TestWorkFlow(unittest.TestCase):
    """
    使用BreastCancerDataset测试工作流的正确性,在使用Random Forest时，公开acc约为0.965
    from https://www.kaggle.com/code/adrielnaranjo/breast-cancer-classification-with-random-forest and https://blog.csdn.net/m0_60177079/article/details/126414339
    """
    from src.machine_learning import BaseDataset

    class BreastCancerDataset(BaseDataset):
        def __init__(self):
            super().__init__(data_path = None)

        def _read_data(self):
            from sklearn.datasets import load_breast_cancer
            self.datas, self.labels = load_breast_cancer(return_X_y = True)

    def setUp(self) -> None:
        self.device = "cuda:3"

    def test_ml_workflow(self):
        import torch
        from torch.utils.data import DataLoader
        from sklearn.metrics import confusion_matrix, classification_report
        from src.machine_learning import MLTrainer,MLClassModel

        dataset = self.BreastCancerDataset()
        train_data, eval_data, test_data = torch.utils.data.random_split(dataset, [0.8, 0.1, 0.1])

        model = MLClassModel(model_name = "RandomForestClassifier", param_grid = None)

        trainer = MLTrainer(model = model, train_dataset = train_data, eval_dataset = eval_data, seed = 42)
        train_result = trainer.train()
        print(f"{train_result=}")

        eval_result = trainer.eval()
        print(f"{eval_result=}")

        test_loader = DataLoader(test_data, batch_size = len(test_data))
        test_features, test_labels = next(iter(test_loader))
        test_predicts = trainer.predict(test_features)
        print(f"{test_predicts=}")
        confus_matrix = confusion_matrix(test_labels, test_predicts)
        print("test confusion matrix: \n" + str(confus_matrix))
        print(classification_report(test_labels, test_predicts))

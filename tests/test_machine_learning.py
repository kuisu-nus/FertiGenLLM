import unittest


class TestModel(unittest.TestCase):
    def setUp(self) -> None:
        self.device = "cuda:3"

    def test_sklearn(self):
        from src.machine_learning import LogisticRegression

        # TODO 关于机器学习模型的单元测试，王楚遥负责实现
        moddel = LogisticRegression()
        print(moddel)

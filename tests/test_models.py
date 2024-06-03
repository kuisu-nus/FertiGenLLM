import unittest


class TestModel(unittest.TestCase):
    def test_cuda(self):
        import torch
        print("cuda is ", torch.cuda.is_available())

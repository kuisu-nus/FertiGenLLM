import sys
import unittest

sys.path.insert(0, "../")


class TestModel(unittest.TestCase):
    def test_cuda(self):
        import torch
        print("cuda is ", torch.cuda.is_available())

    def test_evo(self):
        from src.models.evo import EvoEmbedding
        from stripedhyena.tokenizer import CharLevelTokenizer
        from src.dataloaders.utils import prepare_batch

        device = "cuda:0"
        model = EvoEmbedding(model_name="evo-1-8k-base", device=device)
        print(model)
        tokenizer = CharLevelTokenizer(512)

        sequences = ['AGCT', 'ACC']
        input_ids, seq_lengths = prepare_batch(
            sequences,
            tokenizer,
            prepend_bos=False,
            device=device,
        )
        logits, _ = model(input_ids)
        print('Batch logits: ', logits)
        print('Batch shape (batch, length, vocab): ', logits.shape)

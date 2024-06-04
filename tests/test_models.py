import sys
import os
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


class TestModel(unittest.TestCase):
    def test_cuda(self):
        import torch
        print("cuda is ", torch.cuda.is_available())

    def test_evo_embed(self):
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
        output = model(input_ids)
        logist = output.last_hidden_state
        print('Batch logist: ', logist)
        print('Batch shape (batch, length, vocab): ', logist.shape)
        print('Batch embedding shape (batch, length, embedding_dim): ', output.hidden_states.shape)

    def test_evo_class(self):
        from src.models.evo import EvoForClassifier
        from stripedhyena.tokenizer import CharLevelTokenizer
        from src.dataloaders.utils import prepare_batch

        device = "cuda:0"
        model = EvoForClassifier(model_name="evo-1-8k-base", device=device, num_classes=2)
        print(model)
        tokenizer = CharLevelTokenizer(512)

        sequences = ['AGCT', 'ACC']
        input_ids, seq_lengths = prepare_batch(
            sequences,
            tokenizer,
            prepend_bos=False,
            device=device,
        )
        output = model(input_ids)
        logist = output.last_hidden_state
        print('Batch logist: ', logist)
        print('Batch shape (batch, length, vocab): ', logist.shape)
        print('Batch embedding shape (batch, length, embedding_dim): ', output.hidden_states.shape)

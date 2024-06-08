from typing import Union, List

from stripedhyena.tokenizer import CharLevelTokenizer
from transformers import PreTrainedTokenizerBase, BatchEncoding
from transformers.tokenization_utils_base import TextInput, PreTokenizedInput


class EvoCharLevelTokenizer(CharLevelTokenizer, PreTrainedTokenizerBase):

    def __init__(self, vocab_size, name: str = "EvoCharLevelTokenizer"):
        super(EvoCharLevelTokenizer, self).__init__(vocab_size=vocab_size)
        self.name = name

    def __call__(self,
                 text: Union[TextInput, PreTokenizedInput, List[TextInput], List[PreTokenizedInput]] = None,
                 **kwargs
                 ):
        data = {"input_ids": self.tokenize(text=text)}
        data["attention_mask"] = [1] * len(data["input_ids"])
        data["token_type_ids"] = [0] * len(data["input_ids"])
        return BatchEncoding(data)

    def tokenize_batch(self, text_batch: Union[List[str], str]):
        if isinstance(text_batch, list):
            max_seq_length = max([len(s) for s in text_batch])
            input_ids = []
            for seq in text_batch:
                padding = [self.pad_id] * (max_seq_length - len(seq))
                input_ids.append(self.tokenize(seq) + padding)
            return input_ids
        else:
            return self.tokenize(text_batch)

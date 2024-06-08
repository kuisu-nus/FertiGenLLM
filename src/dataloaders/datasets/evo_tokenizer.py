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
        return self.tokenize_batch(text, **kwargs)

    def tokenize_batch(self, text_batch: Union[List[str], str], **kwargs):
        if isinstance(text_batch, list):
            max_seq_length = max([len(s) for s in text_batch])
            input_ids = []
            attention_mask = []
            token_type_ids = []
            for seq in text_batch:
                padding = [self.pad_id] * (max_seq_length - len(seq))
                mask = [1] * len(seq) + [0] * len(padding)
                attention_mask.append(mask)
                token_type_id = [0] * max_seq_length
                token_type_ids.append(token_type_id)
                input_id = self.tokenize(seq) + padding
                input_ids.append(input_id)
            data = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "token_type_ids": token_type_ids
            }
            return BatchEncoding(data)
        else:
            data = {"input_ids": [self.tokenize(text=text_batch)]}
            data["attention_mask"] = [[1] * len(data["input_ids"])]
            data["token_type_ids"] = [[0] * len(data["input_ids"])]
            return BatchEncoding(data)

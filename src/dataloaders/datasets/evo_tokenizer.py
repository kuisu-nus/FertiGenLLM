from typing import Union, List

from stripedhyena.tokenizer import CharLevelTokenizer
from transformers import PreTrainedTokenizerBase, BatchEncoding
from transformers.tokenization_utils_base import TextInput, PreTokenizedInput


class EvoCharLevelTokenizer(CharLevelTokenizer, PreTrainedTokenizerBase):

    def __init__(self, vocab_size, name: str = "CharLevelTokenizer"):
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

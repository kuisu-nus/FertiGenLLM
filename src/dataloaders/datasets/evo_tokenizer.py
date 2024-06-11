from typing import Union, List, Optional

import numpy as np
from stripedhyena.tokenizer import CharLevelTokenizer
from transformers import PreTrainedTokenizerBase, BatchEncoding
from transformers.tokenization_utils_base import TextInput, PreTokenizedInput
from transformers.utils import PaddingStrategy


class EvoCharLevelTokenizer(CharLevelTokenizer, PreTrainedTokenizerBase):

    def __init__(self, vocab_size, name: str = "EvoCharLevelTokenizer", pad_token="N"):
        super(EvoCharLevelTokenizer, self).__init__(vocab_size=vocab_size)
        self.name = name
        self.pad_token = pad_token

    def __call__(self,
                 text: Union[TextInput, PreTokenizedInput, List[TextInput], List[PreTokenizedInput]] = None,
                 **kwargs
                 ):
        return self.batch_encode_plus(text, **kwargs)

    def _batch_encode_plus(
            self,
            batch_text_or_text_pairs: Union[List[str], str],
            padding: PaddingStrategy = PaddingStrategy.DO_NOT_PAD,
            max_length: Optional[int] = None,
            pad_to_multiple_of: Optional[int] = None,
            return_attention_mask: Optional[bool] = None,
            return_tensors: Optional[str] = None,
            **kwargs
    ):
        if isinstance(batch_text_or_text_pairs, list):
            max_seq_length = max([len(s) for s in batch_text_or_text_pairs])
            input_ids = []
            attention_mask = []
            token_type_ids = []
            for seq in batch_text_or_text_pairs:
                padding_list = [self.pad_id] * (max_seq_length - len(seq))
                mask = [1] * len(seq) + [0] * len(padding_list)
                attention_mask.append(mask)
                token_type_id = [0] * max_seq_length
                token_type_ids.append(token_type_id)
                input_id = self.tokenize(seq) + padding_list
                input_ids.append(input_id)
            encoded_inputs = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "token_type_ids": token_type_ids
            }
        else:
            encoded_inputs = {"input_ids": [self.tokenize(text=batch_text_or_text_pairs)]}
            encoded_inputs["attention_mask"] = [[1] * len(encoded_inputs["input_ids"])]
            encoded_inputs["token_type_ids"] = [[0] * len(encoded_inputs["input_ids"])]

        # Convert padding_strategy in PaddingStrategy
        padding_strategy, _, max_length, _ = self._get_padding_truncation_strategies(
            padding=padding, max_length=max_length
        )

        required_input = encoded_inputs[self.model_input_names[0]]
        if required_input and not isinstance(required_input[0], (list, tuple)):
            encoded_inputs = self._pad(
                encoded_inputs,
                max_length=max_length,
                padding_strategy=padding_strategy,
                pad_to_multiple_of=pad_to_multiple_of,
                return_attention_mask=return_attention_mask,
            )
            return BatchEncoding(encoded_inputs, tensor_type=return_tensors)

        batch_size = len(required_input)
        assert all(
            len(v) == batch_size for v in encoded_inputs.values()
        ), "Some items in the output dictionary have a different batch size than others."

        if padding_strategy == PaddingStrategy.LONGEST:
            max_length = max(len(inputs) for inputs in required_input)
            padding_strategy = PaddingStrategy.MAX_LENGTH

        batch_outputs = {}
        for i in range(batch_size):
            inputs = {k: v[i] for k, v in encoded_inputs.items()}
            outputs = self._pad(
                inputs,
                max_length=max_length,
                padding_strategy=padding_strategy,
                pad_to_multiple_of=pad_to_multiple_of,
                return_attention_mask=return_attention_mask,
            )

            for key, value in outputs.items():
                if key not in batch_outputs:
                    batch_outputs[key] = []
                batch_outputs[key].append(value)

        return BatchEncoding(batch_outputs, tensor_type=return_tensors)

    def convert_tokens_to_ids(self, tokens: Union[str, List[str]]) -> Union[int, List[int]]:
        """
        Converts a token string (or a sequence of tokens) in a single integer id (or a sequence of ids), using the
        vocabulary.

        Args:
            tokens (`str` or `List[str]`): One or several token(s) to convert to token id(s).

        Returns:
            `int` or `List[int]`: The token id or list of token ids.
        """
        if tokens is None:
            return None

        if isinstance(tokens, str):
            return self._convert_token_to_id(tokens)

        ids = []
        for token in tokens:
            ids.append(self._convert_token_to_id(token))
        return ids

    def _convert_token_to_id(self, token):
        return np.fromstring(token, dtype=np.uint8)

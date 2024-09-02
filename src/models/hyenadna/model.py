import json
import os
import re
import subprocess
from typing import Optional

import torch
from peft import LoraConfig
from transformers import PreTrainedModel, AutoModelForSequenceClassification, AutoTokenizer, PretrainedConfig
from transformers.modeling_outputs import BaseModelOutputWithPastAndCrossAttentions

from src.self_logger import logger
from ..base_model import BaseEmbedding, BaseLoraForClassifier, BaseForClassifier
from .standalone_hyenadna import HyenaDNAModel


def inject_substring(orig_str):
    """Hack to handle matching keys between models trained with and without
    gradient checkpointing."""

    # modify for mixer keys
    pattern = r"\.mixer"
    injection = ".mixer.layer"

    modified_string = re.sub(pattern, injection, orig_str)

    # modify for mlp keys
    pattern = r"\.mlp"
    injection = ".mlp.layer"

    modified_string = re.sub(pattern, injection, modified_string)

    return modified_string


def load_weights(scratch_dict, pretrained_dict, checkpointing=False):
    """Loads pretrained (backbone only) weights into the scratch state dict."""

    # loop thru state dict of scratch
    # find the corresponding weights in the loaded model, and set it

    # need to do some state dict "surgery"
    for key, value in scratch_dict.items():
        if 'backbone' in key:
            # the state dicts differ by one prefix, '.model', so we add that
            key_loaded = 'model.' + key
            # breakpoint()
            # need to add an extra ".layer" in key
            if checkpointing:
                key_loaded = inject_substring(key_loaded)
            try:
                scratch_dict[key] = pretrained_dict[key_loaded]
            except:
                raise Exception('key mismatch in the state dicts!')

    # scratch_dict has been updated
    return scratch_dict


class HyenaDNAPreTrainedModel(PreTrainedModel):
    """
    An abstract class to handle weights initialization and a simple interface for downloading and loading pretrained
    models.
    """
    base_model_prefix = "hyenadna"

    def __init__(self, config):
        pass

    def forward(self, input_ids, **kwargs):
        return self.model(input_ids, **kwargs)

    @classmethod
    def from_pretrained(cls,
                        pretrained_model_name_or_path,
                        download=False,
                        config=None,
                        device='cpu',
                        use_head=False,
                        n_classes=2,
                        ):
        # first check if it is a local path
        if os.path.isdir(pretrained_model_name_or_path) and download == False:
            if config is None:
                config = json.load(open(os.path.join(pretrained_model_name_or_path, 'config.json')))
        else:
            path, model_name = os.path.split(pretrained_model_name_or_path)
            hf_url = f'https://huggingface.co/LongSafari/{model_name}'

            subprocess.run(f'rm -rf {pretrained_model_name_or_path}', shell=True)
            command = f'mkdir -p {path} && cd {path} && git lfs install && git clone {hf_url}'
            subprocess.run(command, shell=True)

            if config is None:
                config = json.load(open(os.path.join(pretrained_model_name_or_path, 'config.json')))

        scratch_model = HyenaDNAModel(**config, use_head=use_head, n_classes=n_classes)  # the new model format
        loaded_ckpt = torch.load(
            os.path.join(pretrained_model_name_or_path, 'weights.ckpt'),
            map_location=torch.device(device)
        )

        # need to load weights slightly different if using gradient checkpointing
        if config.get("checkpoint_mixer", False):
            checkpointing = config["checkpoint_mixer"] == True or config["checkpoint_mixer"] == True
        else:
            checkpointing = False

        # grab state dict from both and load weights
        state_dict = load_weights(scratch_model.state_dict(), loaded_ckpt['state_dict'], checkpointing=checkpointing)

        # scratch model has now been updated
        scratch_model.load_state_dict(state_dict)
        print(f"Loaded pretrained weights from: {pretrained_model_name_or_path}")
        return scratch_model


class HyenaDNAEmbedding(BaseEmbedding):
    def __init__(self, pretrained_model_name_or_path: str, device: str = None):
        super(HyenaDNAEmbedding, self).__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(pretrained_model_name_or_path, trust_remote_code=True)
        base_model = AutoModelForSequenceClassification.from_pretrained(
            pretrained_model_name_or_path,
            device_map=device,
            trust_remote_code=True
        )
        logger.info(f"load model from: {pretrained_model_name_or_path}")
        self.base_embed = base_model.base_model
        self.classifier = base_model.score
        self.config: PretrainedConfig = base_model.config
        self.dtype = base_model.dtype
        del base_model

    def forward(
            self,
            input_ids: Optional[torch.LongTensor] = None,
            inputs_embeds=None,
            output_hidden_states=None,
            return_dict=None,
            **kwargs
    ) -> BaseModelOutputWithPastAndCrossAttentions:

        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        embedding = self.base_embed(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict
        ).last_hidden_state
        output = self.classifier(embedding)

        return BaseModelOutputWithPastAndCrossAttentions(last_hidden_state=output, hidden_states=embedding)

    @property
    def get_tokenizer(self):
        return self.tokenizer

    @property
    def get_config(self) -> PretrainedConfig:
        return self.config

    @property
    def get_embedding_dim(self, **kwargs):
        return self.config.d_model

    @property
    def get_embedding_dtype(self, **kwargs):
        return self.dtype

    def get_embedding(self, embedding, pooling="cls"):
        if pooling == "cls":
            return embedding[:, 0, :]
        elif pooling == "mean":
            return embedding.mean(dim=1)
        elif pooling == "max":
            return embedding.max(dim=1)
        elif pooling == "last":
            return embedding[:, -1, :]
        elif pooling == "original":
            return embedding
        else:
            raise ValueError(f"Pooling method {pooling} not supported.")


class HyenaLoraForClassifier(BaseLoraForClassifier):
    def __init__(
            self,
            pretrained_model_name_or_path: str,
            device: str = None,
            num_classes: int = 2,
            hidden_size: Optional[int] = 512,
            lora_inference_mode=False,
            lora_r=8,
            lora_alpha=32,
            lora_dropout=0.1,
            pooling: str = "cls",
            freeze_embedding: bool = True,
    ):
        embedding: BaseEmbedding = HyenaDNAEmbedding(pretrained_model_name_or_path, device=device)
        peft_config = LoraConfig(
            inference_mode=lora_inference_mode,
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
        )
        peft_config.target_modules = ["in_proj", "out_proj"]
        super().__init__(
            embedding=embedding,
            lora_config=peft_config,
            device=device,
            num_classes=num_classes,
            hidden_size=hidden_size,
            pooling=pooling,
            freeze_embedding=freeze_embedding,
        )
        del embedding


class HyenaForClassifier(BaseForClassifier):
    def __init__(
            self,
            pretrained_model_name_or_path: str,
            device: str = None,
            num_classes: int = 2,
            hidden_size: Optional[int] = 512,
            pooling: str = "last",
            freeze_embedding: bool = True,
    ):
        embedding: BaseEmbedding = HyenaDNAEmbedding(pretrained_model_name_or_path, device=device)
        super().__init__(
            embedding=embedding,
            device=device,
            num_classes=num_classes,
            hidden_size=hidden_size,
            pooling=pooling,
            freeze_embedding=freeze_embedding,
        )
        del embedding


if __name__ == '__main__':
    backbone_cfg = None
    use_head = False
    n_classes = 2  # not used for embeddings only

    model = HyenaDNAModel(**backbone_cfg, use_head=use_head, n_classes=n_classes)
    print(model)

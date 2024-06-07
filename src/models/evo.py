import logging
import os

import torch
from torch import nn
from peft import LoraConfig, get_peft_model
from transformers import AutoConfig, AutoModelForCausalLM
import yaml

from stripedhyena.utils import dotdict
from stripedhyena.model import StripedHyena
from transformers.modeling_outputs import BaseModelOutputWithNoAttention

from .base_model import BaseEmbedding

MODEL_NAMES = ['evo-1-8k-base', 'evo-1-131k-base']
HF_MODEL_NAME_MAP = {
    'evo-1-8k-base': '/home/share/huadjyin/home/s_sukui/02_data/01_model/evo-1-8k-base',
    'evo-1-131k-base': '/home/share/huadjyin/home/s_sukui/02_data/01_model/evo-1-131k-base',
}


class EvoEmbedding(BaseEmbedding):
    def __init__(self, model_name: str = MODEL_NAMES[0], device: str = None):
        """
        Loads an Evo model checkpoint given a model name.
        If the checkpoint does not exist, we automatically download it from HuggingFace.
        """
        super().__init__()
        self.device = device

        # Check model name.
        if model_name not in MODEL_NAMES:
            raise ValueError(
                f'Invalid model name {model_name}. Should be one of: '
                f'{", ".join(MODEL_NAMES)}.'
            )

        # Assign config path.
        current_work_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
        if model_name == 'evo-1-8k-base':
            config_path = os.path.join(current_work_dir, 'configs/evo-1-8k-base_inference.yml')
        elif model_name == 'evo-1-131k-base':
            config_path = os.path.join(current_work_dir, 'configs/evo-1-131k-base_inference.yml')
        else:
            raise ValueError(
                f'Invalid model name {model_name}. Should be one of: '
                f'{", ".join(MODEL_NAMES)}.'
            )
        logging.info(f"Config path: {config_path}")

        # Load model.
        self.base_model = self.load_checkpoint(
            model_name=model_name,
            config_path=config_path,
            device=self.device
        )
        self.base_embed = self.base_model.unembed.unembed

    def forward(self, x, inference_params_dict=None, padding_mask=None):
        x = self.base_model.embedding_layer.embed(x)
        if inference_params_dict is not None:
            x, inference_params_dict_out = self.base_model.stateful_forward(
                x,
                inference_params_dict=inference_params_dict,
            )
        else:
            x, inference_params_dict_out = self.base_model.stateless_forward(x, padding_mask=padding_mask)
        embedding = self.base_model.norm(x)
        last_hidden_state = self.base_embed(embedding)

        return BaseModelOutputWithNoAttention(last_hidden_state=last_hidden_state, hidden_states=embedding)

    @property
    def get_embedding_dim(self):
        return self.base_model.config.hidden_size

    def get_embedding(self, embedding, pooling="original"):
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

    @staticmethod
    def load_checkpoint(
            model_name: str = MODEL_NAMES[0],
            config_path: str = '/home/share/huadjyin/home/s_sukui/03_project/01_GeneLLM/evo/evo/configs/evo-1-8k-base_inference.yml',
            device: str = None,
            cache_dir: str = "/home/share/huadjyin/home/s_sukui/02_data/01_model/",
            *args, **kwargs
    ):
        """
        Load checkpoint from HuggingFace and place it into SH model.
        """
        assert os.path.exists(config_path), f"Config file not found: {config_path}"
        # Map model name to HuggingFace model name.
        cache_dir = os.path.join(cache_dir, model_name)
        if not os.path.join(cache_dir):
            cache_dir = None
            logging.info(f"Cache directory not found for model {model_name}. Disabling cache.")
        hf_model_name = HF_MODEL_NAME_MAP[model_name]

        # Load model config.
        model_config = AutoConfig.from_pretrained(
            hf_model_name,
            trust_remote_code=True,
            revision='1.1_fix',
            cache_dir=cache_dir
        )
        model_config.use_cache = True

        # Load model.
        model = AutoModelForCausalLM.from_pretrained(
            hf_model_name,
            config=model_config,
            trust_remote_code=True,
            revision='1.1_fix',
            cache_dir=cache_dir

        )

        # Load model state dict & cleanup.
        state_dict = model.backbone.state_dict()
        del model
        del model_config

        # Load SH config.
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        global_config = dotdict(config, Loader=yaml.FullLoader)

        # Load SH Model.
        model = StripedHyena(global_config)
        model.load_state_dict(state_dict, strict=True)
        model.to_bfloat16_except_poles_residues()
        if device is not None:
            model = model.to(device)

        return model


class EvoForClassifier(nn.Module):

    def __init__(self, model_name: str = MODEL_NAMES[0], device: str = None, num_classes: int = 2):
        super().__init__()
        self.embedding = EvoEmbedding(model_name=model_name, device=device)
        # NOTE: Freeze the embedding layer.
        for name, params in self.embedding.named_parameters():
            params.requires_grad = False
        self.classifier = nn.Linear(self.embedding.get_embedding_dim, num_classes, dtype=torch.bfloat16,
                                    device=device)

    def forward(self, x, inference_params_dict=None, padding_mask=None):
        x = self.embedding(x, inference_params_dict=inference_params_dict, padding_mask=padding_mask)
        embedding = self.embedding.get_embedding(x.hidden_states, pooling="mean")
        output = self.classifier(embedding)

        return BaseModelOutputWithNoAttention(last_hidden_state=output, hidden_states=embedding)


class EvoLoraForClassifier(nn.Module):
    def __init__(
            self,
            model_name: str = MODEL_NAMES[0],
            device: str = None,
            num_classes: int = 2,
            hidden_size: int = 512,
            lora_inference_mode=False,
            lora_r=8,
            lora_alpha=32,
            lora_dropout=0.1,
    ):
        super().__init__()
        self.embedding = EvoEmbedding(model_name=model_name, device=device)
        peft_config = LoraConfig(
            inference_mode=lora_inference_mode,
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
        )
        peft_config.target_modules = ["Wqkv", "out_proj", "projections"]
        self.lora_embedding = get_peft_model(self.embedding, peft_config)
        self.classifier = nn.Sequential(
            nn.Linear(self.embedding.get_embedding_dim, hidden_size, dtype=torch.bfloat16, device=device),
            nn.ReLU(),
            nn.Linear(hidden_size, num_classes, dtype=torch.bfloat16, device=device),
            nn.ReLU(),
        )

    def forward(self, x, inference_params_dict=None, padding_mask=None):
        x = self.lora_embedding(x, inference_params_dict=inference_params_dict, padding_mask=padding_mask)
        embedding = self.embedding.get_embedding(x.hidden_states, pooling="mean")
        output = self.classifier(embedding)

        return BaseModelOutputWithNoAttention(last_hidden_state=output, hidden_states=embedding)


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)

    model = EvoEmbedding()
    print(model)

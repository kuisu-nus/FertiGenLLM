#!/usr/bin/env python
# encoding: utf-8
import copy

import torch
from torch import nn
from transformers import PretrainedConfig

# from .pooling import *
# from .model_common.loss_luca_base import *
from .model_common.loss import create_activate, create_loss_function
from .model_common.modeling_bert import BertPreTrainedModel
from .cross_transformer import LucaTransformer
from .pooling import create_pooler


class LucaBase(BertPreTrainedModel):
    def __init__(self, config, args):
        super(LucaBase, self).__init__(config)
        # seq, matrix, vector, seq+matrix, seq+vector
        self.input_type = args.input_type
        self.output_mode = args.output_mode
        self.num_labels = config.num_labels
        self.fusion_type = args.fusion_type
        self.task_level_type = args.task_level_type
        self.prepend_bos = args.prepend_bos
        self.append_eos = args.append_eos
        self.loss_reduction = args.loss_reduction

        if self.task_level_type not in ["seq_level"]:
            assert self.input_type not in ["vector", "seq_vector"]
            assert self.fusion_type == "add"
        self.seq_encoder, self.seq_pooler, self.matrix_encoder, self.matrix_pooler = None, None, None, None
        self.encoder_type_list = [False, False, False]
        self.input_size_list = [0, 0, 0]
        self.linear_idx = [-1, -1, -1]
        if self.input_type == "seq":
            # seq -> bert -> (pooler) -> fc * -> classifier
            self.input_size_list[0] = config.hidden_size
            config.max_position_embeddings = config.seq_max_length
            self.seq_encoder = LucaTransformer(
                config,
                use_pretrained_embedding=False,
                add_pooling_layer=(args.seq_pooling_type is None or args.seq_pooling_type == "none")
                                  and self.task_level_type in ["seq_level"])
            if self.task_level_type in ["seq_level"]:
                self.seq_pooler = create_pooler(pooler_type="seq", config=config, args=args)
            self.encoder_type_list[0] = True
            self.linear_idx[0] = 0
        elif self.input_type == "matrix":
            # emb matrix -> (encoder) - > (pooler) -> fc * -> classifier
            if args.matrix_encoder:
                matrix_encoder_config = copy.deepcopy(config)
                matrix_encoder_config.no_position_embeddings = True
                matrix_encoder_config.no_token_type_embeddings = True
                matrix_encoder_config.max_position_embeddings = config.matrix_max_length
                if args.matrix_encoder_act:
                    self.matrix_encoder = nn.ModuleList([
                        nn.Linear(config.embedding_input_size, config.hidden_size),
                        create_activate(config.emb_activate_func),
                        # nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps),
                        LucaTransformer(matrix_encoder_config, use_pretrained_embedding=True, add_pooling_layer=False)
                    ])

                else:
                    self.matrix_encoder = nn.ModuleList([
                        LucaTransformer(matrix_encoder_config, use_pretrained_embedding=True, add_pooling_layer=False)
                    ])
                ori_embedding_input_size = config.embedding_input_size
                config.embedding_input_size = config.hidden_size
                if self.task_level_type in ["seq_level"]:
                    self.matrix_pooler = create_pooler(pooler_type="matrix", config=config, args=args)
                self.input_size_list[1] = config.embedding_input_size
                config.embedding_input_size = ori_embedding_input_size
            else:
                self.input_size_list[1] = config.embedding_input_size
                if self.task_level_type in ["seq_level"]:
                    self.matrix_pooler = create_pooler(pooler_type="matrix", config=config, args=args)
            self.encoder_type_list[1] = True
            self.linear_idx[1] = 0
        elif self.input_type == "vector":
            # emb vector -> fc * -> classifier
            self.input_size_list[2] = config.embedding_input_size
            self.encoder_type_list[2] = True
            self.linear_idx[2] = 0
        elif self.input_type == "seq_matrix":
            # seq + matrix
            self.input_size_list[0] = config.hidden_size
            config.max_position_embeddings = config.seq_max_length
            self.seq_encoder = LucaTransformer(config, use_pretrained_embedding=False, add_pooling_layer=(
                                                                                                                 args.seq_pooling_type is None or args.seq_pooling_type == "none") and self.task_level_type in [
                                                                                                             "seq_level"])
            if self.task_level_type in ["seq_level"]:
                self.seq_pooler = create_pooler(pooler_type="seq", config=config, args=args)
            self.encoder_type_list[0] = True
            if args.matrix_encoder:
                matrix_encoder_config = copy.deepcopy(config)
                matrix_encoder_config.no_position_embeddings = True
                matrix_encoder_config.no_token_type_embeddings = True
                matrix_encoder_config.max_position_embeddings = config.matrix_max_length
                if args.matrix_encoder_act:
                    self.matrix_encoder = nn.ModuleList([
                        nn.Linear(config.embedding_input_size, config.hidden_size),
                        create_activate(config.emb_activate_func),
                        # nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps),
                        LucaTransformer(matrix_encoder_config, use_pretrained_embedding=True, add_pooling_layer=False)
                    ])

                else:
                    self.matrix_encoder = nn.ModuleList([
                        LucaTransformer(matrix_encoder_config, use_pretrained_embedding=True, add_pooling_layer=False)
                    ])
                ori_embedding_input_size = config.embedding_input_size
                config.embedding_input_size = config.hidden_size
                if self.task_level_type in ["seq_level"]:
                    self.matrix_pooler = create_pooler(pooler_type="matrix", config=config, args=args)
                self.input_size_list[1] = config.embedding_input_size
                config.embedding_input_size = ori_embedding_input_size
            else:
                self.input_size_list[1] = config.embedding_input_size
                if self.task_level_type in ["seq_level"]:
                    self.matrix_pooler = create_pooler(pooler_type="matrix", config=config, args=args)
            self.encoder_type_list[1] = True
            self.linear_idx[0] = 0
            self.linear_idx[1] = 1
        elif self.input_type == "seq_vector":
            # seq + vector
            self.input_size_list[0] = config.hidden_size
            config.max_position_embeddings = config.seq_max_length
            self.seq_encoder = LucaTransformer(config, use_pretrained_embedding=False, add_pooling_layer=(
                                                                                                                 args.seq_pooling_type is None or args.seq_pooling_type == "none") and self.task_level_type in [
                                                                                                             "seq_level"])
            self.seq_pooler = create_pooler(pooler_type="seq", config=config, args=args)
            self.encoder_type_list[0] = True
            self.input_size_list[2] = config.embedding_input_size
            self.encoder_type_list[2] = True
            self.linear_idx[0] = 0
            self.linear_idx[2] = 1
        else:
            raise Exception("Not support input_type=%s" % self.input_type)
        fc_size_list = [config.seq_fc_size, config.matrix_fc_size, config.vector_fc_size]
        all_linear_list = [None, None, None]
        self.output_size = [0, 0, 0]
        for encoder_idx, encoder_flag in enumerate(self.encoder_type_list):
            if not encoder_flag:
                continue
            fc_size = fc_size_list[encoder_idx]
            input_size = self.input_size_list[encoder_idx]
            if fc_size is not None:
                if isinstance(fc_size, list):
                    fc_size = [int(v) for v in fc_size]
                else:
                    fc_size = [int(fc_size)]
                linear_list = []
                for idx in range(len(fc_size)):
                    linear = nn.Linear(input_size, fc_size[idx])
                    linear_list.append(linear)
                    linear_list.append(create_activate(config.fc_activate_func))
                    input_size = fc_size[idx]
                all_linear_list[encoder_idx] = nn.ModuleList(linear_list)
                self.output_size[encoder_idx] = fc_size[-1]
            else:  # 没有全连接层
                self.linear_idx[encoder_idx] = -1
                self.output_size[encoder_idx] = input_size
        all_linear_list = [linear for linear in all_linear_list if linear is not None]
        if all_linear_list is not None and len(all_linear_list) > 0:
            self.linear = nn.ModuleList(all_linear_list)
        if self.fusion_type == "add":
            output_size = [v for v in self.output_size if v > 0]
            assert len(set(output_size)) == 1
            last_hidden_size = output_size[0]
        else:
            last_hidden_size = sum(self.output_size)

        self.dropout, self.hidden_layer, self.hidden_act, self.classifier, self.output, self.loss_fct = \
            create_loss_function(config,
                                 args,
                                 hidden_size=last_hidden_size,
                                 classifier_size=config.classifier_size,
                                 sigmoid=args.sigmoid,
                                 output_mode=args.output_mode,
                                 num_labels=self.num_labels,
                                 loss_type=args.loss_type,
                                 ignore_index=args.ignore_index,
                                 return_types=["dropout", "hidden_layer", "hidden_act", "classifier", "output", "loss"])
        self.post_init()

    def forward(self,
                input_ids=None,
                position_ids=None,
                token_type_ids=None,
                seq_attention_masks=None,
                vectors=None,
                matrices=None,
                matrix_attention_masks=None,
                labels=None):

        if input_ids is not None and self.seq_encoder is not None:

            seq_outputs = self.seq_encoder(
                input_ids,
                attention_mask=seq_attention_masks,
                token_type_ids=token_type_ids,
                position_ids=position_ids,
                inputs_embeds=None
            )
            # seq_attention_masks特殊位置不为0
            if self.append_eos:
                seq_index = torch.sum(seq_attention_masks, dim=1, keepdim=True) - 1
                seq_attention_masks = seq_attention_masks.scatter(1, seq_index, 0)

            if self.prepend_bos:
                seq_attention_masks[:, 0] = 0

            if self.seq_pooler is not None:
                seq_vector = self.seq_pooler(seq_outputs[0], mask=seq_attention_masks)
            elif self.task_level_type in ["seq_level"]:
                seq_vector = seq_outputs[1]
            else:
                seq_vector = seq_outputs[0]

            seq_linear_idx = self.linear_idx[0]
            if seq_linear_idx != -1:
                for i, layer_module in enumerate(self.linear[seq_linear_idx]):
                    seq_vector = layer_module(seq_vector)

        if vectors is not None:
            vector_vector = vectors
            vector_linear_idx = self.linear_idx[2]
            if vector_linear_idx != -1:
                for i, layer_module in enumerate(self.linear[vector_linear_idx]):
                    vector_vector = layer_module(vector_vector)
        if matrices is not None:
            if self.matrix_encoder is not None:
                for module in self.matrix_encoder[:-1]:
                    matrices = module(matrices)

                matrices_output = self.matrix_encoder[-1](
                    input_ids=None,
                    attention_mask=matrix_attention_masks,
                    token_type_ids=None,
                    position_ids=None,
                    inputs_embeds=matrices
                )
                matrices = matrices_output[0]

            # matrix_attention_masks的特殊位置为0
            if self.matrix_pooler is not None:
                matrix_vector = self.matrix_pooler(matrices, mask=matrix_attention_masks)
            elif self.task_level_type in ["seq_level"]:
                tmp_mask = torch.unsqueeze(matrix_attention_masks, dim=-1)
                matrices = matrices.masked_fill(tmp_mask == 0, 0.0)
                # 均值pooling
                matrix_vector = torch.sum(matrices, dim=1) / (torch.sum(tmp_mask, dim=1) + 1e-12)
            else:
                matrix_vector = matrices
            matrix_linear_idx = self.linear_idx[1]
            if matrix_linear_idx != -1:
                for i, layer_module in enumerate(self.linear[matrix_linear_idx]):
                    matrix_vector = layer_module(matrix_vector)
        if self.input_type == "seq":
            concat_vector = seq_vector
        elif self.input_type == "matrix":
            concat_vector = matrix_vector
        elif self.input_type == "vector":
            concat_vector = vector_vector
        elif self.input_type == "seq_matrix":
            if self.fusion_type == "add":
                concat_vector = torch.add(seq_vector, matrix_vector)
            else:
                concat_vector = torch.cat([seq_vector, matrix_vector], dim=-1)
        elif self.input_type == "seq_vector":
            if self.fusion_type == "add":
                concat_vector = torch.add(seq_vector, vector_vector)
            else:
                concat_vector = torch.cat([seq_vector, vector_vector], dim=-1)
        else:
            raise Exception("Not support input_type=%s" % self.input_type)
        if self.dropout is not None:
            concat_vector = self.dropout(concat_vector)
        if self.hidden_layer is not None:
            concat_vector = self.hidden_layer(concat_vector)
        if self.hidden_act is not None:
            concat_vector = self.hidden_act(concat_vector)
        logits = self.classifier(concat_vector)
        if self.output is not None:
            output = self.output(logits)
        else:
            output = logits
        outputs = [logits, output]

        if labels is not None:
            if self.output_mode in ["regression"]:
                if self.task_level_type not in ["seq_level"] and self.loss_reduction == "meanmean":
                    # logits: N, seq_len, 1
                    # labels: N, seq_len
                    loss = self.loss_fct(logits, labels)
                else:
                    # logits: N * seq_len
                    # labels: N * seq_len
                    loss = self.loss_fct(logits.view(-1), labels.view(-1))
            elif self.output_mode in ["multi_label", "multi-label"]:
                if self.loss_reduction == "meanmean":
                    # logits: N , label_size
                    # labels: N , label_size
                    loss = self.loss_fct(logits, labels.float())
                else:
                    # logits: N , label_size
                    # labels: N , label_size
                    loss = self.loss_fct(logits.view(-1, self.num_labels), labels.view(-1, self.num_labels).float())
            elif self.num_labels <= 2 or self.output_mode in ["binary_class", "binary-class"]:
                if self.task_level_type not in ["seq_level"] and self.loss_reduction == "meanmean":
                    # logits: N ,seq_len, 1
                    # labels: N, seq_len
                    loss = self.loss_fct(logits, labels.float())
                else:
                    # logits: N * seq_len * 1
                    # labels: N * seq_len
                    loss = self.loss_fct(logits.view(-1), labels.view(-1).float())
            elif self.output_mode in ["multi_class", "multi-class"]:
                if self.task_level_type not in ["seq_level"] and self.loss_reduction == "meanmean":
                    # logits: N ,seq_len, label_size
                    # labels: N , seq_len
                    loss = self.loss_fct(logits, labels)
                else:
                    # logits: N * seq_len, label_size
                    # labels: N * seq_len
                    loss = self.loss_fct(logits.view(-1, self.num_labels), labels.view(-1))
            outputs = [loss, *outputs]
        return outputs


class LucaConfig(PretrainedConfig):
    def __init__(self,
                 num_labels: int = 2,
                 vocab_size: int = 39,
                 pad_token_id: int = 0,
                 seq_fc_size: int = 1024,
                 vector_fc_size: int = 1024,
                 matrix_fc_size: int = 1024,
                 loss_reduction="mean",
                 max_position_embeddings: int = 2048,
                 type_vocab_size: int = 2,
                 num_hidden_layers: int = 12,
                 directionality="bidi",
                 initializer_range=0.02,
                 intermediate_size=4096,
                 hidden_act="gelu",
                 hidden_size: int = 1024,
                 num_attention_heads: int = 16,
                 no_token_embeddings: bool = False,
                 no_position_embeddings: bool = False,
                 no_token_type_embeddings: bool = False,
                 fc_activate_func="tanh",
                 classifier_activate_func="tanh",
                 classifier_size=1024,
                 alphabet: str = "gene_prot",
                 token_dropout: bool = True,
                 attention_probs_dropout_prob=0.1,
                 hidden_dropout_prob=0.1,
                 classifier_dropout_prob=0.1,
                 ignore_index=-100,
                 pos_weight=1.0,
                 layer_norm_eps=1e-12,
                 position_embedding_type="absolute",
                 self_atten=True,
                 cross_atten=True,
                 use_luca_layer_norm_v2=True,
                 kernel_size=7,
                 **kwargs):
        super().__init__(pad_token_id=pad_token_id, **kwargs)
        self.num_labels = num_labels
        self.vocab_size = vocab_size
        self.pad_token_id = pad_token_id
        self.seq_fc_size = seq_fc_size
        self.vector_fc_size = vector_fc_size
        self.matrix_fc_size = matrix_fc_size
        self.loss_reduction = loss_reduction
        self.max_position_embeddings = max_position_embeddings
        self.type_vocab_size = type_vocab_size
        self.num_hidden_layers = num_hidden_layers
        self.directionality = directionality
        self.initializer_range = initializer_range
        self.intermediate_size = intermediate_size
        self.hidden_act = hidden_act
        self.hidden_size = hidden_size
        self.num_attention_heads = num_attention_heads
        self.no_token_embeddings = no_token_embeddings
        self.no_position_embeddings = no_position_embeddings
        self.no_token_type_embeddings = no_token_type_embeddings
        self.fc_activate_func = fc_activate_func
        self.classifier_size = classifier_size
        self.alphabet = alphabet
        self.token_dropout = token_dropout
        self.attention_probs_dropout_prob = attention_probs_dropout_prob
        self.hidden_dropout_prob = hidden_dropout_prob
        self.classifier_dropout_prob = classifier_dropout_prob
        self.ignore_index = ignore_index
        self.pos_weight = pos_weight
        self.layer_norm_eps = layer_norm_eps
        self.position_embedding_type = position_embedding_type
        self.classifier_activate_func = classifier_activate_func
        self.self_atten = self_atten
        self.cross_atten = cross_atten
        self.use_luca_layer_norm_v2 = use_luca_layer_norm_v2
        self.kernel_size = kernel_size

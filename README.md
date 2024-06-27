[![python 3.8.19](https://img.shields.io/badge/python-3.8.19-brightgreen)](https://www.python.org/)
[![pytorch 2.0.0](https://img.shields.io/badge/pytorch-2.0.0-red)](https://pytorch.org/get-started/previous-versions/)
[![transformers 4.39.2](https://img.shields.io/badge/transformers-4.39.2-blue)](https://pypi.org/)
[![wandb 0.16.5](https://img.shields.io/badge/wandb-0.16.5-orange)](https://pypi.org/)

# Genomic Universe: Unraveling the Mysteries of All Organisms through a Large Language Model

This repository is designed for developing and deploying language models in genomics. The project structure includes configurations, models, data loaders, trainers, and scripts to support the training and inference of these models. Below is a detailed breakdown of the repository's structure:

## Repository Structure
```markdown
/home/share/huadjyin/home/s_sukui/03_project/01_GeneLLM/genomicsLLM/
├── configs
│   ├── config.yaml
│   ├── dataset
│   │   ├── genomic_benchmark.yaml
│   ├── experiment
│   │   ├── evo_lora_h3_classifier.yaml
│   └── model
│       └── evo_lora_classifier.yaml
├── src
│   ├── dataloaders
│   │   ├── datasets
│   │   └── utils.py
│   ├── __init__.py
│   ├── models
│   │   ├── base_model.py
│   │   ├── evo.py
│   │   ├── hyenadna
│   │   ├── __init__.py
│   │   ├── nucleotide_transformer
│   │   ├── nucleotide_transformer.py
│   ├── trainer.py
│   ├── trainers
│   │   ├── base_trainer.py
│   │   ├── eval_fn.py
│   │   ├── __init__.py
│   │   ├── loss_fn.py
│   ├── utils
│   │   ├── config.py
│   │   ├── __init__.py
│   │   ├── __pycache__
│   │   ├── registry.py
│   │   ├── train.py
│   │   ├── util.py
│   │   └── utils.py
│   └── utils.py
├── tests
│   ├── demo_evo_classifier.py
│   ├── demo_evo_lora_classifier.py
│   ├── demo_hyena_lora_classifier.py
│   ├── demo_nt_lora_classifier.py
│   ├── test_datas.py
│   ├── test_models.py
│   └── train.py
└── train.py
```


## Reference Frame

..........   
project structure reference: [hyena](https://github.com/HazyResearch/hyena-dna)

```markdown
- checkpoints: stores model checkpoint files for saving and restoring models states
- configs: Contains configuration files, including model parameters, training setting, etc
- evals: evaluation scripts and results
- tests: test scripts
- src: source code directory
    - data
    - models
    - trainers
    - utils

```

## Use Cases

**Test**
conda env: /home/share/huadjyin/home/s_sukui/.conda/envs/evo

NOTE: Do not use this environment directly, clone it to your own environment first, and then test it
```shell
conda create -n evo_xxxx --clone /home/share/huadjyin/home/s_sukui/.conda/envs/evo
```

```shell
cd tests
python -m unittest test_models.TestModel.test_cuda
```

**Train Script**

```shell
CUDA_VISIBLE_DEVICES=2 accelerate launch demo_evo_lora_classifier.py \
        --train_data_file '/home/share/huadjyin/home/s_liulin4/datasets/benchmarkData/Genomic_benchmarks' \
        --test_data_file '/home/share/huadjyin/home/s_liulin4/datasets/benchmarkData/Genomic_benchmarks' \
        --output_home '/home/share/huadjyin/home/s_sukui/03_project/01_GeneLLM/genomicsLLM/outputs/LinearHead' \
        --model_name_or_path '/home/share/huadjyin/home/s_sukui/02_data/01_model/evo-1-8k-base' \
        --seed 42 \
        --batch_size 10 \
        --num_classes 2 \
        --epoch 10 \
        --learning_rate 1e-5 \
        --is_trainable \
        --task LinearHead
```

Hyeana Train Script

```shell
CUDA_VISIBLE_DEVICES=2 accelerate launch demo_hyena_lora_classifier.py \
        --train_data_file '/home/share/huadjyin/home/s_liulin4/datasets/benchmarkData/DNABERT_GUE/GUE/EMP' \
        --test_data_file '/home/share/huadjyin/home/s_liulin4/datasets/benchmarkData/DNABERT_GUE/GUE/EMP' \
        --output_home '/home/share/huadjyin/home/s_sukui/03_project/01_GeneLLM/genomicsLLM/outputs/Hyena450kLoraH3' \
        --model_name_or_path '/home/share/huadjyin/home/s_sukui/02_data/01_model/hyenadna/hyenadna-medium-450k-seqlen-hf' \
        --seed 42 \
        --batch_size 2 \
        --num_classes 2 \
        --epoch 10 \
        --learning_rate 1e-5 \
        --is_trainable \
        --task Hyena450kLoraH3
```

Nucleotide Transformer Train Script

```shell
CUDA_VISIBLE_DEVICES=2 accelerate launch demo_nt_lora_classifier.py \
        --train_data_file '/home/share/huadjyin/home/s_liulin4/datasets/benchmarkData/DNABERT_GUE/GUE/EMP' \
        --test_data_file '/home/share/huadjyin/home/s_liulin4/datasets/benchmarkData/DNABERT_GUE/GUE/EMP' \
        --output_home '/home/share/huadjyin/home/s_sukui/03_project/01_GeneLLM/genomicsLLM/outputs/' \
        --model_name_or_path '/home/share/huadjyin/home/yinpeng/ljl/NT_space/models/50M_multi_species_v2' \
        --seed 42 \
        --batch_size 4 \
        --num_classes 2 \
        --epoch 10 \
        --learning_rate 1e-5 \
        --is_trainable \
        --task NT50MLoraH3 \
        --data_name H3
```

**Lora Train Script**

```shell
CUDA_VISIBLE_DEVICES=2 accelerate launch demo_evo_lora_classifier.py \
        --train_data_file '/home/share/huadjyin/home/s_liulin4/datasets/benchmarkData/DNABERT_GUE/GUE/EMP' \
        --test_data_file '/home/share/huadjyin/home/s_liulin4/datasets/benchmarkData/DNABERT_GUE/GUE/EMP' \
        --output_home '/home/share/huadjyin/home/s_sukui/03_project/01_GeneLLM/genomicsLLM/outputs/LoraLinearHeadEMP' \
        --model_name_or_path '/home/share/huadjyin/home/s_sukui/02_data/01_model/evo-1-8k-base' \
        --seed 42 \
        --batch_size 8 \
        --num_classes 2 \
        --epoch 10 \
        --learning_rate 1e-5 \
        --is_trainable \
        --task HyenaLoraLinearHeadEMP
```

**Evaluation Script**

```shell
CUDA_VISIBLE_DEVICES=1 accelerate launch demo_evo_lora_classifier.py \
        --train_data_file '/home/share/huadjyin/home/s_liulin4/datasets/benchmarkData/DNABERT_GUE/GUE/EMP' \
        --test_data_file '/home/share/huadjyin/home/s_liulin4/datasets/benchmarkData/DNABERT_GUE/GUE/EMP' \
        --output_home '/home/share/huadjyin/home/s_sukui/03_project/01_GeneLLM/genomicsLLM/outputs/LoraMeanLinearHeadEMP' \
        --model_name_or_path '/home/share/huadjyin/home/s_sukui/02_data/01_model/hyenadna/hyenadna-tiny-1k-seqlen-hf' \
        --seed 42 \
        --batch_size 8 \
        --num_classes 2 \
        --epoch 10 \
        --learning_rate 1e-8 \
        --mode best \
        --task LoraMeanLinearHeadEMP \
        --is_valid
```

## Train Script based on the Trainer

**DSUB in WUCHAO**

ref: https://github.com/huggingface/transformers/tree/main/examples/pytorch#distributed-training-and-mixed-precision

wuchao dsub ref docs:

1. https://www.yuque.com/foxidelishifu/she4un/wnpywpv9wart7m8t
2. https://h1pgsmujg7.feishu.cn/docx/SP5fdJod5o9Mh4xKMyNcHTw7nmg


**DSUB task account**
1. big pool (25+ nodes): root.project.P24Z10200N0983
2. tmp pool (10 nodes): root.project.P24Z10200N0983_tmp

**多机多卡运行**
1. 运行主节点
```shell
torchrun --nproc_per_node=4 --node_rank=0 --master_addr="127.0.0.1" --master_port=29502 train.py
```
2. 运行工作节点
```shell
torchrun --nproc_per_node=4 --node_rank=1 --master_addr="127.0.0.1" --master_port=29502 train.py
```

```markdown
- `--nproc_per_node`: 每个节点的GPU数量/每个节点的进程数量
- `nnode`: 总节点数量
- `node_rank`: 当前节点的编号，主节点必须为0
- `master_addr`: 主节点的IP地址
- `master_port`: 主节点的端口号
```

**NT Classifier Trainer**

```shell
CUDA_VISIBLE_DEVICES=1 torchrun --nproc_per_node=1 --master_port=29502 train.py \
    dataset.batch_size=16 \
    train.gradient_accumulation_steps=2 \
    model=nt_lora_classifier \
    wandb.mode=online
```

```shell
CUDA_VISIBLE_DEVICES=1 torchrun --nproc_per_node=1 --master_port=29502 train.py \
    dataset.batch_size=16 \
    train.gradient_accumulation_steps=2 \
    model=nt_lora_classifier \
    dataset.train_data_file=/home/share/huadjyin/home/s_sukui/02_data/07_genomics_data/Probiotics \
    dataset.test_data_file=/home/share/huadjyin/home/s_sukui/02_data/07_genomics_data/Probiotics \
    dataset.data_name=GPB \
    wandb.mode=online
```

evo with lora finetune in h3
```shell
torchrun --nproc_per_node=4 --master_port=29502 train.py \
    dataset.batch_size=2 \
    train.gradient_accumulation_steps=8 \
    model=evo_lora_classifier \
    wandb.mode=online \
    train.save_safetensors
```

hyena with lora finetune in h3
```shell
torchrun --nproc_per_node=4 --master_port=29502 train.py \
    dataset.batch_size=16 \
    train.gradient_accumulation_steps=1 \
    model=nt_lora_classifier \
    wandb.mode=online
    train.save_safetensors=false
```

```yaml
defaults:
  - _self_
  - model: hyena_loar_classifier

dataset:
  train_data_file: /home/share/huadjyin/home/s_liulin4/datasets/benchmarkData/DNABERT_GUE/GUE/EMP
  test_data_file: /home/share/huadjyin/home/s_liulin4/datasets/benchmarkData/DNABERT_GUE/GUE/EMP
  data_name: H3
  batch_size: 8
  max_length: 512
train:
  num_train_epochs: 10
  learning_rate: 5e-5
  per_device_train_batch_size: ${dataset.batch_size}
  per_device_eval_batch_size: ${dataset.batch_size}*2
  gradient_accumulation_steps: 8
  logging_steps: 100
  save_steps: 500
  max_steps: -1
  seed: 42
  evaluation_strategy: steps # [steps, epoch, no]
  metric_for_best_model: loss
  save_safetensors: true # hyena not support safetensors
  resume_from_checkpoint: null # path to checkpoint to resume training
model:
  _name_: HyenaLoraForClassifier
  pretrained_model_name_or_path: /home/share/huadjyin/home/s_sukui/02_data/01_model/hyenadna/hyenadna-medium-450k-seqlen-hf
  num_classes: 2
wandb:
  project: evoTune
  group: genomic_benchmark
  job_type: training
  mode: disabled # ['online', 'offline', 'disabled']
  task: classifier
  name: ${dataset.data_name}_${wandb.task}_${model._name_}
  log_model: "all"
  save_dir: "/home/share/huadjyin/home/s_sukui/03_project/01_GeneLLM/genomicsLLM/outputs/"
```

## About Datasets

### Probiotics Dataset
root_dir: /home/share/huadjyin/home/s_kangqiang/Data/Probiotics/Backups_of_processing_data
```markdown
/home/share/huadjyin/home/s_kangqiang/Data/Probiotics/Backups_of_processing_data/
├── Classified_training_data
│   ├── other
│   ├── 促生细菌
│   ├── 其他功能细菌
│   ├── 生防细菌
│   └── 病原细菌信息
├── Classified_training_data_unzipped
│   ├── other_unzipped
│   ├── 促生细菌_unzipped
│   ├── 其他功能细菌_unzipped
│   ├── 生防细菌_unzipped
│   └── 病原细菌信息_unzipped
├── test
│   ├── Cut_test_data
│   │   ├── high
│   │   └── low
│   └── Processed_test_data
│       ├── high
│       └── low
└── train
    ├── Cut_training_data
    │   ├── 700genomics
    │   ├── 促生细菌_unzipped
    │   ├── 生防细菌_unzipped
    │   └── 病原细菌信息_unzipped
    └── Processed_training_data
        ├── 700genomics
        ├── other_unzipped
        ├── 促生细菌_unzipped
        ├── 其他功能细菌_unzipped
        ├── 生防细菌_unzipped
        └── 病原细菌信息_unzipped
```
..........

## 基于LLM预测整个菌是否为促生菌介绍
![img.png](docs/overview_of_predict_probiotic.png)
### 1. 数据集介绍
```markdown
origin data path: /home/share/huadjyin/home/s_kangqiang/Data/Probiotics/Backups_of_processing_data/train/Cut_training_data

seq data path: /home/share/huadjyin/home/s_sukui/02_data/07_genomics_data/Probiotics/RCtrlB_GPB
├── RCtrlB_GPB
│   ├── dev.txt (643,071 seqs)
│   ├── test_manual.txt
│   ├── test.txt (600,874 seqs)
│   └── train.txt (4,726,855 seqs)

NOTE: 每个txt文件中包含对应菌的片段的pkl文件，其中包含`seq, label`

sample data path: /home/share/huadjyin/home/s_sukui/02_data/07_genomics_data/Probiotics/samples/RCtrlB_GPB
├── RCtrlB_GPB
│   ├── test (141列)
│   ├   └──GCA_905315685.2_500_no_lap.txt
│   │   └──GCA_905315685.2_500_no_lap.txt
│   ├── test_gpb_manual (20列)
│   ├   └──CNGBCC2220088a.filter500_500_no_lap.txt
│   │   └──CNGBCC2221343a_500_no_lap.txt
│   ├── train (1,148列)
│   │   └──GCA_905315685.2_500_no_lap.txt
│   │   └──GCA_905315685.2_500_no_lap.txt
│   └── val (141列)
│   │   ├── GCA_905315685.2_500_no_lap.txt
│   │   └──GCA_905315685.2_500_no_lap.txt


```


```python

dest_path = "/home/share/huadjyin/home/s_sukui/02_data/07_genomics_data/Probiotics"
data_name = "RCtrl_GPB"
dataset = ProbioticDataset(
    dest_path=dest_path, 
    tokenizer=tokenizer, 
    dataset_name=data_name,
    split="test"
)
```

### 2. 模型介绍
> 注意：若提示没有提供的ckpt path, 可以去该路径下找最新的步的ckpt路径
 

**NT-V2 model:**

- ckpt path: /home/share/huadjyin/home/s_sukui/03_project/01_GeneLLM/genomicsLLM/outputs/RCtrlB_GPB_Sample/RCtrlB_GPB_RCtrlB_GPB_SAMPLE_NTLoraForClassifier/checkpoint-18000/
- config: configs/model/nt_lora_classifier.yaml
- model: NTLoraForClassifier

**EVO model**
- ckpt path: /home/share/huadjyin/home/s_sukui/03_project/01_GeneLLM/genomicsLLM/outputs/RCtrlB_GPB_Sample/RCtrlB_GPB_RCtrlB_GPB_SAMPLE_EvoLoraForClassifier/checkpoint-84000/ # 需要将这个最新路径先拷贝，在获取预测结果，不然会出现路径不存在的情况
- config: configs/model/evo_lora_classifier.yaml
- model: EVOLoraForClassifier

**CustomTransformer model**
- ckpt path: /home/share/huadjyin/home/s_sukui/03_project/01_GeneLLM/genomicsLLM/outputs/RCtrlB_GPB_Sample/RCtrlB_GPB_RCtrlB_GPB_SAMPLE_CustomNTLoraForClassifier/checkpoint-4000/
- config: configs/model/custom_nt_lora_classifier.yaml
- model: CustomNTLoraForClassifier

**Predict Example**

```python
from src.models.nucleotide_transformer.model import NTLoraForClassifier

# 请参考predict.py进行获得预测的结果
pretrained_model_name_or_path = "/home/share/huadjyin/home/s_sukui/02_data/01_model/evo-1-8k-base"
model = NTLoraForClassifier(
    pretrained_model_name_or_path=pretrained_model_name_or_path,
    device="cuda:0",
    num_classes=2
)
tokenizer = model.embedding.get_tokenizer

data_collator = DataCollatorWithPadding(tokenizer)
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=None,
    eval_dataset=None,
    data_collator=data_collator,
    )

predictions = trainer.predict(test_dataset)

```

**Dsub Predict Script**
```shell
# 投递dusb脚本
dsub -s scripts/dsub_probiotic/dsub_model_rctrlb_gpb_predict.sh

# 模型获取预测结果的脚本
bash scripts/dsub_probiotic/model_rctrlb_gpb_predict.sh
```

```python
torchrun --nproc_per_node=${GPUS} --master_port=30369 predict.py \
    experiment=custom_nt_lora_probiotic_classifier \ # 需要使用实验配置文件（包含模型，数据，训练参数）
    dataset.dest_path=/home/share/huadjyin/home/s_sukui/02_data/07_genomics_data/Probiotics/ \  # 测试集的路径
    dataset.dataset_name="RCtrlB_GPB" \  # 测试集的名称
    dataset.test_split="test" \  # 需要处理的txt文件名称
    dataset.train_split=null \
    dataset.val_split=null \
    dataset.batch_size=1024 \
    train.gradient_accumulation_steps=1 \
    train.do_train=false \
    train.do_eval=false \
    train.do_predict=true \
    train.resume_from_checkpoint="/home/share/huadjyin/home/s_sukui/03_project/01_GeneLLM/genomicsLLM/outputs/RCtrlB_GPB_Sample/RCtrlB_GPB_RCtrlB_GPB_SAMPLE_CustomNTLoraForClassifier/checkpoint-5000/" \  #已经预训练好的权重
    wandb.tags=[eval] \
    wandb.mode=online \
    wandb.task=predict \
    wandb.save_dir="/home/share/huadjyin/home/s_sukui/03_project/01_GeneLLM/genomicsLLM/outputs/Test_RCtrlB_GPB_Sample" # 输出文件路径
```

## Declaration

This is not an official document, please do not distribute it externally. If you have any questions, please contact the
author.             
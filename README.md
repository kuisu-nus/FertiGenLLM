[![python 3.8.19](https://img.shields.io/badge/python-3.8.19-brightgreen)](https://www.python.org/)
[![pytorch 2.0.0](https://img.shields.io/badge/pytorch-2.0.0-red)](https://pytorch.org/get-started/previous-versions/)
[![transformers 4.39.2](https://img.shields.io/badge/transformers-4.39.2-blue)](https://pypi.org/)
[![wandb 0.16.5](https://img.shields.io/badge/wandb-0.16.5-orange)](https://pypi.org/)

# Genomic Universe: Unraveling the Mysteries of All Organisms through a Large Language Model

This repository is designed for developing and deploying language models in genomics. The project structure includes configurations, models, data loaders, trainers, and scripts to support the training and inference of these models. Below is a detailed breakdown of the repository's structure:

## Repository Structure

- **configs/**: Contains configuration files for datasets and experiments.
  - **dataset/**: Directory for dataset configuration files.
  - **experiment/**: Directory for experiment configuration files.
  - **model/**: Contains configuration files specific to model inference.
    - **config.yaml**: General configuration settings.
- **scripts/**: Contains various scripts for project tasks.
  - **dsub/**: Sub-directory for scripts related to dsub (a command-line tool for running batch jobs).
- **src/**: Source code directory containing the main project code.
  - **dataloaders/**: Contains code related to loading datasets.
    - **datasets/**: Specific dataset loading scripts.
      - **\_\_init\_\_.py**: Initialization file for datasets module.
      - **utils.py**: Utility functions for data loading.
  - **models/**: Contains the model definitions and related code.
    - **hyenadna/**: Specific model directory for the HyenaDNA model.
    - **nucleotide_transformer/**: Directory for nucleotide transformer models.
      - **\_\_init\_\_.py**: Initialization file for the nucleotide transformer module.
      - **base_model.py**: Base model definition.
      - **evo.py**: Evolution model definitions.
  - **trainers/**: Contains training-related scripts.
    - **trainer.py**: Main training script.
  - **utils/**: Utility functions used across the project.
    - **\_\_init\_\_.py**: Initialization file for utils module.
    - **trainer.py**: Utility functions related to training.
- **tests/**: Contains test scripts for validating the models and data.
  - **demo_evo_classifier.py**: Demo script for the evo classifier.
  - **demo_evo_lora_classifier.py**: Demo script for the evo classifier with LoRA.
  - **demo_hyena_lora_classifier.py**: Demo script for the Hyena classifier with LoRA.
  - **demo_nt_lora_classifier.py**: Demo script for the nucleotide transformer classifier with LoRA.
  - **test_datas.py**: Data-related test scripts.
  - **test_models.py**: Model-related test scripts.
- **.gitignore**: Specifies files and directories to be ignored by Git.
- **.project-root**: Marker file for the project root directory.
- **LICENSE**: License information for the repository.
- **README.md**: Repository overview and usage instructions.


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
conda create -n /home/share/huadjyin/home/s_sukui/.conda/envs/evo  --clone  evo_xxxx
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
```markdown
--Backups_of_processing_data: 处理数据过程中产生的备份数据
----Classified_training_data: 促生732， 其他功能:100， 病原80， 生防：14， other:64
----Classified_training_data_unzipped: 将上面分类数据解压
----Processed_training_data: 预处理1，2的结果
----Cut_training_data: 促生4392，病原480，生防：84


fna example from dev.txt
- 促生： GCA_000009045.1_ASM904v1_genomic.fna
- 病原： GCA_004136375.1_ASM676v1_genomic.fna
```
..........

## Declaration

This is not an official document, please do not distribute it externally. If you have any questions, please contact the
author.             
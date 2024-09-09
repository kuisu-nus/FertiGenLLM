cd /home/share/huadjyin/home/s_sukui/03_project/01_GeneLLM/genomicsLLM

# shellcheck disable=SC2034
master_addr=cyclone-agent-64

CUDA_VISIBLE_DEVICES=1 torchrun --nproc_per_node=1 --master_port=29507 pretrain.py \
    experiment=pretrain/hg38_striped_hyena_250M \
    train.logging_steps=10 \
    wandb.mode=online

#CUDA_VISIBLE_DEVICES=1 torchrun --nproc_per_node=1 --master_port=29507 train.py \
#    experiment=probiotic/nt_lora_h3_classifier \
#    train.logging_steps=100 \
#    wandb.output_root=/home/share/huadjyin/home/s_sukui/03_project/01_GeneLLM/genomicsLLM/outputs/debugs \
#    wandb.task=peft_flash

#CUDA_VISIBLE_DEVICES=1 torchrun --nproc_per_node=1 --master_port=29502 train.py \
#    experiment=jamba_h3_classifier \
#    model.freeze_embedding=true \
#    dataset.batch_size=32 \
#    train.logging_steps=50 \
#    train.resume_from_checkpoint="/home/share/huadjyin/home/s_sukui/03_project/01_GeneLLM/genomicsLLM/outputs/pretrain/human-sequences_pretrain_JambaForMaskML" \
#    wandb.output_root=/home/share/huadjyin/home/s_sukui/03_project/01_GeneLLM/genomicsLLM/outputs/debugs

#CUDA_VISIBLE_DEVICES=3 torchrun --nproc_per_node=1 --nnodes=2 --node_rank=0 --master_addr="cyclone001-agent-56" --master_port=29502 train.py \
#    genbench=nt_gb_classifier_test \
#    wandb.output_root=/home/share/huadjyin/home/s_sukui/03_project/01_GeneLLM/genomicsLLM/outputs/debugs
#
# CUDA_VISIBLE_DEVICES=2 torchrun --nproc_per_node=1 --master_port=29502 train.py \
#    genbench=lucaone_gb_classifier \
#    dataset.dataset_name=human_enhancers_cohn \
#    train.logging_steps=10 \
#    train.num_train_epochs=1 \
#    train.overwrite_output_dir=true \
#    wandb.mode=disabled \
#    wandb.output_root=/home/share/huadjyin/home/s_sukui/03_project/01_GeneLLM/genomicsLLM/outputs/genbench

#CUDA_VISIBLE_DEVICES=3 torchrun --nproc_per_node=1 --master_port=29502 train.py \
#    genbench=nt_species_classifier \
#    train.num_train_epochs=2 \
#    train.overwrite_output_dir=false \
#    wandb.mode=online \
#    wandb.output_root=/home/share/huadjyin/home/s_sukui/03_project/01_GeneLLM/genomicsLLM/outputs/genbench


#CUDA_VISIBLE_DEVICES=3 torchrun --nproc_per_node=1 --master_port=29503 train.py \
#    genbench=hyena_species_classifier \
#    train.num_train_epochs=2 \
#    train.logging_steps=10 \
#    train.overwrite_output_dir=true \
#    wandb.mode=disabled \
#    wandb.output_root=/home/share/huadjyin/home/s_sukui/03_project/01_GeneLLM/genomicsLLM/outputs/genbench

#CUDA_VISIBLE_DEVICES=3 torchrun --nproc_per_node=1 --master_port=29502 train.py \
#    genbench=nt_species_classifier \
#    train.num_train_epochs=2 \
#    train.overwrite_output_dir=true \
#    wandb.mode=disabled \
#    wandb.task=species \
#    wandb.output_root=/home/share/huadjyin/home/s_sukui/03_project/01_GeneLLM/genomicsLLM/outputs/genbench
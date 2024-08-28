cd /home/share/huadjyin/home/s_sukui/03_project/01_GeneLLM/genomicsLLM

CUDA_VISIBLE_DEVICES=1 torchrun --nproc_per_node=1 --master_port=29502 train.py \
    genbench=nt_gb_classifier \
    train.num_train_epochs=2 \
    train.logging_steps=500 \
    wandb.mode=disabled \
    wandb.output_root=/home/share/huadjyin/home/s_sukui/03_project/01_GeneLLM/genomicsLLM/outputs/genbench
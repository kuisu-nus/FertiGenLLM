cd /home/share/huadjyin/home/s_sukui/03_project/01_GeneLLM/genomicsLLM

CUDA_VISIBLE_DEVICES=1,2,3 torchrun --nproc_per_node=3 --master_port=29502 train.py \
    genbench=lucaone_gb_classifier \
    train.num_train_epochs=2 \
    train.overwrite_output_dir=false \
    wandb.mode=online \
    wandb.output_root=/home/share/huadjyin/home/s_sukui/03_project/01_GeneLLM/genomicsLLM/outputs/genbench
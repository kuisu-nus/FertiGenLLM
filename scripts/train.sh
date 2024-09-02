cd /home/share/huadjyin/home/s_sukui/03_project/01_GeneLLM/genomicsLLM

CUDA_VISIBLE_DEVICES=3 torchrun --nproc_per_node=1 --master_port=29502 train.py \
    genbench=nt_gb_classifier \
    dataset.batch_size=8 \
    train.num_train_epochs=2 \
    train.logging_steps=10 \
    train.overwrite_output_dir=true \
    wandb.mode=disabled \
    wandb.output_root=/home/share/huadjyin/home/s_sukui/03_project/01_GeneLLM/genomicsLLM/outputs/genbench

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
cd /home/share/huadjyin/home/s_sukui/03_project/01_GeneLLM/genomicsLLM

# shellcheck disable=SC2034
master_addr=cyclone-agent-64


CUDA_VISIBLE_DEVICES=2 torchrun --nproc_per_node=1 --master_port=29508 pretrain.py \
    experiment=genbench/stripedhyena_h3_peft \
    train.logging_steps=100
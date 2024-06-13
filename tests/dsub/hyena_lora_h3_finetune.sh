#!/bin/bash
#DSUB -n HyenaLoraH3Finetune
#DSUB -N 1
#DSUB -A root.project.P24Z10200N0983
#DSUB -R "cpu=32;gpu=1;mem=15000"
#DSUB -oo /home/share/huadjyin/home/s_sukui/04_script/dsub/01_genomicLLM/logs/out/HyenaLoraH3Finetune.out.%J
#DSUB -eo /home/share/huadjyin/home/s_sukui/04_script/dsub/01_genomicLLM/logs/err/HyenaLoraH3Finetune.err.%J

GPU_NUM=1
HOST=`hostname`
date=`date +%Y-%m-%d-%H-%M`
HOSTFILE="logs/hostnames.log."$date
flock -x ${HOSTFILE} -c "echo ${HOST} >> ${HOSTFILE}"
MASTER_IP=`head -n 1 ${HOSTFILE}`
HOST_RANK=`sed -n "/${HOST}/=" ${HOSTFILE}`
NODE_RANK=`expr ${HOST_RANK} - 1`

echo "master ip: "${MASTER_IP}
echo "node rank: "${NODE_RANK}
echo "node rank: "${NODE_RANK} >> "logs/node_rank.log."$date

export NCCL_IB_HCA=mlx5_0:1,mlx5_1:1,mlx5_2:1,mlx5_3:1
export NCCL_IB_DISABLE=1
export NCCL_SOCKET_IFNAME=eth0
export NCCL_IB_GID_INDEX=3
export NCCL_IB_TIMEOUT=23
export NCCL_IB_RETRY_CNT=7
export NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_DEBUG=TRACE
export NCCL_DEBUG_SUBSYS=TRACE
export PYTHONFAULTHANDLER=1
export CUDA_LAUNCH_BLOCKING=0
export FI_PROVIDER="efa"
export FI_EFA_USE_DEVICE_RDMA=1
export CUDA_VISIBLE_DEVICES=0,1,2,3
export NCCL_P2P_DISABLE=1
source ~/envs/env_py38_torch17

. "/home/HPCBase/tools/anaconda3/etc/profile.d/conda.sh"
conda activate evo


cd /home/share/huadjyin/home/s_sukui/03_project/01_GeneLLM/genomicsLLM

torchrun --nproc_per_node $GPU_NUM --master_port=29502 train.py \
    dataset.batch_size=32 \
    train.gradient_accumulation_steps=1 \
    model=hyena_lora_classifier \
    wandb.mode=online \
    wandb.task=classifier_wc \
    train.save_safetensors=false
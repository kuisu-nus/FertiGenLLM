#!/bin/bash
#DSUB -n EVOLoraCtrlGPBFinetune
#DSUB -N 8
#DSUB -A root.project.P24Z10200N0983_tmp
#DSUB -R "cpu=64;gpu=4;mem=15000"
#DSUB -oo /home/share/huadjyin/home/s_sukui/04_script/dsub/01_genomicLLM/logs/out_gpb/EVOLoraCtrlGPBFinetune.out.%J
#DSUB -eo /home/share/huadjyin/home/s_sukui/04_script/dsub/01_genomicLLM/logs/err_gpb/EVOLoraCtrlGPBFinetune.err.%J

NNODES=8
NUM_GPU_PER_NODE=4
echo "Number of Nodes: ${NNODES}"
echo "Number of GPUs per node: ${NUM_GPU_PER_NODE}"

HOST=`hostname`
date=`date +%Y-%m-%d-%H-%M`
HOSTFILE="/home/share/huadjyin/home/s_sukui/04_script/dsub/01_genomicLLM/logs/configs/hostnames.log."$date

echo "Hostname: ${HOST}"
echo "Hostfile: ${HOSTFILE}"
flock -x ${HOSTFILE} -c "echo ${HOST} >> ${HOSTFILE}"

echo "Contents of HOSTFILE after updating:"
cat "${HOSTFILE}"

MASTER_ADDR=`head -n 1 "${HOSTFILE}"`
HOST_RANK=`sed -n "/${HOST}/=" "${HOSTFILE}"`
echo "Host rank: ${HOST_RANK}"

if [ -z "${HOST_RANK}" ]; then
  echo "Error: Unable to find host rank for ${HOST} in ${HOSTFILE}"
  exit 1
fi

NODE_RANK=`expr "${HOST_RANK}" - 1`
echo "Node rank: ${NODE_RANK}"

echo "node rank: ""${NODE_RANK}" >> "/home/share/huadjyin/home/s_sukui/04_script/dsub/01_genomicLLM/logs/configs/node_rank.log."$date
echo "Current Node:${HOST}"
echo "Current Node Rank: ${NODE_RANK}"
echo "MASTER IP: ${MASTER_ADDR}"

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
export NCCL_P2P_DISABLE=1
source ~/envs/env_py38_torch17

. "/home/HPCBase/tools/anaconda3/etc/profile.d/conda.sh"
conda activate evo

cd /home/share/huadjyin/home/s_sukui/03_project/01_GeneLLM/genomicsLLM

if [ $NNODES -eq 1 ]; then
  echo "Running on single node in $MASTER_ADDR"
  torchrun --nproc_per_node=$NUM_GPU_PER_NODE --nnodes=$NNODES --master_addr="localhost" --master_port=29506 train.py \
    experiment=evo_lora_probiotic_classifier \
    dataset.dest_path=/home/share/huadjyin/home/s_sukui/02_data/07_genomics_data/Probiotics \
    dataset.dataset_name=CtrlB_GPB \
    train.gradient_accumulation_steps=1 \
    wandb.task=CtrlB_GPB_Classify \
    wandb.tags=[dsub] \
    wandb.mode=online
else
  echo "Running on multi node $MASTER_ADDR"
  torchrun --nproc_per_node=$NUM_GPU_PER_NODE --nnodes=$NNODES --node_rank=$NODE_RANK --master_addr="$MASTER_ADDR" --master_port=29506 train.py \
    experiment=evo_lora_probiotic_classifier \
    dataset.dest_path=/home/share/huadjyin/home/s_sukui/02_data/07_genomics_data/Probiotics \
    dataset.dataset_name=CtrlB_GPB \
    train.gradient_accumulation_steps=1 \
    wandb.task=CtrlB_GPB_Classify \
    wandb.tags=[dsub] \
    wandb.mode=online
fi

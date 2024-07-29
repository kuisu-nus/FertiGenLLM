###加载环境
source /home/HPCBase/tools/module-5.2.0/init/profile.sh
module use /home/HPCBase/modulefiles/
module purge
source ~/envs/env_py38_torch17

source /home/HPCBase/tools/anaconda3/etc/profile.d/conda.sh
conda init bash
conda activate evo
echo 'Conda environment activated: evo.'

##Config NCCL
export NCCL_IB_HCA=mlx5_0:1,mlx5_1:1,mlx5_2:1,mlx5_3:1
export NCCL_IB_DISABLE=0
export NCCL_SOCKET_IFNAME=eth0
export NCCL_IB_GID_INDEX=3
export NCCL_IB_TIMEOUT=23
export NCCL_IB_RETRY_CNT=7
export NCCL_DEBUG=INFO
export NCCL_ASYNC_ERROR_HANDLING=1
export OMP_NUM_THREADS=1

##Config nnodes node_rank master_addr
NNODES=$1
GPUS=$2
HOSTFILE=$3
HOST=`hostname`
flock -x ${HOSTFILE} -c "echo ${HOST} >> ${HOSTFILE}"
MASTER_IP=`head -n 1 ${HOSTFILE}`
echo $MASTER_IP

HOST_RANK=`sed -n "/${HOST}/=" ${HOSTFILE}`
let NODE_RANK=${HOST_RANK}-1

DISTRIBUTED_ARGS="
    --nproc_per_node $GPUS \
    --nnodes $NNODES \
    --node_rank $NODE_RANK \
    --master_addr $MASTER_IP \
    --master_port 30379
"
echo $DISTRIBUTED_ARGS

echo "
torchrun.sh ---------------
NNODES=${NNODES},
HOST=${HOST},
HOSTFILE=${HOSTFILE},
MASTER_IP=${MASTER_IP},
HOST_RANK=${HOST_RANK},
NODE_RANK=${NODE_RANK}
---------------------------"

##Start torchrun
# debug perameters
# dataset_size=10000
#train.gradient_accumulation_steps=1 \
#train.save_steps=10 \
#train.logging_steps=10 \
#wandb.tags=[test] \
#group:task


# nvidia-smi
torchrun --nproc_per_node=${GPUS} --master_port=30379 --nnodes=${NNODES} --node_rank=${NODE_RANK} --master_addr=${MASTER_IP} train.py \
    experiment=nt_embed_PBT_IG_classifier \
    train.gradient_accumulation_steps=1 \
    dataset.dest_path=/home/share/huadjyin/home/s_sukui/02_data/07_genomics_data/Probiotics/integrations/nt_lora \
    dataset.dataset_name=RCtrlB_GPB \
    model.pretrained_model_name_or_path=/home/share/huadjyin/home/s_sukui/02_data/01_model/NT_space/models/50M_multi_species_v2_8_layer/ \
    wandb.output_root=/home/share/huadjyin/home/s_sukui/03_project/01_GeneLLM/genomicsLLM/outputs/Integration \
    wandb.task=IntegrationR \
    wandb.tags=[dsub] \
    wandb.mode=online

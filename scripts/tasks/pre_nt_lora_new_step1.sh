###加载环境
source /home/share/huadjyin/home/wangchuyao1/.bashrc
source /home/HPCBase/tools/anaconda3/etc/profile.d/conda.sh
conda init bash
conda activate  evo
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
export OMP_NUM_THREADS=10

##Config nnodes node_rank master_addr
NNODES=$1
GPUS=$2
HOSTFILE=$3
PORT=$4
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
    --master_port $PORT
"
echo $DISTRIBUTED_ARGS


echo "
torchrun.sh ---------------
NNODES=${NNODES},
PORT=${PORT}
HOST=${HOST},
HOSTFILE=${HOSTFILE},
MASTER_IP=${MASTER_IP},
HOST_RANK=${HOST_RANK},
NODE_RANK=${NODE_RANK},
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
sqrt_value=$(echo "sqrt($((GPUS * NNODES)))" | bc -l)


torchrun --nproc_per_node=${GPUS} --master_port=${PORT} --nnodes=${NNODES} --node_rank=${NODE_RANK} --master_addr=${MASTER_IP} predict.py \
    experiment=nt_lora_probiotic_classifier \
    dataset.dest_path=/home/share/huadjyin/home/s_sukui/02_data/07_genomics_data/Probiotics/ORF/GPB400_PGB_CtrlB305/sample_task/ \
    dataset.dataset_name=Ctrl305 \
    dataset.test_split=* \
	  dataset.train_split=null \
	  dataset.val_split=null \
    dataset.batch_size=128 \
    train.per_device_eval_batch_size=128\
    train.resume_from_checkpoint=/home/share/huadjyin/home/wangchuyao1/gllm/data/model_results/20240725/seq_task_NT_Probiotic_Classifier_NTLoraForClassifier/checkpoint-54000 \
    wandb.task=NT_Probiotic_Classifier \
    wandb.tags=[dsub] \
    wandb.output_root=/home/share/huadjyin/home/wangchuyao1/gllm/data/model_predict/20240725/ \
    wandb.mode=disabled

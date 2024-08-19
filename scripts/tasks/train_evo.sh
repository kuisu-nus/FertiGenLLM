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
export OMP_NUM_THREADS=10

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
    --master_port 51419
"
echo $DISTRIBUTED_ARGS


echo "
torchrun.sh ---------------
NNODES=${NNODES},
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



torchrun --nproc_per_node=${GPUS} --master_port=45563 --nnodes=${NNODES} --node_rank=${NODE_RANK} --master_addr=${MASTER_IP} predict.py \
  experiment=evo_probiotic_classifier.yaml \
  dataset.dest_path=/home/share/huadjyin/home/s_sukui/02_data/07_genomics_data/Probiotics/ORF/RCtrlPGB_GPB/sample_task \
  dataset.dataset_name=train  \
	dataset.test_split=* \
	dataset.train_split=null \
	dataset.val_split=null \
	dataset.batch_size=16 \
  train.per_device_eval_batch_size=16 \
  train.do_train=false \
  train.do_eval=false \
  train.do_predict=true \
  wandb.tags=[predict] \
  wandb.mode=disable \
  wandb.output_root="/home/share/huadjyin/home/s_sukui/liner/data/model_predict/20240718/train_evo"


# torchrun --nproc_per_node=${GPUS} --master_port=38342 --nnodes=${NNODES} --node_rank=${NODE_RANK} --master_addr=${MASTER_IP} predict.py \
#   experiment=evo_probiotic_classifier.yaml \
# 	dataset.test_split=test_wet \
# 	dataset.train_split=null \
# 	dataset.val_split=null \
# 	dataset.batch_size=16 \
#   train.per_device_eval_batch_size=16 \
#   train.do_train=false \
#   train.do_eval=false \
#   train.do_predict=true \
#   wandb.tags=[predict] \
#   wandb.mode=disable \
#   wandb.output_root="/home/share/huadjyin/home/s_sukui/liner/data/model_predict/20240718/test_wet_evo/"
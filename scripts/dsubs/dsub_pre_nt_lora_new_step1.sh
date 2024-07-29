#!/bin/bash
#DSUB -n PRENTLoraSeqStep1
#DSUB -A root.project.P24Z10200N0983
#DSUB -R 'cpu=64;gpu=4;mem=140000'
#DSUB -N 10
#DSUB -eo /home/share/huadjyin/home/wangchuyao1/gllm/code/genomicsLLM/outputs/dsub/PRENTLoraSeqStep1.%J.%I.err
#DSUB -oo /home/share/huadjyin/home/wangchuyao1/gllm/code/genomicsLLM/outputs/dsub/PRENTLoraSeqStep1.%J.%I.out

## Set scripts
RANK_SCRIPT="/home/share/huadjyin/home/wangchuyao1/gllm/code/genomicsLLM/scripts/tasks/pre_nt_lora_new_step1.sh"

###Set Start Path
JOB_PATH="/home/share/huadjyin/home/wangchuyao1/gllm/code/genomicsLLM"

## Set NNODES
NNODES=10
GPUS=4

## Select Port
JOB_ID=${BATCH_JOB_ID}

PORTFILE=${JOB_PATH}/outputs/tmp/${JOB_ID}.portfile
if [ -e "$PORTFILE" ]; then
  PORT=$(head -n 1 $PORTFILE)
else
  while true
  do
      PORT=$(( ((RANDOM<<15)|RANDOM) % 42233 + 10000 ))
      status="$(nc -z 127.0.0.1 $PORT < /dev/null &>/dev/null; echo $?)"
      if [ "${status}" != "0" ]; then
          break;
      fi
  done
  echo "$PORT" >> ${JOB_PATH}/outputs/tmp/${JOB_ID}.portfile
  PORT=$(head -n 1 $PORTFILE)
fi

## Create nodefile

JOB_ID=${BATCH_JOB_ID}
NODEFILE=${JOB_PATH}/outputs/tmp/${JOB_ID}.nodefile
# touch ${NODEFILE}
touch $NODEFILE
cat $CCS_ALLOC_FILE | grep ^cyclone001-agent | awk '{print $1,"slots="$2}' > ${JOB_PATH}/outputs/tmp/${JOB_ID}.nodefile
cat $CCS_ALLOC_FILE | grep ^cyclone001-agent | awk '{print $1}' > ${NODEFILE}


cd ${JOB_PATH};/usr/bin/bash ${RANK_SCRIPT} ${NNODES} ${GPUS} ${NODEFILE} ${PORT}

#!/bin/bash
#DSUB -n EvalLucaOneLoraGenbench
#DSUB -A root.project.P24Z10200N0983
#DSUB -R 'cpu=96;gpu=3;mem=100000'
#DSUB -N 3
#DSUB -eo /home/share/huadjyin/home/s_sukui/03_project/01_GeneLLM/genomicsLLM/outputs/logs/Genbench/EvalLucaOneLoraGenbench.%J.%I.err
#DSUB -oo /home/share/huadjyin/home/s_sukui/03_project/01_GeneLLM/genomicsLLM/outputs/logs/Genbench/EvalLucaOneLoraGenbench.%J.%I.out

## Set scripts
RANK_SCRIPT="./scripts/tasks/eval_lucaone_lora_genbench.sh"

###Set Start Path
JOB_PATH="/home/share/huadjyin/home/s_sukui/03_project/01_GeneLLM/genomicsLLM"

## Set NNODES
NNODES=3
GPUS=3

## Create nodefile

JOB_ID=${BATCH_JOB_ID}
NODEFILE=${JOB_PATH}/outputs/tmp/${JOB_ID}.nodefile
# touch ${NODEFILE}
touch $NODEFILE
cat $CCS_ALLOC_FILE | grep ^cyclone001-agent | awk '{print $1,"slots="$2}' > ${JOB_PATH}/outputs/tmp/${JOB_ID}.nodefile
cat $CCS_ALLOC_FILE | grep ^cyclone001-agent | awk '{print $1}' > ${NODEFILE}
cat ${CCS_ALLOC_FILE} > :q!${JOB_PATH}/outputs/tmp/CCS_ALLOC_FILE

cd ${JOB_PATH};/usr/bin/bash ${RANK_SCRIPT} ${NNODES} ${GPUS} ${NODEFILE}

#!/bin/bash
#DSUB -n EvoLoraH3Finetune
#DSUB -A root.
#DSUB -R 'cpu=64;gpu=4;mem=10000'
#DSUB -N 2
#DSUB -eo /home/share/huadjyin/home/s_sukui/liner/code/genomicsLLM/outputs/logs/out_test/EvoLoraH3Finetune.%J.%I.err
#DSUB -oo /home/share/huadjyin/home/s_sukui/liner/code/genomicsLLM//outputs/out_test/EvoLoraH3Finetune.%J.%I.out

## must Edit DSUB -oo & -eo file path

## Set scripts
RANK_SCRIPT="predict.sh"

###Set Start Path
JOB_PATH="/home/share/huadjyin/home/s_sukui/liner/code/genomicsLLM"

## Set NNODES
NNODES=5
GPUS=2

## Create nodefile

JOB_ID=${BATCH_JOB_ID}
NODEFILE=${JOB_PATH}/outputs/tmp/${JOB_ID}.nodefile
# touch ${NODEFILE}
touch $NODEFILE
cat $CCS_ALLOC_FILE | grep ^cyclone001-agent | awk '{print $1,"slots="$2}' > ${JOB_PATH}/outputs/tmp/${JOB_ID}.nodefile
cat $CCS_ALLOC_FILE | grep ^cyclone001-agent | awk '{print $1}' > ${NODEFILE}
cat ${CCS_ALLOC_FILE} > :q!${JOB_PATH}/outputs/tmp/CCS_ALLOC_FILE

cd ${JOB_PATH};/usr/bin/bash ${RANK_SCRIPT} ${NNODES} ${GPUS} ${NODEFILE}

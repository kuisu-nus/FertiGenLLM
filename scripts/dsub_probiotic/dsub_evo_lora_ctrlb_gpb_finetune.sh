#!/bin/bash
#DSUB -n TMPPOOLEVOLoraRCtrlGPBFinetune
#DSUB -A root.project.P24Z10200N0983_tmp
#DSUB -R 'cpu=64;gpu=4;mem=160000'
#DSUB -N 5
#DSUB -eo /home/share/huadjyin/home/s_sukui/03_project/01_GeneLLM/genomicsLLM/outputs/logs/out_test/TMPPOOLEVOLoraRCtrlGPBFinetune.%J.%I.err
#DSUB -oo /home/share/huadjyin/home/s_sukui/03_project/01_GeneLLM/genomicsLLM/outputs/logs/out_test/TMPPOOLEVOLoraRCtrlGPBFinetune.%J.%I.out

## Set scripts
RANK_SCRIPT="./scripts/dsub_probiotic/evo_lora_probiotic_ctrlb_gpb_finetune.sh"

###Set Start Path
JOB_PATH="/home/share/huadjyin/home/s_sukui/03_project/01_GeneLLM/genomicsLLM"

## Set NNODES
NNODES=5
GPUS=4

## Create nodefile

JOB_ID=${BATCH_JOB_ID}
NODEFILE=${JOB_PATH}/outputs/tmp/${JOB_ID}.nodefile
# touch ${NODEFILE}
touch $NODEFILE
cat $CCS_ALLOC_FILE | grep ^cyclone001-agent | awk '{print $1,"slots="$2}' > ${JOB_PATH}/outputs/tmp/${JOB_ID}.nodefile
cat $CCS_ALLOC_FILE | grep ^cyclone001-agent | awk '{print $1}' > ${NODEFILE}
cat ${CCS_ALLOC_FILE} > :q!${JOB_PATH}/outputs/tmp/CCS_ALLOC_FILE

cd ${JOB_PATH};/usr/bin/bash ${RANK_SCRIPT} ${NNODES} ${GPUS} ${NODEFILE}

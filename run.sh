#!/bin/bash
#DSUB -n job_GenomicLLM
#DSUB -A root.project.P24Z10200N0983
#DSUB -q root.default
#DSUB -R cpu=108;mem=120000;gpu=0
#DSUB -N 2
#DSUB -oo %J.out
#DSUB -eo %J.err
export PATH=/home/HPCBase/compiler/gcc-9.3.0/bin:/home/HPCBase/mpi/openmpi-4.1.2-gcc-9.3.0/bin:$PATH
export LD_LIBRARY_PATH=/home/HPCBase/compiler/gcc-9.3.0/lib64:/home/HPCBase/mpi/openmpi-4.1.2-gcc-9.3.0/lib:$LD_LIBRARY_PATH



source /home/HPCBase/tools/module-5.2.0/init/profile.sh
module use /home/HPCBase/modulefiles/
module purge
module load libs/nccl/2.18.3_cuda11
module add compilers/gcc/9.3.0
module add libs/cudnn/8.4.0.27_cuda11.x
module add compilers/cuda/11.8.0
module add libs/openblas/0.3.25_gcc9.3.0

source /home/HPCBase/tools/anaconda3/etc/profile.d/conda.sh

conda activate /home/share/huadjyin/home/s_sukui/.conda/envs/evo

umask 000

# python /home/share/huadjyin/home/s_kangqiang/Data/Probiotics/scripts/Classify_data/Classify_species.py
# python /home/share/huadjyin/home/s_kangqiang/Data/Probiotics/scripts/Utils/Unzip_data.py
# python /home/share/huadjyin/home/s_kangqiang/Data/Probiotics/scripts/Process_data/Process_data.py
# cd /home/share/huadjyin/home/sunhaotong/genomicsLLM-sukui/tests
python "/home/share/huadjyin/home/sunhaotong/01_genomicsLLM-sukui/src/data_process/tsne_analysis.py"
#python /home/share/huadjyin/home/s_kangqiang/Data/Probiotics/scripts/Cut_data/Cut_500.py

#python /home/share/huadjyin/home/s_kangqiang/Data/Probiotics/scripts/Utils/Save_GCA_to_excel.py



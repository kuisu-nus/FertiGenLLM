#/bin/bash
python ./tasks/ml_probiotic_predict_run.py \
    dataset.dest_path=/home/share/huadjyin/home/s_sukui/liner/data/ml_input/ \
    dataset.dataset_name=ST \
    dataset.test_split=test_predict_SampleTransForClassifier.pkl\
    wandb.task=ML \
    wandb.output_root=/home/share/huadjyin/home/s_sukui/liner/data/ml_output/20240711 \
    wandb.tags=[dsub] \
    wandb.mode=disable
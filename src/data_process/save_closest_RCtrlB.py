import shutil
import pickle
import glob
import os


# output:
# /home/share/huadjyin/home/s_sukui/02_data/07_genomics_data/Probiotics/ORF/GPB400_PGB_CtrlB305/sample_task/Ctrl305/*.txt

filter_name = []
with open("/home/share/huadjyin/home/sunhaotong/trash/predict_output/ORF/NT_cls_2500/closest_names/1000_closest_names.txt", "r") as f:
    for line in f:
        filter_name.append(line.strip().split('.pkl')[0])

rctrlb_path = "/home/share/huadjyin/home/s_sukui/02_data/07_genomics_data/Probiotics/ORF/RCtrlPGB_GPB/sample_task/RCtrlB/"
save_path = "/home/share/huadjyin/home/s_sukui/02_data/07_genomics_data/Probiotics/ORF/GPB400_PGB_CtrlB305/sample_task/Ctrl305/"

txt_list = os.listdir(rctrlb_path)
for txt in txt_list:
    txt_path = os.path.join(rctrlb_path, txt)
    if txt.split('.txt')[0] in filter_name:
        shutil.copy(txt_path, save_path)
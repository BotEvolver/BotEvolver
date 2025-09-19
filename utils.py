import numpy as np
import torch
import random
import scipy.sparse as sp
import json
import pandas as pd
import os


def load_data(datapath, num):
    datapath = datapath + '/'
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    graph = sp.load_npz(datapath + 'graph' + num + '.npz')
    ip_feature = torch.Tensor(np.load(datapath + 'ip_feature' + num + '.npy', allow_pickle=True)).to(device)
    ip_label = torch.LongTensor(np.load(datapath + 'ip_label' + num + '.npy', allow_pickle=True)).to(device)
    ip_label_num = np.load(datapath + 'ip_label_num' + num + '.npy', allow_pickle=True)
    idx = np.load(datapath + 'idx' + num + '.npy', allow_pickle=True).item()
    with open(datapath + 'ip_mapping' + num + '.json', 'r') as file:
        ip_mapping = json.load(file)
    return graph, ip_feature, ip_label, ip_label_num, idx, ip_mapping


def append_message_to_csv(tp, tn, fp, fn, f1, prc_auc, Auc, accuracy, precision, recall, FPR, FNR, csv_file):
    output_data = {
        'TP': [tp],
        'TN': [tn],
        'FP': [fp],
        'FN': [fn],
        'F1': [f1],
        'prc_auc': [prc_auc],
        'AUC': [Auc],
        'ACC': [accuracy],
        'PRE': [precision],
        'REC': [recall],
        'FPR': [FPR],
        'FNR': [FNR]
    }

    output_df = pd.DataFrame(output_data)
    filename = 'result/'
    datapath = filename + csv_file
    if not os.path.exists(datapath):
        output_df.to_csv(datapath, index=False)
    else:
        existing_output_df = pd.read_csv(datapath)

        combined_output_df = pd.concat([existing_output_df, output_df])
        combined_output_df.to_csv(datapath, index=False)

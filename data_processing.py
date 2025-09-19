import torch
import json
import pandas as pd
import numpy as np
import scipy.sparse as sp
import random
import os
import joblib
from utils import append_message_to_csv
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_auc_score, \
    accuracy_score, auc, f1_score
from args import get_args

train_ratio = 0.6
val_ratio = 0.2
test_ratio = 0.2



def normalization(x):
    x_mean, x_std = torch.mean(x, dim=0), torch.std(x, dim=0)
    x_std_clamped = torch.clamp(x_std, min=1e-10)
    x_norm = (x - x_mean) / x_std_clamped
    return x_norm


def edge2node(edge_feature, ip_index, ip_mapping, src_ip, dst_ip, Label):
    ip_feature = torch.zeros((len(ip_index), edge_feature.shape[1]))
    num_src = torch.zeros(len(ip_mapping))
    num_dst = torch.zeros(len(ip_mapping))
    for i in range(len(src_ip)):
        ip_feature[src_ip[i]] = ip_feature[src_ip[i]] + edge_feature[i]
        num_src[src_ip[i]] = num_src[src_ip[i]] + 1
        ip_feature[dst_ip[i]] = ip_feature[dst_ip[i]] + edge_feature[i]
        num_dst[dst_ip[i]] = num_dst[dst_ip[i]] + 1
    num = num_src + num_dst
    for i in range(len(ip_mapping)):
        ip_feature[i, :] = ip_feature[i, :] / num[i]
    num_src2 = torch.ones(len(ip_mapping))
    num_dst2 = torch.ones(len(ip_mapping))
    for i in range(len(src_ip)):
        if Label[i] == 1:
            ip_feature[src_ip[i]] = ip_feature[src_ip[i]] + edge_feature[i]
            num_src2[src_ip[i]] = num_src2[src_ip[i]] + 1
            ip_feature[dst_ip[i]] = ip_feature[src_ip[i]] + edge_feature[i]
            num_dst2[dst_ip[i]] = num_dst2[dst_ip[i]] + 1
    num2 = num_src2 + num_dst2
    for i in range(len(ip_mapping)):
        if num2[i] == 0:
            num2[i] = 1
    for i in range(len(ip_mapping)):
        ip_feature[i, :] = ip_feature[i, :] / num2[i]
    num_src = num_src.unsqueeze(1)
    num_dst = num_dst.unsqueeze(1)
    ip_feature = torch.cat((ip_feature, num_src), dim=1)
    ip_feature = torch.cat((ip_feature, num_dst), dim=1)
    ip_feature = normalization(ip_feature)
    return ip_feature


def evluation(y_test, y_pred, num, csv_file):
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    f1 = f1_score(y_test, y_pred, average='weighted')
    # 计算PR曲线和AUC
    precision, recall, _ = precision_recall_curve(y_test, y_pred)
    prc_auc = auc(recall, precision)
    # 计算AUC
    AUC = roc_auc_score(y_test, y_pred)
    # 计算ACC
    accuracy = accuracy_score(y_test, y_pred)
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    FPR = fp / (fp + tn)
    FNR = fn / (fn + tp)
    append_message_to_csv(tp, tn, fp, fn, f1, prc_auc, AUC, accuracy, precision, recall, FPR, FNR, csv_file)
    # 打印结果
    print('_____________dataset' + str(num) + '_____________')
    print("True Positives:", tp)
    print("True Negatives:", tn)
    print("False Positives:", fp)
    print("False Negatives:", fn)
    print("F1 Score:", f1)
    print("PRC AUC:", prc_auc)
    print("AUC:", AUC)
    print("Accuracy:", accuracy)
    print("precision:", precision)
    print("recall:", recall)
    print("FPR:", FPR)


def split_dataset(labels, num):
    idx = []
    for i in range(len(labels)):
        idx.append(i)
    random.shuffle(idx)
    all_idx = idx
    train_idx = []
    val_idx = []
    test_idx = []
    train_positive = []
    train_negative = []

    train_num = int(train_ratio * len(idx))
    val_num = int(val_ratio * len(idx))
    for j in range(train_num):
        train_idx.append(idx[j])
    for j in range(train_num, train_num + val_num):
        val_idx.append(idx[j])
    for j in range(train_num + val_num, len(idx)):
        test_idx.append(idx[j])
    if int(num) > 0:
        train_idx = all_idx
        val_idx = all_idx
    for i in range(len(train_idx)):
        if labels[train_idx[i]] == 0:
            train_positive.append(train_idx[i])
        if labels[train_idx[i]] == 1:
            train_negative.append(train_idx[i])
    return all_idx, train_idx, val_idx, test_idx, train_positive, train_negative


def load_csv(device, path, num, save_path):
    args = get_args()
    print('Waiting for loading dataset from:  %s' % path)
    df = pd.read_csv(path, low_memory=False)

    predict_features = ["StartTime", "Dur", "Proto", "Dir", "Sport", "Dport", "ActivityLabel"]
    data = df[predict_features]
    non_numeric_features = ["StartTime"]
    for feature in non_numeric_features:
        encoder = LabelEncoder()
        data.loc[:, feature] = encoder.fit_transform(data.loc[:, feature])

    X = data.iloc[:, :-1]
    y = data["ActivityLabel"]

    srcnodes = df['SrcAddr']
    dstnodes = df['DstAddr']
    all_ip = []
    for i in range(len(srcnodes)):
        all_ip.append(srcnodes[i])
        all_ip.append(dstnodes[i])
    all_ip = pd.Series(all_ip)
    ip_mapping = {index: int(i) for i, index in enumerate(all_ip.unique())}
    StartTime_mapping = {index: i for i, index in enumerate(df['StartTime'].unique())}
    StartTime = [StartTime_mapping[index] for index in df['StartTime']]

    ip_index = torch.FloatTensor(np.arange(len(ip_mapping)))

    Dur = list(df['Dur'])
    ActivityLabel = torch.IntTensor(df['ActivityLabel'])
    Proto = list(df['Proto'])
    Dir = list(df['Dir'])

    src_ip = [ip_mapping[index] for index in df['SrcAddr']]
    dst_ip = [ip_mapping[index] for index in df['DstAddr']]
    # see label as the node's label, acturally it is the edges'
    rows = np.array(src_ip)
    cols = np.array(dst_ip)
    values = np.ones(len(src_ip), dtype=int)
    graph_shape = np.array([len(ip_index), len(ip_index)])
    graph = sp.csr_matrix((values, (rows, cols)), shape=graph_shape)

    ip_label = np.zeros(len(ip_index), dtype=int)
    ip_pred_label = np.zeros(len(ip_index), dtype=int)

    if args.dataset == 'CTU13':
        model = joblib.load("CTU13/XGBoost_model.pkl")
    else:
        if args.dataset == 'NB15':
            model = joblib.load("NB15/XGBoost_model.pkl")
        else:
            if args.dataset == 'IoT23':
                model = joblib.load("IoT23/XGBoost_model.pkl")
            else:
                if args.dataset == 'NCC-2':
                    model = joblib.load("NCC-2/XGBoost_model.pkl")
                else:
                    print('dataset not exist')
                    return
    y_pred = model.predict(X)
    for i in range(len(src_ip)):
        if ActivityLabel[i] == 1:
            ip_label[src_ip[i]] = ActivityLabel[i]
            ip_label[dst_ip[i]] = ActivityLabel[i]
        # if y_pred[i] == 1 and y_pred_prob[i, 1] > average_confidence:
        if y_pred[i] == 1:
            ip_pred_label[src_ip[i]] = y_pred[i]
            ip_pred_label[dst_ip[i]] = y_pred[i]
    evluation(y, y_pred, num, 'XGBoost_edge_result.csv')
    evluation(ip_label, ip_pred_label, num, 'XGBoost_node_result.csv')
    if num == "1":
        ip_pred_label = ip_label.copy()
    all_idx, train_idx, val_idx, test_idx, positive_idx, negative_idx = split_dataset(ip_pred_label, num)

    ip_label_num = ip_label.max() - ip_label.min() + 1
    ip_label = torch.LongTensor(ip_label).to(device)
    ip_pred_label = torch.LongTensor(ip_pred_label).to(device)
    edge_feature = torch.FloatTensor([StartTime, Dur, Proto, Dir])
    edge_feature = edge_feature.transpose(0, 1)
    if num == "1":
        y_pred = ActivityLabel
    ip_feature = edge2node(edge_feature, ip_index, ip_mapping, src_ip, dst_ip, y_pred)
    idx = {}
    idx["train"] = torch.LongTensor(train_idx).to(device)
    idx["val"] = torch.LongTensor(val_idx).to(device)
    idx["test"] = torch.LongTensor(test_idx).to(device)
    idx["positive"] = torch.LongTensor(positive_idx).to(device)
    idx["negative"] = torch.LongTensor(negative_idx).to(device)
    idx["all"] = torch.LongTensor(all_idx).to(device)

    ip_mapping = {value: key for key, value in ip_mapping.items()}
    folder_path = save_path
    with open(os.path.join(folder_path, "ip_mapping" + num + ".json"), "w") as file:
        json.dump(ip_mapping, file)
    sp.save_npz(os.path.join(folder_path, 'graph' + num + '.npz'), graph)
    np.save(os.path.join(folder_path, 'ip_feature' + num + '.npy'), ip_feature)
    np.save(os.path.join(folder_path, 'ip_label' + num + '.npy'), ip_label.cpu().numpy())
    np.save(os.path.join(folder_path, 'ip_label_num' + num + '.npy'), ip_label_num)
    # np.save(dataname+"edge_label_num.npy", edge_class_label_num)
    np.save(os.path.join(folder_path, 'idx' + num + '.npy'), idx)
    return ip_pred_label
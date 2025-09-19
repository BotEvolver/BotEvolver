import torch
import torch.nn as nn
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import os
import csv
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score, auc, precision_recall_curve
from args import get_args
from utils import append_message_to_csv
from model import sampleGCN
import networkx as nx
from torch_geometric.nn.models import CorrectAndSmooth
from sample import sampleScope
import pandas as pd
from torch_geometric.data import Data


def labels_predicted(batch_indices, probabilities, threshold, add_label_dict):
    psudo_labels = np.zeros(len(batch_indices), dtype=int)
    bias_idx = []
    certain_idx = []
    add_certain_idx = list(add_label_dict.keys())
    for i in range(len(batch_indices)):
        if i in add_certain_idx:
            psudo_labels[i] = add_label_dict[i]
            certain_idx.append(i)
        else:
            if probabilities[i][0] > 0.5:
                psudo_labels[i] = 0
                if probabilities[i][0] > threshold:
                    certain_idx.append(i)
            else:
                if probabilities[i][1] > 0.5:
                    psudo_labels[i] = 1
                    if probabilities[i][1] > threshold:
                        certain_idx.append(i)
                else:
                    bias_idx.append(i)
    return psudo_labels, bias_idx, certain_idx


def calculate_entropy(prob):
    entropy = -prob * np.log(prob) - (1 - prob) * np.log(1 - prob)
    return entropy


def evalution(ip_label, val_idx, predicted_labels, probabilities, name):
    predicted_labels = torch.tensor(predicted_labels)
    probabilities = torch.tensor(probabilities)
    accuracy = accuracy_score(ip_label[val_idx].cpu(), predicted_labels.cpu())
    tn, fp, fn, tp = confusion_matrix(ip_label[val_idx].cpu(), predicted_labels.cpu()).ravel()
    Auc = roc_auc_score(ip_label[val_idx].cpu().numpy(), probabilities[:, 1].cpu())
    precision2, recall2, thresholds = precision_recall_curve(ip_label[val_idx].cpu().numpy(), probabilities[:, 1].cpu())
    prc_auc = auc(recall2, precision2)
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    FPR = fp / (fp + tn)
    FNR = fn / (fn + tp)
    f1 = 2 * (precision * recall) / (precision + recall)
    message = "{} TP {} | TN {} | FP {} | FN {} | F1 {:.4f} | prc_auc {} | AUC {:.4f} " \
              "| ACC {:.4f} | PRE {:.4f} | REC {:.4f} | FPR {:.4f} | FNR {:.4f}".format(name, tp, tn, fp, fn, f1, round(prc_auc, 4),
                                                                           Auc, accuracy, precision, recall, FPR, FNR)
    append_message_to_csv(tp, tn, fp, fn, f1, prc_auc, Auc, accuracy, precision, recall, FPR, FNR, name+'.csv')
    return message


def label_generation(model_path, graph, ip_feature, ip_label, ip_pred_label, add_label_dict, idx, number):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    pretrained_model_state_dict = torch.load(model_path)
    args = get_args()
    label_max = 2
    node_num = graph.shape[0]
    feat_size = ip_feature.size(1)
    model = sampleGCN(feat_size, label_max, args.hidden_dim, args.step_num,
                      graph, ip_feature, args.sample_scope, args.sample_num,
                      args.nonlinear, args.dropout, args.weight_decay,
                      residual_ratio=args.residual_ratio,
                      num=number)
    edge = torch.ones(graph.shape[0] + 1, args.sample_scope, dtype=torch.float, device=device)
    edge.requires_grad = False
    weight = torch.zeros(node_num + 1, args.sample_scope, dtype=torch.float)
    sampleScope(args.sample_scope, graph, edge, weight)
    pretrained_model_state_dict['edge'] = edge
    model.load_state_dict(pretrained_model_state_dict)
    model.device = device
    model = model.to(device)
    num_classes = 2
    ip_feature = ip_feature.cpu().numpy()
    ip_feature = torch.tensor(ip_feature).to(device)
    ip_label = torch.tensor(ip_label).to(device)
    # ip_label = ip_label.cpu().numpy()
    model.eval()
    all_idx = idx['all']
    with torch.no_grad():
        all_result = model(all_idx)
    prob = torch.softmax(all_result, dim=1)

    nx_graph = nx.from_scipy_sparse_array(graph, create_using=nx.DiGraph())
    edge_index = torch.tensor(list(nx_graph.edges)).t().contiguous()
    data = Data(x=ip_feature, edge_index=edge_index, y=ip_label)
    degrees = dict(nx_graph.degree())
    # Calculate the average degree
    average_degree = sum(degrees.values()) / len(nx_graph)
    # num_components = nx.number_connected_components(nx_graph)
    # Calculate the probability of node classification
    all_probabilities = nn.functional.softmax(all_result, dim=1).cpu()
    all_probabilities = torch.clamp(all_probabilities, min=1e-7, max=1 - 1e-7)
    all_predicted_labels = torch.argmax(all_probabilities, dim=1).cpu()
    # Calculate the average confidence
    average_confidence = torch.mean(torch.max(all_probabilities, dim=1)[0])

    # weight_RF = np.power(average_confidence, 2)
    weight_RF = average_confidence
    print('average_confidence:', average_confidence)
    print('average_degree:', average_degree)
    # print('num_components:', num_components)
    threshold = average_confidence
    pseudo_labels, bias_idx, certain_idx = labels_predicted(all_idx, all_probabilities, threshold, add_label_dict)
    message_1 = evalution(ip_label, all_idx, all_predicted_labels, prob, 'dataset' + 'non_corrected_result')
    print(message_1)

    random_forest = RandomForestClassifier(n_estimators=100)
    # random_forest = xgb.XGBClassifier(learning_rate=0.1, n_estimators=100, max_depth=20)
    # Training and prediction using random forests
    RF_certain_idx = certain_idx[:]
    ip_feature_cpu = ip_feature[RF_certain_idx].cpu().numpy()
    ip_label_cpu = ip_label[RF_certain_idx].cpu().numpy()
    random_forest.fit(ip_feature_cpu, ip_label_cpu)
    ip_feature_cpu = ip_feature[all_idx].cpu().numpy()
    RF_labels = random_forest.predict_proba(ip_feature_cpu)
    RF_predicted_labels = np.argmax(RF_labels, axis=1)
    RF_prop = np.max(RF_labels, axis=1)
    message_RF = evalution(ip_label, all_idx, RF_predicted_labels, RF_labels, 'RF_result')
    print(message_RF)

    mask_matrix = np.zeros(len(pseudo_labels), dtype=bool)
    mask_matrix[certain_idx] = True
    mask_tensor = torch.BoolTensor(mask_matrix)

    post = CorrectAndSmooth(num_correction_layers=100,
                            correction_alpha=0.90,
                            num_smoothing_layers=100,
                            smoothing_alpha=0.90,
                            autoscale=True,
                            scale=15.)
    y_train = torch.index_select(torch.tensor(ip_label).to('cpu'), 0, torch.tensor(certain_idx).to('cpu'))
    y_true = torch.nn.functional.one_hot(y_train, num_classes).to(torch.float64)
    print('Correct and smooth...', flush=True)
    y_soft = post.correct(torch.tensor(RF_labels), y_true, mask_tensor, data.edge_index)
    y_soft = post.smooth(y_soft, y_true, mask_tensor, data.edge_index)
    probabilities = torch.softmax(y_soft, dim=1)
    y_pred = y_soft.argmax(dim=-1, keepdim=True)
    print('Done!', flush=True)
    y_pred = y_pred.squeeze(dim=1)
    message_4 = evalution(ip_label, all_idx, y_pred, probabilities, 'C&S_result')
    print(message_4)

    error_list = []
    RF_certain_list = []
    RF_positive_num = np.count_nonzero(RF_predicted_labels == 1)
    CS_positive_num = y_pred.tolist().count(1)
    if RF_positive_num > 5 * CS_positive_num:
        for i, label in enumerate(RF_predicted_labels):
            if label == 1:
                error_list.append(i)
            else:
                RF_certain_list.append(i)
    else:
        for i, label in enumerate(RF_predicted_labels):
            if label == 0:
                error_list.append(i)
            else:
                RF_certain_list.append(i)

    for i in error_list:
        RF_predicted_labels[i] = y_pred[i]
        RF_labels[i] = probabilities[i]
    message_3 = evalution(ip_label, all_idx, RF_predicted_labels, RF_labels, 'RF+C&S_result')
    print(message_3)

    XGBoost_positive = []
    RF_positive = []
    for i in range(len(RF_predicted_labels)):
        if ip_pred_label[i] == 1:
            XGBoost_positive.append(i)
        if RF_predicted_labels[i] == 1:
            RF_positive.append(i)
    for i in XGBoost_positive:
        RF_predicted_labels[i] = ip_pred_label[i]
        # RF_labels[i] = probabilities[i]

    message_3 = evalution(ip_label, all_idx, RF_predicted_labels, RF_labels,
                          'RF+C&S+XGBoost_result')
    print(message_3)

    RF_idx = RF_predicted_labels[:]
    correct_list = []
    for i in range(len(RF_idx)):
        if RF_idx[i] == 1:
            RF_idx[i] = ip_label[i]
            correct_list.append(i)
    print('correct num = ', len(correct_list))
    output_data = {
        'correct num': [len(correct_list)],
        'ratio': [len(correct_list)/len(RF_idx)]
    }

    output_df = pd.DataFrame(output_data)
    csv_file = os.path.join("result", 'pseudo_correct_result_num.csv')
    if not os.path.exists(csv_file):
        output_df.to_csv(csv_file, index=True)
    else:
        existing_output_df = pd.read_csv(csv_file)
        combined_output_df = existing_output_df.append(output_df, ignore_index=True)
        combined_output_df.to_csv(csv_file, index=False)

    message_4 = evalution(ip_label, all_idx, RF_idx, RF_labels, 'pseudo_correct_result')
    print(message_4)
    set1 = set(add_label_dict.keys())
    set2 = set(correct_list)
    merged_set = set1.union(set2)
    real_list = list(merged_set)

    certain_label = []
    for i in real_list:
        certain_label.append(ip_label[i].item())

    return torch.LongTensor(RF_idx), real_list, certain_label

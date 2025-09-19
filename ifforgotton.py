import torch
import torch.nn as nn
from args import get_args
from model import sampleGCN
import numpy as np
from sample import sampleScope
from utils import load_data, append_message_to_csv
import os
from sklearn.metrics import confusion_matrix, precision_recall_curve, f1_score, roc_auc_score, auc


def forget(model_path, graph, ip_feature, ip_label, idx, number):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    pretrained_model_state_dict = torch.load(model_path)
    args = get_args()
    label_max = 2
    node_num = graph.shape[0]
    feat_size = ip_feature.size(1)
    model = sampleGCN(feat_size, label_max, args.hidden_dim, args.step_num,
                      graph, ip_feature, args.sample_scope, args.sample_num,
                      args.nonlinear, args.dropout, args.weight_decay,
                      residual_ratio=0.2,
                      num=number)
    edge = torch.ones(graph.shape[0] + 1, args.sample_scope, dtype=torch.float, device=device)
    edge.requires_grad = False  # 显式关闭梯度（可选，默认False）
    weight = torch.zeros(node_num + 1, args.sample_scope, dtype=torch.float)
    sampleScope(args.sample_scope, graph, edge, weight)
    pretrained_model_state_dict['edge'] = edge
    model.load_state_dict(pretrained_model_state_dict)
    model.device = device
    model = model.to(device)
    model.eval()
    all_idx = idx['all']
    with torch.no_grad():
        all_result = model(all_idx)
    y_true = ip_label[all_idx].to('cpu')
    y_true = y_true.to('cpu')
    output = all_result.to('cpu')
    probabilities = torch.softmax(output, dim=1)
    y_pred = torch.argmax(output, dim=1).to('cpu')
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    y_true_array = y_true.detach().numpy()
    precision2, recall2, thresholds = precision_recall_curve(y_true, probabilities[:, 1])
    f1 = 2 * (precision * recall) / (precision + recall)
    prc_auc = auc(recall2, precision2)
    if len(np.unique(y_true_array)) >= 2:
        Auc = roc_auc_score(y_true, probabilities[:, 1])
    else:
        Auc = 0.0
    accuracy = (tp + tn) / (tn + fp + fn + tp)
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    FPR = fp / (fp + tn)
    FNR = fn / (fn + tp)
    csv_file = 'model_forget.csv'
    append_message_to_csv(tp, tn, fp, fn, f1, prc_auc, Auc, accuracy, precision, recall, FPR, FNR, csv_file)
    message = "| TP {} | TN {} | FP {} | FN {} | F1 {:.4f} | prc_auc {} | AUC {:.4f} " \
              "| ACC {:.4f} | PRE {:.4f} | REC {:.4f} | FPR {:.4f} | FNR {:.4f}"\
        .format(tp, tn, fp, fn, f1, round(prc_auc, 4), Auc, accuracy, precision, recall, FPR, FNR)
    print(message)


def forgotton():
    args = get_args()
    filename = args.dataset
    # the seed model
    n = args.snap_num
    for i in range(1, n+1):
        for j in range(1, n+1):
            modelpath = os.path.join('model', 'best_model' + str(i) + '.pth')
            graph, ip_feature, ip_label, ip_label_num, idx, ip_mapping = load_data(filename, str(j))
            print('model' + str(i) + ' in dataset' + str(j))
            forget(modelpath, graph, ip_feature, ip_label, idx, str(i))
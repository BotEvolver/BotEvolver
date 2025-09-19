from math import sqrt
from model import sampleGCN
import warnings
from utils import append_message_to_csv
import os
import json
import pickle
import random
import heapq
import numpy as np
import torch
import torch.optim as optim
from sklearn.metrics import confusion_matrix, precision_recall_curve, auc, roc_auc_score
from collections import defaultdict
from operator import itemgetter
from time import perf_counter


warnings.filterwarnings('ignore')
# Set random seed
torch.manual_seed(0)
random.seed(0)
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def train_model(model, labels, buffer_nodes, idx, args, num, device):

    buffer_loss_weight = 1 / (1 - len(buffer_nodes)/len(labels)) if len(labels) > len(buffer_nodes) else 1.0
    positive_num = sum(1 for node in buffer_nodes if labels[int(node)] == 0)
    negative_num = len(buffer_nodes) - positive_num

    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    start_time = perf_counter()
    patient = 0
    best_acc, best_pre, best_f1, best_rec = 0.0, 0.0, 0.0, 0.0

    val_idx = idx["val"].cpu()
    train_idx = idx["train"].cpu()
    positive_idx = idx["positive"].cpu().detach().numpy()
    negative_idx = idx["negative"].tolist()
    random.shuffle(negative_idx)
    random.shuffle(train_idx)
    random.shuffle(positive_idx)

    folder_path = "database"
    os.makedirs(folder_path, exist_ok=True)

    best_samplenodes_pkl = os.path.join(folder_path, f'best_samplenodes_{num}.pkl')
    best_sampleadj_pkl = os.path.join(folder_path, f'best_sampleadj_{num}.pkl')
    best_node_loss_pkl = os.path.join(folder_path, f'best_node_loss_{num}.pkl')

    model_save_dir = "model"
    os.makedirs(model_save_dir, exist_ok=True)
    best_model_path = os.path.join(model_save_dir, f'best_model_{num}.pth')


    current_subgraph_nodes = {}
    current_subgraph_adj = {}
    current_loss_dict = {}

    for s in range(args.epochs):
        total_train_loss = 0.0
        total_sample_loss = 0.0
        current_subgraph_nodes.clear()
        current_subgraph_adj.clear()
        current_loss_dict.clear()
        reture_idx = []  # Difficult Sample Index

        random.shuffle(positive_idx)

        for b in range(positive_idx.shape[0] // args.batch_size):
            positive_node_num = 0
            negative_node_num = 0
            positive_nodes = positive_idx[b * args.batch_size: (b + 1) * args.batch_size]
            batch_idx = []
            batch_idx.extend(reture_idx)
            for i in positive_nodes:
                if i in buffer_nodes:
                    positive_node_num = positive_node_num + 1
            sample_size = args.batch_size
            sampled_indices = random.sample(negative_idx, sample_size)
            for i in sampled_indices:
                if i in buffer_nodes:
                    negative_node_num = negative_node_num + 1
            batch_idx.extend(sampled_indices)
            batch_idx.extend(positive_nodes)
            batch_idx = list(set(batch_idx))
            random.shuffle(batch_idx)
            node_num = positive_node_num + negative_node_num
            batch_loss_weight = (node_num * (buffer_loss_weight - 1) + len(batch_idx)) / len(batch_idx)


            model.train()
            optimizer.zero_grad()
            output = model(batch_idx).cpu()
            true = labels[batch_idx].cpu()

            current_subgraph_nodes[b] = model.nodes
            current_subgraph_adj[b] = model.adj

            loss_each, train_loss = model.calc_loss(output, true)
            for i, node in enumerate(batch_idx):
                current_loss_dict[str(node)] = loss_each[i].item()

            le = int(0.5 * len(batch_idx))
            top_item = heapq.nlargest(le, current_loss_dict.items(), key=itemgetter(1))
            reture_idx = [int(k) for k, _ in top_item]

            train_loss = batch_loss_weight * train_loss
            total_train_loss += train_loss.item()
            train_loss.backward(retain_graph=True)

            chain_grad = model.X1.grad if hasattr(model, 'X1') else None
            if chain_grad is not None:
                sample_loss = batch_loss_weight * model.sample_loss(chain_grad.detach())
                total_sample_loss += sample_loss.item()
                sample_loss.backward()
            optimizer.step()
            torch.cuda.empty_cache()


        with torch.no_grad():
            model.eval()
            output = model(val_idx).to(device)
            probabilities = torch.softmax(output, dim=1)
            average_confidence = torch.mean(torch.max(probabilities, dim=1).values).item()
            val_true = labels[val_idx].to(device)
            _, val_loss = model.calc_loss(output, val_true)

            y_pred = torch.argmax(output, dim=1).cpu()
            y_true = val_true.cpu()
            tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
            accuracy = (tp + tn) / (tn + fp + fn + tp) if (tn + fp + fn + tp) > 0 else 0.0
            Auc = roc_auc_score(y_true, probabilities[:, 1].cpu()) if len(np.unique(y_true)) >= 2 else 0.0
            precision2, recall2, _ = precision_recall_curve(y_true, probabilities[:, 1].cpu())
            prc_auc = auc(recall2, precision2)

            log_msg = (f"Epoch {s+1:04d} | Train Loss {total_train_loss:.4f} | Sample Loss {total_sample_loss:.4f} | "
                       f"Avg Confidence {average_confidence:.4f} | TP {tp} | TN {tn} | FP {fp} | FN {fn} | "
                       f"F1 {f1:.4f} | PRC-AUC {prc_auc:.4f} | AUC {Auc:.4f} | ACC {accuracy:.4f} | "
                       f"PRE {precision:.4f} | REC {recall:.4f}")
            print(log_msg)

        current_perf = precision + accuracy + f1 + recall
        best_perf = best_pre + best_acc + best_f1 + best_rec
        if current_perf > best_perf:
            best_acc, best_pre, best_f1, best_rec = accuracy, precision, f1, recall
            best_model = model.state_dict()
            X1 = best_model.pop('X1') if 'X1' in best_model else None
            torch.save(best_model, best_model_path)

            with open(best_samplenodes_pkl, 'wb') as f:
                pickle.dump(current_subgraph_nodes, f)
            with open(best_sampleadj_pkl, 'wb') as f:
                pickle.dump(current_subgraph_adj, f)
            with open(best_node_loss_pkl, 'wb') as f:
                pickle.dump(current_loss_dict, f)

            print(f"Epoch {s+1}: model update")
            patient = 0
        else:
            patient += 1
            if patient >= args.early_stopping:
                print(f"Early stopping trigger: The performance of consecutive {patient} rounds does not improve, stop training.")
                break

    train_time = perf_counter() - start_time
    print(f"Training completed, total time: {train_time:.2f} seconds, best model and subgraph saved to {model_save_dir}/{folder_path}")
    return train_time, X1


def test_model(pretrained_model_state_dict, feat_size, label_max, graph, ip_feature, ip_label, idx, args, number):
    model = sampleGCN(feat_size, label_max, args.hidden_dim, args.step_num,
                      graph, ip_feature, args.sample_scope, args.sample_num,
                      args.nonlinear, args.dropout, args.weight_decay,
                      residual_ratio=0.2,
                      num=number)
    start_time = perf_counter()
    test_idx = idx["all"].cpu()
    model.load_state_dict(pretrained_model_state_dict)
    model.device = device
    model = model.to(device)
    model.eval()

    with torch.no_grad():
        output = model(test_idx)
    probabilities = torch.softmax(output, dim=1)
    y_pred = torch.argmax(output, dim=1).to('cpu')
    y_true = ip_label[test_idx].to('cpu')
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    y_true_array = y_true.detach().numpy()
    precision2, recall2, thresholds = precision_recall_curve(y_true, probabilities[:, 1].to('cpu'))
    prc_auc = auc(recall2, precision2)
    f1 = 2 * (precision * recall) / (precision + recall)
    if len(np.unique(y_true_array)) >= 2:
        Auc = roc_auc_score(y_true, probabilities[:, 1].to('cpu'))
    else:
        Auc = 0.0
    accuracy = (tp + tn) / (tn + fp + fn + tp)
    FPR = fp / (fp + tn)
    FNR = fn / (fn + tp)
    append_message_to_csv(tp, tn, fp, fn, f1, prc_auc, Auc, accuracy, precision, recall, FPR, FNR, 'test_result.csv')
    message = "test: TP {} | TN {} | FP {} | FN {} | F1 {:.4f} | prc_auc {} | AUC {:.4f} " \
              "| ACC {:.4f}| PRE {:.4f} | REC {:.4f} | FPR {:.4f} | FNR {:.4f}" \
        .format(tp, tn, fp, fn, f1, round(prc_auc, 4), Auc, accuracy, precision, recall, FPR, FNR)
    print(message)
    test_time = perf_counter() - start_time
    return accuracy, test_time


def run_gnn(device, args, graph, features, feat_size, labels, label_max, idx, buffer_nodes, number, trial):
    seed = random.randint(0, 9999)
    random.seed(seed)
    total_acc = 0
    total_acc2 = 0
    total_train_time = 0
    total_test_time = 0
    model_save_path = os.path.join('model', f'best_model_{number}.pth')

    test_idx = idx["test"].to(device)
    test_labels = labels[test_idx].to(device)

    for _ in range(trial):
        model = sampleGCN(feat_size, label_max, args.hidden_dim, args.step_num,
                          graph, features, args.sample_scope, args.sample_num,
                          args.nonlinear, args.dropout, args.weight_decay,
                          residual_ratio=args.residual_ratio,
                          num=number).to(device)
        model.device = device

        train_time, X1 = train_model(model, labels, buffer_nodes, idx, args, number, device)
        total_train_time = total_train_time + train_time
        pretrained_model_state_dict = torch.load(model_save_path)
        accuracy, test_time = test_model(pretrained_model_state_dict, feat_size, label_max, graph, features, labels,
                                         idx, args, number)
        total_acc = total_acc + accuracy
        total_acc2 = total_acc2 + accuracy ** 2
        total_test_time = total_test_time + test_time
        del model
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    total_acc = total_acc / trial
    total_acc2 = sqrt(total_acc2 / trial - total_acc ** 2)
    total_train_time = total_train_time / trial
    total_test_time = total_test_time / trial
    message = "Train time: {:.4f},\tTest time: {:.4f},\tAccuracy: {:.4f},\tstd: {:.8f}" \
        .format(total_train_time, total_test_time, total_acc, total_acc2)
    print(message)




def calculate_average(lst):
    if len(lst) == 0:
        return None
    total = sum(lst)
    average = total / len(lst)
    return average

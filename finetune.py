import torch
import torch.nn as nn
from model import sampleGCN
from training import train_model, test_model
from math import sqrt
import random
from sample import sampleScope
from args import get_args
import os
import numpy as np


def split_dataset(labels, device):
    all_idx = []
    train_idx = []
    train_positive = []
    train_negative = []
    for i in range(len(labels)):
        all_idx.append(i)
        train_idx.append(i)
    random.shuffle(all_idx)
    random.shuffle(train_idx)
    val_idx = all_idx
    test_idx = all_idx
    for i in range(len(train_idx)):
        if labels[train_idx[i]] == 0:
            train_positive.append(train_idx[i])
        if labels[train_idx[i]] == 1:
            train_negative.append(train_idx[i])
    idx = {"train": torch.LongTensor(train_idx).to(device), "val": torch.LongTensor(val_idx).to(device),
           "test": torch.LongTensor(test_idx).to(device), "positive": torch.LongTensor(train_positive).to(device),
           "negative": torch.LongTensor(train_negative).to(device), "all": torch.LongTensor(all_idx).to(device)}
    return idx


def finetunemodel(device, args, graph, features, psudo_labels, buffer_nodes, trial, number):
    pretrained_model_state_dict = torch.load(os.path.join('model', 'best_model' + number+'.pth'))
    label_max = 2
    node_num = graph.shape[0]
    feat_size = features.size(1)
    edge = torch.ones(graph.shape[0] + 1, args.sample_scope, dtype=torch.float, device=device)
    edge.requires_grad = False
    weight = torch.zeros(node_num + 1, args.sample_scope, dtype=torch.float)
    sampleScope(args.sample_scope, graph, edge, weight)
    pretrained_model_state_dict['edge'] = edge
    idx = split_dataset(psudo_labels, device)
    for _ in range(trial):
        model = sampleGCN(feat_size, label_max, args.hidden_dim, args.step_num,
                          graph, features, args.sample_scope, args.sample_num,
                          args.nonlinear, args.dropout, args.weight_decay,
                          residual_ratio=args.residual_ratio,
                          num=str(int(number)+1))
        model.load_state_dict(pretrained_model_state_dict)
        model = model.to(device)
        model.device = device
        train_time, _ = train_model(model, torch.LongTensor(psudo_labels), buffer_nodes, idx, args,
                                    str(int(number) + 1), device)
        model_state_dict = torch.load(os.path.join('model', 'best_model' + str(int(number) + 1) + '.pth'))
        accuracy, test_time = test_model(model_state_dict, feat_size, label_max, graph, features,
                                         torch.LongTensor(psudo_labels), idx, args, number)


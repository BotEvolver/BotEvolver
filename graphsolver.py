import pickle
import json
import random
from subbotnetdatabase import mapping_generation, has_shared_nodes
import torch
import scipy.sparse as sp
import networkx as nx
from args import get_args
import numpy as np
import os


def select_and_merge_subgraphs(subgraph_dict, graph, mode, num, feature_dict, label_dict, raw_subgraphs):
    print('all graph_num:', len(subgraph_dict))
    key_list = []
    for key in subgraph_dict:
        if has_shared_nodes(subgraph_dict[key], graph):
            key_list.append(key)
    final = key_list
    print('final graph_num:', len(final))
    merge_graphs = []
    mapping = {}
    if mode == 'NO':
        for key in final:
            add_graph = subgraph_dict[key].copy()
            add_graph.remove_edges_from(list(add_graph.edges))
            merge_graphs = merge_graphs + [add_graph]
    if mode == 'GO':
        used_labels = set()
        i = 0
        for key in final:
            add_graph = subgraph_dict[key].copy()
              # Store the mapping between new and old tags
            for node in add_graph.nodes:
                old_label = node
                new_label = str(i+1)  # Generate a random label
                mapping[old_label] = new_label
                used_labels.add(new_label)
                i = i+1
            H = nx.relabel_nodes(add_graph, mapping)
            raw_subgraphs[key] = H
            merge_graphs.append(H)
        for old_key, new_key in mapping.items():
            if old_key in feature_dict:
                feature_dict[new_key] = feature_dict.pop(old_key)
                label_dict[new_key] = label_dict.pop(old_key)
    if mode == 'GC':
        merge_graphs = [subgraph_dict[key] for key in final]
    if mode == 'None':
        merge_graphs = []
        final = []
    graph_list = [graph] + merge_graphs
    merged_graph = nx.compose_all(graph_list)
    return merged_graph, final, mapping, feature_dict, label_dict, raw_subgraphs


def are_graphs_equal(graph1, graph2):
    nodes1 = set(graph1.nodes)
    nodes2 = set(graph2.nodes)
    edges1 = set(graph1.edges)
    edges2 = set(graph2.edges)
    if nodes1 == nodes2 and edges1 == edges2:
        return True
    return False


def graphs_share_nodes(graph1, graph2):
    nodes1 = set(graph1.nodes())
    nodes2 = set(graph2.nodes())
    return len(nodes1.intersection(nodes2)) > 0


def solver(graph0, ip_feature0, ip_label0, ip_pred_label0, ip_mapping0, ii):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    args = get_args()
    with open(os.path.join("database", 'botnetdatabase.pkl'), 'rb') as pkl_file:
        raw_subgraphs = pickle.load(pkl_file)
    feature_dict = {}
    label_dict = {}
    real_label_dict = {}
    with open(os.path.join("database", "database_feature.json"), "r") as json_file_2:
        for line in json_file_2:
            json_data = json.loads(line)
            feature_dict.update(json_data)
    with open(os.path.join("database", "database_label.json"), "r") as json_file_3:
        for line in json_file_3:
            json_data = json.loads(line)
            label_dict.update(json_data)
    with open(os.path.join("database", "real_database_label.json"), "r") as json_file_4:
        for line in json_file_4:
            json_data = json.loads(line)
            real_label_dict.update(json_data)
    print('finish loading')
    new_mapping = {}
    graph1 = nx.from_scipy_sparse_array(graph0, create_using=nx.DiGraph())
    for key in ip_mapping0.keys():
        new_mapping[int(key)] = ip_mapping0[key]
    reversed_new_mapping = {value: key for key, value in new_mapping.items()}
    G = nx.relabel_nodes(graph1, new_mapping)

    # chooes sub-graphs in the new botnetdatabase, and make graph0 be a connected graph
    graphs1, one_list, add_mapping, feature_dict, label_dict, raw_subgraphs = \
        select_and_merge_subgraphs(raw_subgraphs, G, args.mode, ii, feature_dict, label_dict, raw_subgraphs)
    # the nodes chosen from the new botnetdatabase, and the new graph which is connected
    # for value in add_mapping.values():
    #     reversed_new_mapping[value] = len(reversed_new_mapping)
    add_subgraphs = {}
    for i in one_list:
        add_subgraphs[i] = raw_subgraphs[i]
    unique_nodes = set()
    for matrix in add_subgraphs.values():
        unique_nodes.update(list(matrix.nodes))
    unique_nodes_list = list(unique_nodes)

    # unique_mapping is for the chosen nodes added to the graph
    new_node_list = []
    repeat_node_list = []
    for node in unique_nodes_list:
        if node not in reversed_new_mapping.keys():
            new_node_list.append(node)
        else:
            repeat_node_list.append(node)
    ip_feature_new = ip_feature0.clone()
    ip_label_new = ip_label0.clone()
    ip_pred_label_new = ip_pred_label0.clone()
    buffer_nodes = []
    add_label_dict = {}
    for node in repeat_node_list:
        ip_feature_new[reversed_new_mapping[node]] = torch.tensor(feature_dict[node]).to(device)
        ip_label_new[reversed_new_mapping[node]] = torch.tensor(label_dict[node]).to(device)
        ip_pred_label_new[reversed_new_mapping[node]] = torch.tensor(label_dict[node]).to(device)
        buffer_nodes.append(reversed_new_mapping[node])
        add_label_dict[reversed_new_mapping[node]] = label_dict[node]

    for node in new_node_list:
        feature = torch.tensor(feature_dict[node]).to(device)  # 转换为张量
        feature = feature.unsqueeze(0)  # 在第0维添加一个维度，变为1x6
        ip_feature_new = torch.cat((ip_feature_new, feature), dim=0)
        label = torch.tensor(label_dict[node]).to(device)  # 转换为张量
        label = label.unsqueeze(0)  # 在第0维添加一个维度，变为1x1
        ip_label_new = torch.cat((ip_label_new, label), dim=0)
        ip_pred_label_new = torch.cat((ip_pred_label_new, label), dim=0)
        new_mapping[len(ip_feature_new) - 1] = node
        buffer_nodes.append(len(ip_feature_new) - 1)
        add_label_dict[len(ip_feature_new) - 1] = label_dict[node]
    # idx = split_dataset(torch.LongTensor(ip_label0), device)
    idx = {}
    idx['all'] = []
    for i in range(len(ip_feature_new)):
        idx['all'].append(i)
    # get the new graph, feature_dict, label_dict, mapping and idx, which is needed by the model
    r_new_mapping = {value: key for key, value in new_mapping.items()}
    nx_graph = nx.relabel_nodes(graphs1, r_new_mapping)
    edge = nx_graph.edges()
    rows = []
    cols = []
    for k in edge:
        rows.append(k[0])
        cols.append(k[1])
    values = np.ones(len(rows), dtype=int)
    graph_shape = np.array([nx_graph.number_of_nodes(), nx_graph.number_of_nodes()])
    graphs2 = sp.csr_matrix((values, (rows, cols)), shape=graph_shape)

    return graphs2, ip_feature_new, ip_label_new, ip_pred_label_new, \
           add_label_dict, new_mapping, buffer_nodes, idx, raw_subgraphs

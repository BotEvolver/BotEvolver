import torch
import torch.nn as nn
from args import get_args
from model import sampleGCN
import json
import pickle
from pseudolabel import evalution
import networkx as nx
from sample import sampleScope
import os
from collections import defaultdict
from sklearn.metrics import accuracy_score
import heapq
from operator import itemgetter
import json
import os
import pickle
from multiprocessing import Pool
from collections import defaultdict


def build_neighbor_map(original_adj, original_nodes):
    neighbor_map = defaultdict(set)
    for batch_id, batch_adj_dict in original_adj.items():
        batch_nodes = original_nodes[batch_id]
        for layer in batch_adj_dict:
            in_nodes = [int(node) for node in batch_nodes[layer]]
            adj_list = batch_adj_dict[layer]
            for i, parent_node in enumerate(in_nodes):
                neighbors = [int(neigh) for neigh in adj_list[i]]
                neighbor_map[parent_node].update(neighbors)
    return neighbor_map


def process_single_node(args):
    target_node, neighbor_map, step_num = args
    current_subgraph = {target_node}
    for _ in range(step_num):
        next_neighbors = set()
        for node in current_subgraph:
            next_neighbors.update(neighbor_map.get(node, set()))
        current_subgraph.update(next_neighbors)
    return (target_node, list(current_subgraph))


def get_graph(adjpath, nodespath, nodes, num, args):

    def load_data(path):
        if path.endswith('.pkl'):
            with open(path, 'rb') as f:
                return pickle.load(f)
        else:
            with open(path, 'r') as f:
                return json.load(f)

    original_adj = load_data(adjpath)
    original_nodes = load_data(nodespath)

    unique_nodes = list(set(nodes))
    if not unique_nodes:
        print("Warning: Target node list is empty, no subgraph to build")
        return

    neighbor_map = build_neighbor_map(original_adj, original_nodes)

    task_args = [
        (node, neighbor_map, args.step_num)
        for node in unique_nodes
    ]

    with Pool(processes=min(os.cpu_count(), len(unique_nodes))) as pool:
        results = pool.map(process_single_node, task_args)

    graph_int = dict(results)

    output_dir = "database"
    os.makedirs(output_dir, exist_ok=True)

    pkl_path = os.path.join(output_dir, f'best_samplegraph_{num}.pkl')
    with open(pkl_path, 'wb') as f:
        pickle.dump(graph_int, f)

    json_path = os.path.join(output_dir, f'best_samplegraph_{num}.json')
    with open(json_path, 'w') as f:
        for node, subgraph in graph_int.items():
            json.dump({str(node): subgraph}, f)
            f.write('\n')

    print(f"Subgraph construction is completed, and {len(unique_nodes)} target nodes are processed, saved in{output_dir}")


def check_list_less_than(lst, num):
    return all(x < num for x in lst)


def has_shared_nodes(graph1, graph2):
    nodes1 = set(graph1.nodes())
    nodes2 = set(graph2.nodes())
    shared_nodes = nodes1 & nodes2
    if shared_nodes:
        return True
    else:
        return False


def compressdatabase(graph_dict):
    merged_graph = nx.Graph()
    components_dict = {}
    merged_edges = set()
    for graph in graph_dict.values():
        merged_edges.update(graph.edges())
    merged_graph.add_edges_from(merged_edges)
    components = list(nx.connected_components(merged_graph))
    for i, component in enumerate(components):
        sub_graphs = merged_graph.subgraph(component)
        components_dict[i] = sub_graphs
    return components_dict


def correct_predictions(label_dict1, predict_label_dict):
    corrected_count = 0
    y_true = list(label_dict1.values())
    y_pred = list(predict_label_dict.values())
    accuracy = accuracy_score(y_true, y_pred)
    for key in label_dict1:
        if predict_label_dict[key] == 1:
            predict_label_dict[key] = label_dict1[key]
            corrected_count = corrected_count + 1
    print('accuracy:', accuracy)
    return predict_label_dict, corrected_count


def replace_keys(dictionary_a, dictionary_b):
    new_dictionary = {}
    for key, value in dictionary_a.items():
        new_key = dictionary_b[int(key)]
        if new_key is not None:
            new_dictionary[new_key] = value
        else:
            new_dictionary[key] = value
    return new_dictionary


def mapping_generation(row_mapping, new_mapping, raw_subgraphs, feature_dict, label_dict, real_label_dict):
    print('start mapping generation...')
    merged_mapping = {}
    n_mapping = {}
    for key, value in new_mapping.items():
        merged_mapping[key] = value
    reversed_new_mapping = {value: key for key, value in new_mapping.items()}
    existing_values = set(merged_mapping.values())
    for key, value in row_mapping.items():
        if value not in existing_values:
            n_mapping[int(key)] = len(merged_mapping)
            merged_mapping[str(len(merged_mapping))] = value
            existing_values.add(value)
        else:
            n_mapping[int(key)] = int(reversed_new_mapping[value])
    # key is num in row, value is num in merged
    new_feature_dict = replace_keys(feature_dict, n_mapping)
    new_label_dict = replace_keys(label_dict, n_mapping)
    new_real_label_dict = replace_keys(real_label_dict, n_mapping)
    new_subgraphs = {}
    int_mapping = {}
    for key in n_mapping.keys():
        int_mapping[int(key)] = int(n_mapping[key])
    for key in raw_subgraphs:
        graph = raw_subgraphs[key]
        new_graph = nx.relabel.relabel_nodes(graph, int_mapping)
        new_subgraphs[key] = new_graph
    return merged_mapping, new_subgraphs, new_feature_dict, new_label_dict, new_real_label_dict


def updatedatabase(predicted_labels, nx_graph, new_mapping, ip_feature, ip_label,
                   raw_subgraphs, feature_dict, label_dict, real_label_dict, number, args):
    predict_botnet = {}
    new_dict = {}
    new_feature_dict = {}
    new_label_dict = {}
    loss_dict = {}
    original_dict = {}
    reversed_new_mapping = {value: key for key, value in new_mapping.items()}
    with open(os.path.join("database", 'best_node_loss' + str(number) + '.json'), "r") as json_file:
        for line in json_file:
            json_data = json.loads(line)
            loss_dict.update(json_data)
    le = int(args.ratio * len(loss_dict))
    top_item = heapq.nlargest(le, loss_dict.items(), key=itemgetter(1))
    im_dict = dict(top_item)
    negative_nodes = []
    for i in range(len(predicted_labels)):
        if predicted_labels[i] == 1:
            negative_nodes.append(i)
    nodes = negative_nodes.copy()
    for key, value in im_dict.items():
        nodes.append(int(key))
    nodes = list(set(nodes))

    get_graph(os.path.join('database', 'best_sampleadj' + str(number) + '.json'),
              os.path.join('database', 'best_samplenodes' + str(number) + '.json'), nodes, number, args)

    with open(os.path.join("database", 'best_samplegraph' + str(number) + '.json'), "r") as json_file:
        for line in json_file:
            json_data = json.loads(line)
            original_dict.update(json_data)

    for key in original_dict:
        # Code block to execute when the conditions are satisfied
        predict_botnet[int(key)] = original_dict[key]
    # use the trained model predict the botnet node, and get the botnet sub-graph dict
    undirect_graph = nx.Graph(nx_graph)
    for key in predict_botnet:
        graph_list = predict_botnet[key]
        new_graph_list = []
        for i in graph_list:
            if i in new_mapping.keys():
                new_graph_list.append(new_mapping[i])
        if len(graph_list) == 1:
            new_subgraph = nx.ego_graph(undirect_graph, new_graph_list[0])
        else:
            new_subgraph = undirect_graph.subgraph(new_graph_list)
        new_dict[str(key)] = new_subgraph
        for nodes in new_dict[str(key)]:
            new_feature_dict[nodes] = ip_feature[reversed_new_mapping[nodes], :].tolist()
            new_label_dict[nodes] = ip_label[reversed_new_mapping[nodes]].item()
            if nodes in feature_dict.keys():
                if new_label_dict[nodes] == 0 and label_dict[nodes] == 1:
                    new_feature_dict[nodes] = feature_dict[nodes]
                    new_label_dict[nodes] = 1
                elif label_dict[nodes] == new_label_dict[nodes]:
                    new_feature_dict[nodes] = [(a + b) / 2 for a, b in
                                               zip(new_feature_dict[nodes], new_feature_dict[nodes])]

    print(len(raw_subgraphs))
    raw_subgraphs.update(new_dict)
    print(len(raw_subgraphs))
    if args.combine == True:
        new_subgraphs = compressdatabase(raw_subgraphs)
    else:
        new_subgraphs = raw_subgraphs
    print(len(new_subgraphs))
    feature_dict1 = feature_dict.copy()
    label_dict1 = label_dict.copy()
    real_label_dict1 = real_label_dict.copy()
    feature_dict1.update(new_feature_dict)
    label_dict1.update(new_label_dict)
    real_label_dict1.update(new_label_dict)
    for key in new_label_dict.keys():
        real_label_dict1[key] = ip_label[reversed_new_mapping[key]].item()
    return new_subgraphs, feature_dict1, label_dict1, real_label_dict1


def get_nodes_per_graph(subgraph_list):
    nodes_per_graph = {}
    for subgraph_dict in subgraph_list:
        for node, node_list in subgraph_dict.items():
            if node not in nodes_per_graph:
                nodes_per_graph[node] = []
            nodes_per_graph[node].extend(node_list)
    nodes_per_graph = {node: list(set(node_list)) for node, node_list in nodes_per_graph.items()}
    return nodes_per_graph


def top_n_scores(n, pN):
    lot = [(k, v) for k, v in pN.items()]  # make list of tuple from scores dict
    nl = []
    while len(lot) > 0:
        nl.append(max(lot, key=lambda x: x[1]))
        lot.remove(nl[-1])
    return nl[0:n]



def database(ip_feature, ip_label, ip_mapping, graph, idx, certain_list, certain_label, raw_subgraphs, number):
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
    # original-dict is the sub-graph dict produced in the model training
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model_path = os.path.join('model', 'best_model' + str(number) + '.pth')
    pretrained_model_state_dict = torch.load(model_path, map_location=torch.device('cpu'))
    args = get_args()
    label_max = 2
    node_num = graph.shape[0]
    feat_size = ip_feature.size(1)
    edge = torch.ones(graph.shape[0] + 1, args.sample_scope, dtype=torch.float, device=device)
    edge.requires_grad = False
    weight = torch.zeros(node_num + 1, args.sample_scope, dtype=torch.float)
    sampleScope(args.sample_scope, graph, edge, weight)
    # pretrained_model_state_dict['edge'] = edge

    model = sampleGCN(feat_size, label_max, args.hidden_dim, args.step_num,
                      graph, ip_feature, args.sample_scope, args.sample_num,
                      args.nonlinear, args.dropout, args.weight_decay,
                      residual_ratio=args.residual_ratio,
                      num=number)
    model.load_state_dict(pretrained_model_state_dict)
    model = model.to(device)
    model.device = device
    model.eval()
    all_idx = idx['all']

    with torch.no_grad():
        result = model(all_idx)
    _, predicted_labels = torch.max(result, dim=1)
    probabilities = torch.softmax(result, dim=1)
    message_0 = evalution(ip_label, all_idx, predicted_labels, probabilities, 'final_model_result')
    print(message_0)
    for i in range(len(certain_list)):
        predicted_labels[certain_list[i]] = certain_label[i]
        if certain_label[i] == 0:
            probabilities[certain_list[i], 0] = 1
            probabilities[certain_list[i], 1] = 0
        if certain_label[i] == 1:
            probabilities[certain_list[i], 0] = 0
            probabilities[certain_list[i], 1] = 1
    message_1 = evalution(ip_label, all_idx, predicted_labels, probabilities, 'corrected_finial_model_result')
    print(message_1)
    graph1 = nx.from_scipy_sparse_array(graph, create_using=nx.DiGraph())
    new_mapping = {}
    for key in ip_mapping.keys():
        new_mapping[int(key)] = ip_mapping[key]
    nx_graph = nx.relabel_nodes(graph1, new_mapping)
    predict_subgraphs_dict, predict_feature_dict, predict_label_dict, new_label_dict = updatedatabase(
        predicted_labels, nx_graph, new_mapping, ip_feature, ip_label,
        raw_subgraphs, feature_dict, label_dict, real_label_dict, number, args)
    predict_label_dict, correct_num = \
        correct_predictions(new_label_dict, predict_label_dict)
    print('correct_num:', correct_num)

    with open(os.path.join("database", 'botnetdatabase.pkl'), 'wb') as pkl_file:
        pickle.dump(predict_subgraphs_dict, pkl_file)

    with open(os.path.join("database", "database_feature") + ".json", "w") as json_file:
        for key, value in predict_feature_dict.items():
            data = {str(key): value}
            json_data = json.dumps(data)
            json_file.write(json_data + "\n")

    with open(os.path.join("database", "database_label") + ".json", "w") as json_file:
        for key, value in predict_label_dict.items():
            data = {str(key): value}
            json_data = json.dumps(data)
            json_file.write(json_data + "\n")

    with open(os.path.join("database", "real_database_label") + ".json", "w") as json_file:
        for key, value in new_label_dict.items():
            data = {str(key): value}
            json_data = json.dumps(data)
            json_file.write(json_data + "\n")

from data_processing import load_csv
from utils import load_data
from args import get_args
import networkx as nx
from pseudolabel import label_generation
from subbotnetdatabase import database, compressdatabase
from graphsolver import solver
from finetune import finetunemodel
from subbotnetdatabase import get_graph
from training import run_gnn
import json
import heapq
import time
from operator import itemgetter
import os
import pickle
import torch
from ifforgotton import forgotton
from multiprocessing import freeze_support

def main():
    args = get_args()
    filename = args.dataset
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    datapath = filename + '/combined-'
    os.makedirs("database", exist_ok=True)
    os.makedirs("model", exist_ok=True)
    os.makedirs("result", exist_ok=True)
    # the seed model
    i = 0
    n = args.snap_num
    trial = 1
    datasetpath = datapath + str(i + 1) + str('.csv')
    start_time = time.perf_counter()
    _ = load_csv(device, datasetpath, str(i + 1), filename)
    end_time = time.perf_counter()
    print(f"dataprocessing:{end_time - start_time:.6f} ms")

    graph, ip_feature, ip_label, ip_label_num, idx, ip_mapping = load_data(filename, str(i + 1))
    feat_size = ip_feature.size(1)
    buffer_nodes = []
    start_time = time.perf_counter()
    run_gnn(device, args, graph, ip_feature, feat_size, ip_label, ip_label_num, idx, buffer_nodes, str(i + 1), trial)
    end_time = time.perf_counter()
    print(f"training:{end_time - start_time:.6f} ms")

    feature_dict = {}
    label_dict = {}
    original_dict = {}
    loss_dict = {}
    new_dict = {}
    graph1 = nx.from_scipy_sparse_array(graph)
    new_mapping = {}
    for key in ip_mapping.keys():
        new_mapping[int(key)] = ip_mapping[key]
    reversed_new_mapping = {value: key for key, value in new_mapping.items()}
    nx_graph = nx.relabel_nodes(graph1, new_mapping)

    with open(os.path.join("database", 'best_node_loss' + str(i + 1)+'.json'), "r") as json_file:
        for line in json_file:
            json_data = json.loads(line)
            loss_dict.update(json_data)
    le = int(args.ratio * len(loss_dict))
    top_item = heapq.nlargest(le, loss_dict.items(), key=itemgetter(1))
    im_dict = dict(top_item)
    nodes = idx['negative'].tolist()
    negative = nodes.copy()
    for key, value in im_dict.items():
        nodes.append(int(key))
    #all negative and part of difficult positive
    nodes = list(set(nodes))
    start_time = time.perf_counter()
    get_graph(os.path.join("database", 'best_sampleadj' + str(i + 1)+'.json'), os.path.join("database", 'best_samplenodes' + str(i + 1)+'.json'), nodes, 1, args)
    end_time = time.perf_counter()
    print(f"databaseconstructing:{end_time - start_time:.6f} ms")

    with open(os.path.join("database", 'best_samplegraph' + str(i + 1)+'.json'), "r") as json_file:
        for line in json_file:
            json_data = json.loads(line)
            original_dict.update(json_data)

    merged_list = []
    for node in negative:
        lists = original_dict[str(node)]
        merged_list = merged_list + lists
    common_elements = 0

    for element in merged_list:
        if element in negative:
            common_elements += 1
    percentage = (common_elements / len(merged_list)) * 100

    print(f"the botnet IPs are {common_elements}")
    print(f"the ratio is {percentage}% ")


    for key in original_dict:
        feature_dict[new_mapping[int(key)]] = ip_feature[int(key), :]
        label_dict[new_mapping[int(key)]] = ip_label[int(key)]
        graph_list = original_dict[key]
        new_graph_list = []
        for i in graph_list:
            if i in new_mapping.keys():
                new_graph_list.append(new_mapping[i])
        if len(graph_list) == 1:
            new_subgraph = nx.ego_graph(nx_graph, new_graph_list[0])
        else:
            new_subgraph = nx_graph.subgraph(new_graph_list)
        new_dict[key] = new_subgraph
        for nodes in new_dict[key]:
            feature_dict[nodes] = ip_feature[reversed_new_mapping[nodes], :]
            label_dict[nodes] = ip_label[reversed_new_mapping[nodes]]
    print(f"there are { len(new_dict) } graphs in buffer")
    if args.combine:
        new_dict = compressdatabase(new_dict)
    with open(os.path.join("database", 'botnetdatabase.pkl'), 'wb') as pkl_file:
        pickle.dump(new_dict, pkl_file)
    with open(os.path.join("database", "database_mapping.json"), "w") as json_file:
        json.dump(ip_mapping, json_file)
    with open(os.path.join("database", "database_feature.json"), "w") as json_file:
        for key, value in feature_dict.items():
            data = {str(key): value.tolist()}
            json_data = json.dumps(data)
            json_file.write(json_data + "\n")
    with open(os.path.join("database", "database_label.json"), "w") as json_file:
        for key, value in label_dict.items():
            data = {str(key): value.tolist()}
            json_data = json.dumps(data)
            json_file.write(json_data + "\n")
    with open(os.path.join("database", "real_database_label.json"), "w") as json_file:
        for key, value in label_dict.items():
            data = {str(key): value.tolist()}
            json_data = json.dumps(data)
            json_file.write(json_data + "\n")

    for i in range(n - 1):
        print('Start the Dataset', str(i + 2))
        modelpath = os.path.join('model', 'best_model' + str(i + 1) + '.pth')
        # load the row model
        ip_pred_label0 = load_csv(device, datapath + str(i + 2) + str('.csv'), str(i + 2), filename)
        # process the new data
        print('Waiting for get features from dataset  %s' % datapath + str(i + 2) + str('.csv'))
        graph0, ip_feature0, ip_label0, ip_label_num, idx, ip_mapping0 = load_data(filename, str(i + 2))
        # load the new processed data

        start_time = time.perf_counter()
        print('Reconstructing dataset...')
        graph1, ip_feature1, ip_label1, ip_pred_label1, add_label_dict1, ip_mapping1, buffer_nodes, idx1, raw_subgraphs = \
            solver(graph0, ip_feature0, ip_label0, ip_pred_label0, ip_mapping0, i + 1)
        end_time = time.perf_counter()
        print(f"Reconstructing dataset:{end_time - start_time:.6f} ms")

        start_time = time.perf_counter()
        print('Generating new labels...')
        # after choose the sub-graph, add them to the new processed data
        psudo_labels, certain_list, certain_label = label_generation(modelpath, graph1, ip_feature1, ip_label1,
                                                                     ip_pred_label1, add_label_dict1, idx1, str(i + 2))
        end_time = time.perf_counter()
        print(f"Generating new labels:{end_time - start_time:.6f} ms")

        start_time = time.perf_counter()
        # predict the new unlabeled data, and correct them
        print('Getting the new model...')
        finetunemodel(device, args, graph1, ip_feature1, psudo_labels, buffer_nodes, trial, str(i + 1))
        # get the new model
        end_time = time.perf_counter()
        print(f"finetune:{end_time - start_time:.6f} ms")

        start_time = time.perf_counter()
        print('Getting the new sub-graph database...')
        database(ip_feature1, ip_label1, ip_mapping1, graph1, idx1, certain_list, certain_label, raw_subgraphs, i + 2)
        end_time = time.perf_counter()
        print(f"database update:{end_time - start_time:.6f} ms")
        # get the new sub-graph database
        print('data' + str(i + 2) + ' is over!')
        print("---------------------------------------------")
    forgotton()

if __name__ == '__main__':
    freeze_support()
    main()
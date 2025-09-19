import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from sample import sampleScope, computeSubGraph
from sklearn import metrics
import scipy.sparse as sp
import torch.nn.init as init
import networkx as nx
from collections import defaultdict


class GCN(nn.Module):

    def __init__(self, input_dim, output_dim, hidden_dim, step_num,
                 nonlinear, dropout, weight_decay):
        super(GCN, self).__init__()

        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.step_num = step_num

        self.W = nn.ModuleList([nn.Linear(input_dim, hidden_dim, bias=False)])
        for _ in range(step_num - 2):
            self.W.append(nn.Linear(hidden_dim, hidden_dim, bias=False))
        self.W.append(nn.Linear(hidden_dim, output_dim, bias=False))

        for w in self.W:
            nn.init.xavier_uniform_(w.weight)

        self.nonlinear = nonlinear
        self.dropout = nn.Dropout(dropout)
        self.weight_decay = weight_decay

    def initialize(self):
        return NotImplementedError

    def forward(self, ids):
        return NotImplementedError

    def calc_loss(self, y_pred, y_true):
        loss_each = F.cross_entropy(y_pred, y_true, reduction='none')
        train_loss = torch.mean(loss_each)  # the avg loss of batch
        # train_loss = F.cross_entropy(y_pred, y_true)
        return loss_each, train_loss


# GCN models generating sub-adjacency matrices for every batch
class sampleGCN(GCN):

    def __init__(self, input_dim, output_dim, hidden_dim, step_num,
                 graph, feature, sample_scope, sample_num,
                 nonlinear, dropout, weight_decay, residual_ratio, num):
        super(sampleGCN, self).__init__(input_dim, output_dim, hidden_dim, step_num,
                                        nonlinear, dropout, weight_decay)

        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.node_num = graph.shape[0]
        self.G = nx.from_scipy_sparse_array(graph)
        # size of nodes
        self.sample_scope = sample_scope
        self.sample_num = sample_num

        edge_cpu = torch.ones(self.node_num + 1, sample_scope, dtype=torch.float)
        weight_cpu = torch.zeros(self.node_num + 1, sample_scope, dtype=torch.float)
        sampleScope(self.sample_scope, graph, edge_cpu, weight_cpu)


        self.edge = nn.Parameter(edge_cpu.to(self.device), requires_grad=False)
        self.weight = weight_cpu.to(self.device)  # weight无需训练，保持普通张量即可
        self.leakyrelun = 0.1
        # Trainable parameters of sampling probability function

        self.sample_W = nn.Parameter(torch.empty(size=(input_dim, hidden_dim), device=self.device))
        self.sample_W2 = nn.Parameter(torch.empty(size=(input_dim, hidden_dim), device=self.device))
        self.sample_a = nn.Parameter(
            torch.tensor([[10e-3], [10e-3], [10e-1]], dtype=torch.float32, device=self.device)
        )
        self.softmax_a = nn.Softmax(dim=0)


        init.xavier_uniform_(self.sample_W.data, gain=init.calculate_gain('leaky_relu', self.leakyrelun))
        init.xavier_uniform_(self.sample_W2.data, gain=init.calculate_gain('leaky_relu', self.leakyrelun))

        self.feature = torch.cat([feature, torch.zeros(1, input_dim, device=self.device)], dim=0)

        self.residual_ratio = residual_ratio
        self.residual_weight = nn.Parameter(torch.full((step_num - 1,), residual_ratio, device=self.device))
        self.residual = nn.Linear(input_dim, hidden_dim, device=self.device)

        self.nodes = defaultdict(list)
        self.adj = dict()
        self.num = num

    def add_res(self, X, X_in, idx):
        """Tensor concatenation with residual connections"""
        X_size, X_in_size = X.shape[0], X_in.shape[0]
        if X_size > X_in_size:
            X_in = F.pad(X_in, (0, 0, 0, X_size - X_in_size))
        elif X_size < X_in_size:
            X_in = X_in[:X_size]
        # # Residual dimension conversion (only performed when necessary)
        if X_in.shape[-1] != self.hidden_dim:
            X_in = self.residual(X_in)
        return self.residual_weight[idx - 1] * X_in + (1 - self.residual_weight[idx - 1]) * X

    def to_csr(self, adj):
        adj_coo = adj.coalesce()  # turn to COO
        row = adj_coo.indices()[0].cpu().numpy()
        col = adj_coo.indices()[1].cpu().numpy()
        values = adj_coo.values().cpu().numpy()
        size = adj_coo.size()
        coo_matrix = sp.coo_matrix((values, (row, col)), shape=size)
        csr_matrix = coo_matrix.tocsr()  # turn to CSR
        return csr_matrix

    # Loss for sampling probability parameters
    def sample_loss(self, loss_up):
        """Optimize sampling loss calculation"""
        logp = self.get_policy(self.batch_sampler).log_prob(self.batch_sampled.transpose(0, 1)).transpose(0, 1)
        batch_sampled_node = torch.gather(self.edge[self.batch_sampler], dim=1, index=self.batch_sampled).type(
            torch.int64)

        X = (logp.unsqueeze(2) * self.feature[batch_sampled_node]).mean(dim=1)
        return torch.bmm(loss_up.unsqueeze(1), X.unsqueeze(2)).mean()

    # A helper function to compute node attention
    def _node_attention(self, source, target, weight):
        return torch.bmm(
            torch.matmul(source.reshape(-1, self.input_dim), weight).unsqueeze(1),
            torch.matmul(target.reshape(-1, self.input_dim), weight).unsqueeze(2)
        ).squeeze(2)

    # Compute sampling probability given source node.
    def weight_function(self, source_idx):
        neighbor_idx = self.edge[source_idx].type(torch.int64)

        source_ = self.feature[source_idx].unsqueeze(1).expand(-1, self.sample_scope, -1)
        target_ = self.feature[neighbor_idx]

        att1 = self._node_attention(source_, target_, self.sample_W)
        att2 = self._node_attention(source_, target_, self.sample_W2)
        att3 = self.weight[source_idx].view(-1).unsqueeze(1)

        att1 = att1.to(self.device)
        att2 = att2.to(self.device)
        att3 = att3.to(self.device)

        att = torch.cat([att1, att2, att3], dim=1)
        att = F.relu(torch.mm(att, self.softmax_a(self.sample_a)))
        att = att + 10e-10
        return att.reshape(-1, self.sample_scope)

    # Get sampling probability distributions (= policy) of each node
    def get_policy(self, target_nodes):
        return torch.distributions.Categorical(probs=self.weight_function(target_nodes))

    def get_action(self, target_nodes):
        return self.get_policy(target_nodes).sample((self.sample_num,)).transpose(0, 1)

    # Sample neighbors and generate sub-adjacency matrices for the given batch
    def sampleNodes(self, nodes):
        all_adj = [None] * self.step_num
        all_feats = [None] * self.step_num
        self.nodes.clear()
        self.adj.clear()
        in_nodes = nodes
        self.nodes[0] = [int(x) for x in in_nodes]
        for i in range(self.step_num):
            layer = self.step_num - i - 1

            out_nodes = self.get_action(in_nodes).type(torch.int64)
            if layer == 0:
                self.batch_sampler = in_nodes
                self.batch_sampled = out_nodes
            # Generate sub-adjacency matrix
            out_nodes, adj, unique_adj = computeSubGraph(self.edge, self.weight, in_nodes, out_nodes)
            # Storing features and adjacency matrices
            all_feats[layer] = self.feature[in_nodes]
            all_adj[layer] = adj
            # Update Node
            in_nodes = out_nodes
            self.nodes[str(i + 1)] = [x.item() for x in in_nodes]
            self.adj[str(i)] = unique_adj
        start_feat = self.feature[out_nodes] if self.step_num > 0 else None
        return start_feat, all_feats, all_adj

    def forward(self, ids):
        # Sample neighbors and generate sub-adjacency matrix
        X, feat_list, adj_list = self.sampleNodes(ids)
        # Forward propagation calculation
        for idx, (adj, feat, w) in enumerate(zip(adj_list, feat_list, self.W)):
            # Sparse matrix multiplication
            X_in = X
            X = torch.sparse.mm(adj, X)
            if idx == 0:
                self.X1 = nn.Parameter(X)
                X = self.X1
            X = w(X)
            if idx < self.step_num - 1:
                X = self.dropout(X)
                if self.nonlinear:
                    X = F.leaky_relu(X, self.leakyrelun)
                X = self.add_res(X, X_in, idx)
        return X

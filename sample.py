import numpy as np
import torch
import scipy.sparse as sp
from scipy.sparse import csr_matrix, vstack
import torch.sparse as tsp


def sampleScope(sample_scope, adj, edge, weight):
    device = adj.device if hasattr(adj, 'device') else torch.device('cpu')
    num_data = adj.shape[0]
    edge.data = edge.data.detach().to(device).type(torch.int64)
    weight.data = weight.data.to(device).type(torch.float32)

    # Precompute the neighbor indices of all nodes and convert them uniformly into PyTorch tensors
    if sp.issparse(adj):
        adj_coo = adj.tocoo()
        row_ptr = csr_matrix(adj).indptr
        neighbors_per_node = [
            torch.from_numpy(adj_coo.col[row_ptr[v]:row_ptr[v + 1]]).to(device, dtype=torch.int64)
            for v in range(num_data)
        ]
    else:
        neighbors_per_node = [
            torch.nonzero(adj[v], as_tuple=True)[0].to(device, dtype=torch.int64)
            for v in range(num_data)
        ]

    # Process neighbor sampling
    for v in range(num_data):
        neighbors = neighbors_per_node[v]
        len_neighbors = len(neighbors)

        if len_neighbors == 0:
            edge.data[v, 0] = v
            weight.data[v, 0] = 1.0
        elif len_neighbors > sample_scope:
            perm = torch.randperm(len_neighbors, device=device)[:sample_scope]
            edge.data[v, :sample_scope] = neighbors[perm]
            weight.data[v, :sample_scope] = 1.0 / sample_scope
        else:
            edge.data[v, :len_neighbors] = neighbors
            weight.data[v, :len_neighbors] = 1.0 / len_neighbors

    return


def computeSubGraph(edge, weight, in_nodes, out_nodes, device=None):
    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    #Collect subgraph nodes (all done on GPU)
    adj = torch.gather(edge[in_nodes], dim=1, index=out_nodes).type(torch.int64)
    adj_flat = adj.view(-1)  # Flatten to 1D to get the unique node
    unique, index = torch.unique(adj_flat, return_inverse=True)  # Unique node and mapping index
    adj_shape = adj.shape
    del adj_flat

    # Construct row and column indices of a sparse adjacency matrix (avoid going to the CPU)
    row = torch.div(torch.arange(index.shape[0], device=device), adj_shape[1], rounding_mode='trunc')
    col = index
    values = torch.ones_like(row, dtype=torch.float32, device=device)  # 权重初始化为1

    # Constructing Torch sparse matrices
    sparse_shape = torch.Size([adj_shape[0], unique.shape[0]])
    new_adj = torch.sparse.FloatTensor(
        torch.stack([row, col], dim=0), values, sparse_shape
    ).coalesce()

    # Normalization
    degree = torch.sparse.sum(new_adj, dim=1).to_dense()
    degree_inv = 1.0 / degree.clamp(min=1e-6)
    degree_diag = torch.sparse.FloatTensor(
        torch.stack([torch.arange(degree_inv.shape[0], device=device)] * 2, dim=0),
        degree_inv,
        torch.Size([degree_inv.shape[0], degree_inv.shape[0]])
    ).coalesce()

    new_adj_normalized = torch.sparse.mm(degree_diag, new_adj)

    return unique, new_adj_normalized, None


def computedNewadj(adj1, adj2):
    if not sp.isspmatrix_csr(adj1):
        adj1 = adj1.tocsr()
    if not sp.isspmatrix_csr(adj2):
        adj2 = adj2.tocsr()
    return vstack([adj1, adj2], format='csr')


def get_kth_order_neighbors(adj_matrix, nodes, psudo_labels, k):
    if not sp.isspmatrix_csr(adj_matrix):
        adj_matrix = adj_matrix.tocsr()
    nodes = set(nodes)
    current_neighbors = nodes.copy()

    for _ in range(k):
        next_neighbors = set()
        for node in current_neighbors:
            # csr_matrix[node].indices
            next_neighbors.update(adj_matrix[node].indices.tolist())
        current_neighbors = next_neighbors - nodes
        nodes.update(current_neighbors)

    nodes_sorted = sorted(nodes)
    node_to_idx = {node: i for i, node in enumerate(nodes_sorted)}
    subgraph_adj = adj_matrix[nodes_sorted, :][:, nodes_sorted]
    neighbors_labels = [psudo_labels[node] for node in nodes_sorted]

    return subgraph_adj, nodes_sorted, neighbors_labels


def to_csr(adj):
    if isinstance(adj, torch.Tensor):
        return sp.csr_matrix(adj.cpu().numpy())
    elif sp.isspmatrix(adj):
        return adj.tocsr()
    else:
        raise TypeError(f"Unsupported type {type(adj)} for to_csr")
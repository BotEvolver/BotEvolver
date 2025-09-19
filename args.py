import argparse


def get_args():
    parser = argparse.ArgumentParser()
    # Training-related hyperparameters
    parser.add_argument('--epochs', type=int, default=100,
                        help='Number of epochs to train.')
    parser.add_argument('--batch_size', type=int, default=512,
                        help='Size of batch.')
    parser.add_argument('--lr', type=float, default=0.001,
                        help='Initial learning rate.')
    parser.add_argument('--weight_decay', type=float, default=0.1,
                        help='Weight decay (L2 loss on parameters).')
    parser.add_argument('--dropout', type=float, default=0.5,
                         help='Dropout rate (1 - keep probability).')
    parser.add_argument('--residual_ratio', type=float, default=0.2,
                        help='residual_ratio.')
    parser.add_argument('--early_stopping', type=int, default=10,
                        help='Number of epochs to wait before early stop.')

    #step_num is the maximum distance of two nodes that could be considered as neighbors.
    # If step_num is greater than 1, then the inputs of edges must be 0-1 matrices.
    parser.add_argument('--nonlinear', dest='nonlinear', action='store_true')
    parser.add_argument('--linear', dest='nonlinear', action='store_false')
    parser.set_defaults(nonlinear=True)

    # GCN structure-related hyperparameters
    parser.add_argument('--hidden_dim', type=int, default=32,
                        help='Hidden dimension')
    parser.add_argument('--sample_scope', type=int, default=32,
                        help='Number of candidates for sampling')
    parser.add_argument('--sample_num', type=int, default=6,
                        help='Number of sampled neighbors')
    parser.add_argument('--combine', type=bool, default=True,
                        help='If comnbine subgraphs')
    parser.add_argument('--ratio', type=float, default=0.005,
                        help='the complex samples')
    parser.add_argument('--mode', type=str, default='GC',
                        help='NO,GO,GC or None')
    # Dataset-related hyperparameters
    parser.add_argument('--dataset', type=str, default="CTU13",
                        help='Dataset to use.CTU13, NB15, NCC2 or IoT23')
    parser.add_argument('--snap_num', type=int, default=10,
                        help='num of snapshots')
    parser.add_argument('--step_num', type=int, default=2,
                        help='Number of message-passing steps')

    args, _ = parser.parse_known_args()
    return args

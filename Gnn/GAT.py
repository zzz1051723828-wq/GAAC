import torch as th
import torch.nn as nn
import torch.functional as F
from torch_scatter import scatter_mean
from Gnn.fc import *
from Gnn.att import *
from Gnn.Cl import *
import copy
from torch_geometric.nn import GCNConv,GATConv,GAE,GraphSAGE

from torch_geometric.utils import degree, to_undirected, to_networkx
from torch_scatter import scatter
import networkx as nx
import torch_geometric.utils as tg_utils
from torch_geometric.data.batch import Batch
from torch_scatter import scatter
import networkx as nx
import json
from torch_geometric.data import Data, Batch
from sklearn.metrics.pairwise import cosine_similarity
from torch_scatter import scatter_mean,scatter_add


def write_json(dict, path):
    with open(path, 'w', encoding='utf-8') as file_obj:
        json.dump(dict, file_obj, indent=4, ensure_ascii=False)


def get_root_index(data):
    root_index = scatter(torch.ones((data.num_nodes,)).to(data.x.device).to(torch.long), data.batch, reduce='sum')
    for i in range(root_index.shape[0] - 1, -1, -1):
        root_index[i] = 0
        for j in range(i):
            root_index[i] += root_index[j]
    return root_index


# need normalization
# root centrality == no children 1 level reply centrality
def degree_centrality(data):
    ud_edge_index = to_undirected(data.edge_index2)
    # out degree
    centrality = degree(ud_edge_index[1])
    centrality[0] = 1
    centrality = centrality - 1.0 + 1e-8
    return centrality

def degree_centrality11(edge_index):
    ud_edge_index = to_undirected(edge_index)
    # out degree
    centrality = degree(ud_edge_index[1])
    centrality[0] = 1
    centrality = centrality - 1.0 + 1e-8
    return centrality


# need normalization
# root centrality = no children 1 level reply centrality
def pagerank_centrality(data, damp=0.85, k=10):
    device = data.x.device
    bu_edge_index = data.edge_index2.clone()
    bu_edge_index[0], bu_edge_index[1] = data.edge_index2[1], data.edge_index2[0]

    num_nodes = data.num_nodes
    deg_out = degree(bu_edge_index[0])
    centrality = torch.ones((num_nodes,)).to(device).to(torch.float32)

    for i in range(k):
        edge_msg = centrality[bu_edge_index[0]] / deg_out[bu_edge_index[0]]
        agg_msg = scatter(edge_msg, bu_edge_index[1], reduce='sum')
        pad = torch.zeros((len(centrality) - len(agg_msg),)).to(device).to(torch.float32)
        agg_msg = torch.cat((agg_msg, pad), 0)

        centrality = (1 - damp) * centrality + damp * agg_msg

    centrality[0] = centrality.min().item()
    return centrality


# need normalization
# root centrality == no children 1 level reply centrality
def eigenvector_centrality(data):
    bu_data = data.clone()
    bu_data.edge_index = bu_data.no_root_edge_index
    # bu_data.edge_index[0], bu_data.edge_index[1] = data.no_root_edge_index[1], data.no_root_edge_index[0]

    bu_data.edge_index2 = to_undirected(bu_data.edge_index2)

    graph = to_networkx(bu_data)
    centrality = nx.eigenvector_centrality(graph, tol=1e-3)
    centrality = [centrality[i] for i in range(bu_data.num_nodes)]
    centrality = torch.tensor(centrality, dtype=torch.float32).to(bu_data.x.device)
    return centrality


# need normalization
# root centrality == no children 1 level reply centrality
def betweenness_centrality(data):
    bu_data = data.clone()
    # bu_data.edge_index[0], bu_data.edge_index[1] = data.edge_index[1], data.edge_index[0]

    graph = to_networkx(bu_data)
    centrality = nx.betweenness_centrality(graph)
    centrality = [centrality[i] if centrality[i] != 0 else centrality[i] + 1e-16 for i in range(bu_data.num_nodes)]
    centrality = torch.tensor(centrality, dtype=torch.float32).to(bu_data.x.device)
    return centrality

def dege_weights(edge_index, aggr='mean', norm=True):
    centrality = degree_centrality11(edge_index)
    centrality = centrality
    w_row = centrality[edge_index[0]].to(torch.float32)
    w_col = centrality[edge_index[1]].to(torch.float32)
    s_row = torch.log(w_row) if norm else w_row
    s_col = torch.log(w_col) if norm else w_col
    if aggr == 'sink':
        s = s_col
    elif aggr == 'source':
        s = s_row
    elif aggr == 'mean':
        s = (s_col + s_row) * 0.5
    weights = (s.max() - s) / (s.max() - s.mean())
    return weights


def dege_drop_weights(data, aggr='source', norm=True):
    centrality = degree_centrality(data)
    centrality = centrality
    w_row = centrality[data.edge_index[0]].to(torch.float32)
    w_col = centrality[data.edge_index[1]].to(torch.float32)
    s_row = torch.log(w_row) if norm else w_row
    s_col = torch.log(w_col) if norm else w_col
    if aggr == 'sink':
        s = s_col
    elif aggr == 'source':
        s = s_row
    elif aggr == 'mean':
        s = (s_col + s_row) * 0.5
    weights = (s.max() - s) / (s.max() - s.mean())
    return weights



def dege_drop_weights1(data, aggr='mean', norm=True):
    centrality = degree_centrality(data)
    centrality = centrality
    w_row = centrality[data.edge_index2[0]].to(torch.float32)
    w_col = centrality[data.edge_index2[1]].to(torch.float32)
    s_row = torch.log(w_row) if norm else w_row
    s_col = torch.log(w_col) if norm else w_col
    if aggr == 'sink':
        s = s_col
    elif aggr == 'source':
        s = s_row
    elif aggr == 'mean':
        s = (s_col + s_row) * 0.5
    weights = (s.max() - s) / (s.max() - s.mean())
    return weights

def drop_edge_weighted(data, edge_weights, p, threshold):
    edge_weights = edge_weights / edge_weights.mean() * p
    edge_weights = edge_weights.where(edge_weights < threshold, torch.ones_like(edge_weights) * threshold)
    sel_mask = torch.bernoulli(1. - edge_weights).to(torch.bool)
    return data.edge_index2[:, sel_mask]


def node_aug_weights(centrality, norm=True):
    s = torch.log(centrality) if norm else centrality
    weights = (s.max() - s) / (s.max() - s.mean())
    return weights


def aug_node_weighted(node_weights, p, threshold):
    node_weights = node_weights / node_weights.mean() * p
    node_weights = node_weights.where(node_weights < threshold, torch.ones_like(node_weights) * threshold)
    sel_mask = torch.bernoulli(1. - node_weights).to(torch.bool)
    return sel_mask


def drop_edge(batch_data, aggr, p, threshold):
    aug_data = batch_data.clone()
    aug_data_list = aug_data.to_data_list()
    for i in range(aug_data.num_graphs):
        if aug_data_list[i].num_nodes > 1:
            edge_weights = dege_drop_weights1(aug_data_list[i], aggr=aggr)
            aug_edge_index = drop_edge_weighted(aug_data_list[i], edge_weights, p, threshold)
            aug_data_list[i].edge_index2 = aug_edge_index
    return Batch.from_data_list(aug_data_list).to(aug_data.x.device)


def drop_node(batch_data, p, threshold):
    aug_data = batch_data.clone()
    aug_data_list = aug_data.to_data_list()
    for i in range(aug_data.num_graphs):
        node_weights = node_aug_weights(aug_data_list[i].centrality)
        sel_mask = aug_node_weighted(node_weights, p, threshold)
        sel_mask[0] = True
        aug_edge_index, _ = tg_utils.subgraph(sel_mask, aug_data_list[i].edge_index, relabel_nodes=True,
                                              num_nodes=aug_data_list[i].num_nodes)
        aug_data_list[i].x = aug_data_list[i].x[sel_mask]
        aug_data_list[i].edge_index2 = aug_edge_index
        aug_data_list[i].__num_nodes__ = aug_data_list[i].x.shape[0]
    return Batch.from_data_list(aug_data_list).to(aug_data.x.device)


def mask_attr(batch_data, p, threshold):
    aug_data = batch_data.clone()
    aug_data_list = aug_data.to_data_list()
    for i in range(aug_data.num_graphs):
        node_weights = node_aug_weights(aug_data_list[i].centrality)
        sel_mask = aug_node_weighted(node_weights, p, threshold)
        sel_mask[0] = True
        # mask_token = aug_data_list[i].x.mean(dim=0)
        mask_token = torch.zeros_like(aug_data_list[i].x[0], dtype=torch.float)
        aug_data_list[i].x2[sel_mask] = mask_token
    return Batch.from_data_list(aug_data_list).to(aug_data.x.device)


def augment(batch_data, augs):
    first_aug = augs[0]
    first_argu = first_aug.split(',')
    if first_argu[0] == 'DropEdge':
        aug_data = drop_edge(batch_data, first_argu[1], float(first_argu[2]), float(first_argu[3]))
    elif first_argu[0] == 'NodeDrop':
        aug_data = drop_node(batch_data, float(first_argu[1]), float(first_argu[2]))
    elif first_argu[0] == 'AttrMask':
        aug_data = mask_attr(batch_data, float(first_argu[1]), float(first_argu[2]))
    if len(augs) > 1:
        last_aug = augs[1]
        last_argu = last_aug.split(',')
        if last_argu[0] == 'NodeDrop':
            aug_data = drop_node(batch_data, float(last_argu[1]), float(last_argu[2]))
        elif last_argu[0] == 'AttrMask':
            aug_data = mask_attr(batch_data, float(last_argu[1]), float(last_argu[2]))

    #print("***************",aug_data)
    return aug_data


class TDrumorGCN(th.nn.Module):
    def __init__(self,TD_dropout_rate,in_feats,hid_feats,out_feats):
        super(TDrumorGCN, self).__init__()
        self.dropout_rate = TD_dropout_rate
        self.conv1 = GCNConv(in_feats, hid_feats)
        self.conv2 = GCNConv(hid_feats+in_feats, out_feats)

    def forward(self, data):
        init_x0, init_x, edge_index1, edge_index2 = data.x0, data.x, data.edge_index, data.edge_index2
        x1 = copy.copy(x.float())
        x = self.conv1(x, edge_index1)
        x2 = copy.copy(x)
        batch_size = max(data.batch) + 1
        root_extend = th.zeros(len(data.batch), x1.size(1)).cuda()
        for num_batch in range(batch_size):
            index = (th.eq(data.batch, num_batch))
            root_extend[index] = x1[index].mean(dim=0)
        x = th.cat((x, root_extend), 1)

        x = F.relu(x)
        x = F.dropout(x, p=self.dropout_rate, training=self.training)
        x = self.conv2(x, edge_index2)
        x = F.relu(x)
        root_extend = th.zeros(len(data.batch), x2.size(1)).cuda()
        for num_batch in range(batch_size):
            index = (th.eq(data.batch, num_batch))
            root_extend[index] = x2[index].mean(dim=0)
        x = th.cat((x, root_extend), 1)
        x= scatter_mean(x, data.batch, dim=0)
        return x

class BUrumorGCN(th.nn.Module):
    def __init__(self,BU_dropout_rate,in_feats,hid_feats,out_feats):
        super(BUrumorGCN, self).__init__()
        self.dropout_rate = BU_dropout_rate
        self.conv1 = GCNConv(in_feats, hid_feats)
        self.conv2 = GCNConv(hid_feats+in_feats, out_feats)

    def forward(self, data):
        x, edge_index = data.x, data.BU_edge_index
        x1 = copy.copy(x.float())
        x = self.conv1(x, edge_index)
        x2 = copy.copy(x)
        batch_size = max(data.batch) + 1
        root_extend = th.zeros(len(data.batch), x1.size(1)).cuda()
        for num_batch in range(batch_size):
            index = (th.eq(data.batch, num_batch))
            root_extend[index] = x1[index].mean(dim=0)
        x = th.cat((x, root_extend), 1)

        x = F.relu(x)
        x = F.dropout(x, p=self.dropout_rate, training=self.training)
        x = self.conv2(x, edge_index)
        x = F.relu(x)
        root_extend = th.zeros(len(data.batch), x2.size(1)).cuda()
        for num_batch in range(batch_size):
            index = (th.eq(data.batch, num_batch))
            root_extend[index] = x2[index].mean(dim=0)
        x = th.cat((x, root_extend), 1)
        x= scatter_mean(x, data.batch, dim=0)
        return x

class FuzzyLayer(nn.Module):

    def __init__(self, input_dim, membership_num):
        super(FuzzyLayer, self).__init__()
        
#         input_dim: feature number of the dataset
#         membership_num: number of membership function, also known as the class number
        
        self.input_dim = input_dim
        self.membership_num = membership_num
        
        self.membership_miu = nn.Parameter(th.Tensor(self.membership_num, self.input_dim), requires_grad=True)
        self.membership_sigma = nn.Parameter(th.Tensor(self.membership_num, self.input_dim), requires_grad=True)
        
        nn.init.xavier_uniform_(self.membership_miu)
        nn.init.ones_(self.membership_sigma)
        
    def forward(self, input_seq):
        batch_size = input_seq.size()[0]
        input_seq_exp = input_seq.unsqueeze(1).expand(batch_size, self.membership_num, self.input_dim)
        membership_miu_exp = self.membership_miu.unsqueeze(0).expand(batch_size, self.membership_num, self.input_dim)
        membership_sigma_exp = self.membership_sigma.unsqueeze(0).expand(batch_size, self.membership_num, self.input_dim)

        fuzzy_membership = th.mean(th.exp((-1 / 2) * ((input_seq_exp - membership_miu_exp) / membership_sigma_exp) ** 2), dim=-1)
        return fuzzy_membership


class GCN(th.nn.Module):
    def __init__(self,dropout_rate,TD_dropout_rate,BU_dropout_rate,in_feats,hid_feats,out_feats):
        super(GCN, self).__init__()
		
        self.dropout_rate = dropout_rate
        self.TD_dropout_rate = TD_dropout_rate
        self.BU_dropout_rate = BU_dropout_rate
        self.TDrumorGCN = TDrumorGCN(TD_dropout_rate,in_feats, hid_feats, out_feats)
        self.BUrumorGCN = BUrumorGCN(BU_dropout_rate,in_feats, hid_feats, out_feats)
        self.fc1 = th.nn.Linear(in_feats,out_feats+hid_feats)
        self.fc2 = th.nn.Linear((out_feats+hid_feats)*2,out_feats+hid_feats)
        #self.fu =FuzzyLayer(out_feats, out_feats)
        self.attention = nn.MultiheadAttention(embed_dim=in_feats, num_heads=1)

    def forward(self, data):
        x ,batch = data.x,data.batch	
        TD_x = self.TDrumorGCN(data)
        BU_x = self.BUrumorGCN(data)
        x = th.cat((BU_x,TD_x), 1)
        #print('************',x.shape)
        x=self.fc2(x)
        x = F.log_softmax(x, dim=1)

        #print("&&&&&&&&&&",x.shape)
        #print("^^^^^^^^^^^^^^",text.shape)

        fu = F.log_softmax(fu, dim=1)
        return fu

class GAT_Net(th.nn.Module):
    def __init__(self, in_feats, hid_feats, out_feats,dropout = 0.2,batchsize = 240,TD_dropout_rate=0.2,BU_dropout_rate=0.2):
        super(GAT_Net, self).__init__()
        self.dropout = dropout
        #self.conv1 = GATConv(in_feats, hid_feats*2,heads=8,concat=False)
        self.conv1 = GATConv(in_feats, hid_feats * 2)
        self.conv2 = GATConv(hid_feats*2, out_feats)
        self.fc = th.nn.Linear(2 * out_feats, 4)
        self.hard_fc1 = hard_fc(out_feats, out_feats)
        self.hard_fc2 = hard_fc(out_feats, out_feats)  # optional
        self.hard_fc1_1 = hard_fc(out_feats,out_feats,DroPout=0.1)
        self.hard_fc1_2 = hard_fc(out_feats, out_feats, DroPout=0.2)
        self.hard_fc1_3 = hard_fc(out_feats, out_feats, DroPout=0.3)
        self.hard_fc1_4 = hard_fc(out_feats, out_feats, DroPout=0.4)
        self.batchsize = batchsize
        self.x_1 = 0
        self.x_2 = 0
        self.loss = DualLoss(0.5,0.1)
        self.gru =nn.GRU(input_size=in_feats, hidden_size=768,batch_first=True)

        # 加入attention
        self.input_proj = nn.Linear(in_feats, out_feats, bias=False)
        self.output_proj = nn.Linear(in_feats, out_feats, bias=False)

    def forward(self, data):
        init_x0, init_x, edge_index1, edge_index2 = data.x0, data.x, data.edge_index, data.edge_index2
        #print('##########',edge_index1.size()) 
        
        num_nodes1 = len(init_x0)  # 获取节点数量
        edge_index1 = th.clamp(edge_index1, 0, num_nodes1 - 1)
        num_nodes2 = len(init_x)  # 获取节点数量
        edge_index2 = th.clamp(edge_index2, 0, num_nodes2 - 1)
        
        edge_weights1 = dege_weights(edge_index1,aggr='mean')
        att1 = attention3()
        init_x0, _ = att1.forward(init_x0, init_x0, init_x0)
        att2 = attention3()
        init_x, _ = att2.forward(init_x, init_x, init_x)
        '''
        init_x0 , gru_hiden = self.gru(init_x0)
        #print("*********************************")
        init_x, gru_hiden = self.gru(init_x)
        #print("^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^")'''
        edge_weights2 = dege_weights(edge_index2,aggr='mean')

        x1 = self.conv1(init_x0, edge_index1,edge_weights1)
        x1 = F.relu(x1)
        #print('##########',x1.size())  
        x1 = self.conv2(x1, edge_index1,edge_weights1)
        x1 = F.elu(x1)
        #print(x1.size())  
        #print(data.batch.size())
        if len(data.batch) < x1.size(0):
            x1 = x1[:-1]  # 删除最后一个节点
            x1 = scatter_mean(x1, data.batch, dim=0)
        if len(data.batch) > x1.size(0):
            batch = data.batch[:-1]
            x1 = scatter_mean(x1, batch, dim=0)
        else:
            x1 = scatter_mean(x1, data.batch, dim=0)
        x1_g = x1
        x1 = self.hard_fc1(x1)
        x1_t = x1
        x1 = th.cat((x1_g, x1_t), 1)

 
        x2 = self.conv1(init_x, edge_index2,edge_weights2)
        x2 = F.relu(x2)
        x2 = self.conv2(x2, edge_index2,edge_weights2)
        x2 = F.elu(x2)
        if len(data.batch) < x2.size(0):
            x2 = x2[:-1]  # 删除最后一个节点
            x2 = scatter_mean(x2, data.batch, dim=0)
        if len(data.batch) > x2.size(0):
            batch = data.batch[:-1]
            x2 = scatter_mean(x2, batch, dim=0)
        else:
            x2 = scatter_mean(x2, data.batch, dim=0)
        x2_g = x2
        x2 = self.hard_fc1(x2)
        x2_t = x2
        x2 = th.cat((x2_g, x2_t), 1)

        x = th.cat((x1, x2), 0)
        y = th.cat((data.y1, data.y2), 0)
        x_1 = x
        ################################fuyangben1##################################
        x1 = self.conv1(init_x0, edge_index1,edge_weights1)
        x1 = F.relu(x1)
        x1 = self.conv2(x1, edge_index1,edge_weights1)
        x1 = F.relu(x1)
        if len(data.batch) < x1.size(0):
            x1 = x1[:-1]  # 删除最后一个节点
            x1 = scatter_mean(x1, data.batch, dim=0)
        if len(data.batch) > x1.size(0):
            batch = data.batch[:-1]
            x1 = scatter_mean(x1, batch, dim=0)
        else:
            x1 = scatter_mean(x1, data.batch, dim=0)
        x1_g = x1
        x1 = self.hard_fc1_1(x1)
        x1_t = x1
        x1 = th.cat((x1_g, x1_t), 1)

        x2 = self.conv1(init_x, edge_index2,edge_weights2)
        x2 = F.relu(x2)
        x2 = self.conv2(x2, edge_index2,edge_weights2)
        x2 = F.relu(x2)
        if len(data.batch) < x2.size(0):
            x2 = x2[:-1]  # 删除最后一个节点
            x2 = scatter_mean(x2, data.batch, dim=0)
        if len(data.batch) > x2.size(0):
            batch = data.batch[:-1]
            x2 = scatter_mean(x2, batch, dim=0)
        else:
            x2 = scatter_mean(x2, data.batch, dim=0)
        x2_g = x2
        x2 = self.hard_fc1_1(x2)
        x2_t = x2
        x2 = th.cat((x2_g, x2_t), 1)

        x_1 = th.cat((x2, x1), 0)
        y_1 = th.cat((data.y2, data.y1), 0)
        ##################################fuyangben1##################################
        ################################fuyangben2##################################
        x1 = self.conv1(init_x0, edge_index1,edge_weights1)
        x1 = F.relu(x1)
        x1 = self.conv2(x1, edge_index1,edge_weights1)
        x1 = F.relu(x1)
        if len(data.batch) < x1.size(0):
            x1 = x1[:-1]  # 删除最后一个节点
            x1 = scatter_mean(x1, data.batch, dim=0)
        if len(data.batch) > x1.size(0):
            batch = data.batch[:-1]
            x1 = scatter_mean(x1, batch, dim=0)
        else:
            x1 = scatter_mean(x1, data.batch, dim=0)
        x1_g = x1
        x1 = self.hard_fc1_2(x1)
        x1_t = x1
        x1 = th.cat((x1_g, x1_t), 1)

        x2 = self.conv1(init_x, edge_index2,edge_weights2)
        x2 = F.relu(x2)
        x2 = self.conv2(x2, edge_index2,edge_weights2)
        x2 = F.relu(x2)
        if len(data.batch) < x2.size(0):
            x2 = x2[:-1]  # 删除最后一个节点
            x2 = scatter_mean(x2, data.batch, dim=0)
        if len(data.batch) > x2.size(0):
            batch = data.batch[:-1]
            x2 = scatter_mean(x2, batch, dim=0)
        else:
            x2 = scatter_mean(x2, data.batch, dim=0)
        x2_g = x2
        x2 = self.hard_fc1_2(x2)
        x2_t = x2
        x2 = th.cat((x2_g, x2_t), 1)

        x_2 = th.cat((x2, x1), 0)
        y_2 = th.cat((data.y2, data.y1), 0)
        ##################################fuyangben2##################################
        ################################fuyangben3##################################
        x1 = self.conv1(init_x0, edge_index1,edge_weights1)
        x1 = F.relu(x1)
        x1 = self.conv2(x1, edge_index1,edge_weights1)
        x1 = F.relu(x1)
        if len(data.batch) < x1.size(0):
            x1 = x1[:-1]  # 删除最后一个节点
            x1 = scatter_mean(x1, data.batch, dim=0)
        if len(data.batch) > x1.size(0):
            batch = data.batch[:-1]
            x1 = scatter_mean(x1, batch, dim=0)
        else:
            x1 = scatter_mean(x1, data.batch, dim=0)
        x1_g = x1
        x1 = self.hard_fc1_3(x1)
        x1_t = x1
        x1 = th.cat((x1_g, x1_t), 1)

        x2 = self.conv1(init_x, edge_index2,edge_weights2)
        x2 = F.relu(x2)
        x2 = self.conv2(x2, edge_index2,edge_weights2)
        x2 = F.relu(x2)
        if len(data.batch) < x2.size(0):
            x2 = x2[:-1]  # 删除最后一个节点
            x2 = scatter_mean(x2, data.batch, dim=0)
        if len(data.batch) > x2.size(0):
            batch = data.batch[:-1]
            x2 = scatter_mean(x2, batch, dim=0)
        else:
            x2 = scatter_mean(x2, data.batch, dim=0)
        x2_g = x2
        x2 = self.hard_fc1_3(x2)
        x2_t = x2
        x2 = th.cat((x2_g, x2_t), 1)

        x_3 = th.cat((x2, x1), 0)
        y_3 = th.cat((data.y2, data.y1), 0)
        ##################################fuyangben3##################################
        ################################fuyangben4##################################
        x1 = self.conv1(init_x0, edge_index1,edge_weights1)
        x1 = F.relu(x1)
        x1 = self.conv2(x1, edge_index1,edge_weights1)
        x1 = F.relu(x1)
        if len(data.batch) < x1.size(0):
            x1 = x1[:-1]  # 删除最后一个节点
            x1 = scatter_mean(x1, data.batch, dim=0)
        if len(data.batch) > x1.size(0):
            batch = data.batch[:-1]
            x1 = scatter_mean(x1, batch, dim=0)
        else:
            x1 = scatter_mean(x1, data.batch, dim=0)
        x1_g = x1
        x1 = self.hard_fc1_4(x1)
        x1_t = x1
        x1 = th.cat((x1_g, x1_t), 1)

        x2 = self.conv1(init_x, edge_index2,edge_weights2)
        x2 = F.relu(x2)
        x2 = self.conv2(x2, edge_index2,edge_weights2)
        x2 = F.relu(x2)
        if len(data.batch) < x2.size(0):
            x2 = x2[:-1]  # 删除最后一个节点
            x2 = scatter_mean(x2, data.batch, dim=0)
        if len(data.batch) > x2.size(0):
            batch = data.batch[:-1]
            x2 = scatter_mean(x2, batch, dim=0)
        else:
            x2 = scatter_mean(x2, data.batch, dim=0)
        x2_g = x2
        x2 = self.hard_fc1_4(x2)
        x2_t = x2
        x2 = th.cat((x2_g, x2_t), 1)

        x_4 = th.cat((x2, x1), 0)
        y_4 = th.cat((data.y2, data.y1), 0)
        ##################################fuyangben4##################################


        xs = x
        x_n = th.cat((x_1, x_2, x_3, x_4), 0)
        xx = x_n.view(-1, 4, 128)
        #####################################替换爱因斯坦求和######################################
        xs = torch.unsqueeze(xs, dim=1)
        predicts = (xs * xx).sum(2)
        xs = torch.squeeze(xs, dim=1)
        #####################################替换爱因斯坦求和######################################
        #predicts = th.einsum('bd,bcd->bc', xs, xx)
        outputs = {
            'predicts': predicts,
            'cls_feats': xs,
            'label_feats': xx
        }
        targets = y
        cl_loss = self.loss(outputs, targets)


        self.x_1 = x.size(0)
        self.x_2 = x.size(1)
        x = x.unsqueeze(0)
        avg = nn.AdaptiveAvgPool2d((self.x_1, self.x_2))
        x = avg(x)
        x = x.squeeze(0)

        x = self.fc(x)
        x = F.log_softmax(x, dim=1)
        return x, cl_loss, y



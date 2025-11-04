import sys,os,time
os.environ['CUDA_LAUNCH_BLOCKING'] = "1"
from numpy.matrixlib.defmatrix import matrix
sys.path.append(os.getcwd())
from Process.process_ph import * 
#from Process.process_user import *
import torch as th
import torch.nn as nn
from torch_scatter import scatter_mean
import torch.nn.functional as F
import numpy as np
from others.earlystopping import EarlyStopping2
from torch_geometric.data import DataLoader
from tqdm import tqdm
from Process.rand5fold_ph import *
from others.evaluate import *
from torch_geometric.nn import GCNConv,SAGEConv, GATConv,DenseGraphConv, dense_mincut_pool,GINConv,GATv2Conv,TransformerConv,EGConv,EdgeConv
#from tf_geometric.layers.conv.tagcn import TAGCN
import copy
import random
import matplotlib.pyplot as plt
from datetime import datetime
from torch_geometric.nn import SAGPooling
from torch_geometric.nn import dense_diff_pool
import torch
from math import ceil
from torch_geometric.utils import to_dense_adj, to_dense_batch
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
from Gnn.adv import *
from Gnn.att import *
from Gnn.GAT import *


def setup_seed(seed):
     th.manual_seed(seed)
     th.cuda.manual_seed_all(seed) 
     np.random.seed(seed)
     random.seed(seed)
     th.backends.cudnn.deterministic = True

#setup_seed(2022)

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
    ud_edge_index = to_undirected(data.edge_index)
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
    bu_edge_index = data.edge_index.clone()
    bu_edge_index[0], bu_edge_index[1] = data.edge_index[1], data.edge_index[0]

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

    bu_data.edge_index = to_undirected(bu_data.edge_index)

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
    return data.edge_index[:, sel_mask]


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
            edge_weights = dege_drop_weights(aug_data_list[i], aggr=aggr)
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

# need normalization
# root centrality == no children 1 level reply centrality
def degree_centrality(data):
    ud_edge_index = to_undirected(data.edge_index)
    # out degree
    centrality = degree(ud_edge_index[1])
    centrality[0] = 1
    centrality = centrality - 1.0 + 1e-8
    return centrality

class hard_fc(th.nn.Module):
    def __init__(self, d_in,d_hid, DroPout=0):
        super().__init__()
        self.w_1 = nn.Linear(d_in*2, d_hid) # position-wise
        self.w_2 = nn.Linear(d_hid, d_in*2) # position-wise
        self.layer_norm = nn.LayerNorm(d_in*2, eps=1e-6)
        self.dropout = nn.Dropout(DroPout)

    def forward(self, x):

        residual = x

        x = self.w_2(F.relu(self.w_1(x)))
        x = self.dropout(x)
        x += residual

        x = self.layer_norm(x)

        return x

class FGM():
    def __init__(self, model):
        self.model = model
        self.backup = {}

    def attack(self, epsilon=0.2, emb_name='hard_fc1.'): # T15: epsilon = 0.2
        for name, param in self.model.named_parameters():
            if param.requires_grad and emb_name in name:
                self.backup[name] = param.data.clone()
                norm = th.norm(param.grad)
                if norm != 0 and not th.isnan(norm):
                    r_at = epsilon * param.grad / norm
                    param.data.add_(r_at)

    def restore(self, emb_name='hard_fc1.'):
        for name, param in self.model.named_parameters():
            if param.requires_grad and emb_name in name: 
                assert name in self.backup
                param.data = self.backup[name]
        self.backup = {}

class GCN_Net(th.nn.Module): 
    def __init__(self,in_feats,hid_feats,out_feats,num_classes,pooling_ratio,dropout_ratio): 
        super(GCN_Net, self).__init__() 
        self.dropout_rate = dropout_ratio
        self.conv1 = GCNConv(in_feats, hid_feats)
        self.conv2 = GCNConv(in_feats+hid_feats, out_feats)
        self.pool = SAGPooling(in_feats)
        self.fc=th.nn.Linear(4*out_feats,4)
        self.hard_fc1 = hard_fc(out_feats, out_feats)
        self.hard_fc2 = hard_fc(out_feats, out_feats) # optional
        self.fc1 = th.nn.Linear(in_feats,out_feats+hid_feats)
        self.prelu = th.nn.PReLU()

    def forward(self, data):
               
        init_x0, init_x, edge_index1, edge_index2 = data.x0, data.x, data.edge_index, data.edge_index2
        #edge_weights = dege_drop_weights(data, aggr='mean')
        
        x1, edge_index1 , _, batch1, _, _ = self.pool(x=init_x0,edge_index=edge_index1,batch=data.batch)
        #centrality = degree(edge_index1[0], num_nodes=len(edge_index1[0]))
        edge_weights = dege_weights(edge_index1,aggr='mean')
        x11 = copy.copy(x1.float())
        x1 = self.conv1(x1, edge_index1,edge_weights)
        x111 = copy.copy(x1)
        batch_size = max(batch1) + 1
        root_extend = th.zeros(len(batch1), x11.size(1)).to(device)
        for num_batch in range(batch_size):
            index = (th.eq(batch1, num_batch))
            root_extend[index] = x11[index].mean(dim=0)
        x1 = th.cat((x1, root_extend), 1)
        #print("^^^^^^^^^^^^^^^^^^")
        x1 = F.relu(x1)
        x1 = F.dropout(x1, p=self.dropout_rate, training=self.training)
        x1 = self.conv2(x1, edge_index1,edge_weights)
        x1 = F.relu(x1)
        #print("&&&&&&&&&&",x1.shape)
        root_extend = th.zeros(len(batch1), x111.size(1)).to(device)
        for num_batch in range(batch_size):
            index = (th.eq(batch1, num_batch))
            root_extend[index] = x111[index].mean(dim=0)
        x1 = th.cat((x1, root_extend), 1)
        x1= scatter_mean(x1, batch1, dim=0)
        #x1 = scatter_mean(x1,batch1, dim=0)
        
        x1_g = x1
        #print("**********",x1_g.shape)
        x1 = self.hard_fc1(x1)
        x1_t = x1
        x1 = th.cat((x1_g, x1_t), 1)
        #out1 = th.cat((x1, text), dim=1)

        #x2,edge_index2,_,batch,_,_ = self.pool(x=init_x, edge_index=edge_index2, batch=data.batch)    
        
        #x2 = self.conv1(init_x, edge_index2)
        #x2 = F.relu(x2)
        x2, edge_index2 , _, batch2, _, _ = self.pool(x=init_x, edge_index=edge_index2, batch=data.batch)
        #centrality1 = degree(edge_index2[0], num_nodes=len(edge_index2[0]))
        #centrality1 = degree(edge_index2[0], num_nodes=len(edge_index2[0]))
        #edge_weights = dege_drop_weights1(data, aggr='mean')
        edge_weights2 = dege_weights(edge_index2,aggr='mean')
        '''
        x2 = self.conv1(x2, edge_index2,edge_weights2)
        x2 = F.relu(x2)
        x2 = self.conv2(x2, edge_index2,edge_weights2)
        x2 = F.relu(x2)
        x2 = scatter_mean(x2, batch2, dim=0)'''
        
        x22 = copy.copy(x2.float())
        x2 = self.conv1(x2, edge_index2,edge_weights2)
        x222 = copy.copy(x2)
        batch_size = max(batch2) + 1
        root_extend = th.zeros(len(batch2), x22.size(1)).to(device)
        for num_batch in range(batch_size):
            index = (th.eq(batch2, num_batch))
            root_extend[index] = x22[index].mean(dim=0)
        x2 = th.cat((x2, root_extend), 1)
        #print("^^^^^^^^^^^^^^^^^^")
        x2 = F.relu(x2)
        x2 = F.dropout(x2, p=self.dropout_rate, training=self.training)
        x2 = self.conv2(x2, edge_index2,edge_weights2)
        x2 = F.relu(x2)
        #print("&&&&&&&&&&",x1.shape)
        root_extend = th.zeros(len(batch2), x222.size(1)).to(device)
        for num_batch in range(batch_size):
            index = (th.eq(batch2, num_batch))
            root_extend[index] = x222[index].mean(dim=0)
        x2 = th.cat((x2, root_extend), 1)
        x2= scatter_mean(x2, batch2, dim=0)

        x2_g = x2
        x2 = self.hard_fc1(x2)
        x2_t = x2 
        x2 = th.cat((x2_g, x2_t), 1)
        #out2 = th.cat((x2, text1), dim=1)

        x = th.cat((x1,x2),0)
        #x = th.cat((out1, out2), 0)
        y = th.cat((data.y1, data.y2), 0)

        x_T = x.t()
        dot_matrix = th.mm(x, x_T)
        x_norm = th.norm(x, p=2, dim=1)
        x_norm = x_norm.unsqueeze(1)
        norm_matrix = th.mm(x_norm, x_norm.t())
        
        t = 0.3 # pheme: t = 0.6
        cos_matrix = (dot_matrix / norm_matrix) / t
        cos_matrix = th.exp(cos_matrix)
        diag = th.diag(cos_matrix)
        cos_matrix_diag = th.diag_embed(diag)
        cos_matrix = cos_matrix - cos_matrix_diag
        y_matrix_T = y.expand(len(y), len(y))
        y_matrix = y_matrix_T.t()
        y_matrix = th.ne(y_matrix, y_matrix_T).float()
        #y_matrix_list = y_matrix.chunk(3, dim=0)
        #y_matrix = y_matrix_list[0]
        neg_matrix = cos_matrix * y_matrix
        neg_matrix_list = neg_matrix.chunk(2, dim=0)
        #neg_matrix = neg_matrix_list[0]
        pos_y_matrix = y_matrix * (-1) + 1
        pos_matrix_list = (cos_matrix * pos_y_matrix).chunk(2,dim=0)
        #print('cos_matrix: ', cos_matrix.shape, cos_matrix)
        #print('pos_y_matrix: ', pos_y_matrix.shape, pos_y_matrix)
        pos_matrix = pos_matrix_list[0]
        #print('pos shape: ', pos_matrix.shape, pos_matrix)
        neg_matrix = (th.sum(neg_matrix, dim=1)).unsqueeze(1)
        sum_neg_matrix_list = neg_matrix.chunk(2, dim=0)
        p1_neg_matrix = sum_neg_matrix_list[0]
        p2_neg_matrix = sum_neg_matrix_list[1]
        neg_matrix = p1_neg_matrix
        #print('neg shape: ', neg_matrix.shape)
        div = pos_matrix / neg_matrix 
        div = (th.sum(div, dim=1)).unsqueeze(1)  
        div = div / batchsize
        log = th.log(div)
        SUM = th.sum(log)
        cl_loss = -SUM

        x = self.fc(x) 
        x = F.log_softmax(x, dim=1)

        return x, cl_loss, y

def train_GCN(x_test, x_train,lr, weight_decay,patience,n_epochs,batchsize,dataname,num_classes, pooling_ratio, dropout_ratio,aug1,iter):
    augs1 = aug1.split('||')
    #model = GCN_Net(768,64,64,num_classes, pooling_ratio, dropout_ratio).to(device) 
    model = GAT_Net(768,64,64).to(device) 
    fgm = FGM(model)
    for para in model.hard_fc1.parameters():
        para.requires_grad = False
    for para in model.hard_fc2.parameters():
        para.requires_grad = False
    optimizer = th.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=weight_decay)
    
    # optional ------ S1 ----------
    for para in model.hard_fc1.parameters():
        para.requires_grad = True
    for para in model.hard_fc2.parameters():
        para.requires_grad = True
    #optimizer_hard = th.optim.Adam(model.hard_fc.parameters(), lr=lr, weight_decay=weight_decay)
    optimizer_hard = th.optim.SGD([{'params': model.hard_fc1.parameters()},
                                    {'params': model.hard_fc2.parameters()}], lr=0.001)
    model.train() 
    train_losses = []
    val_losses = []
    train_accs = []
    val_accs = []
    early_stopping = EarlyStopping2(patience=patience, verbose=True) 

    for epoch in range(n_epochs): 
        traindata_list, testdata_list = loadData(dataname, x_train, x_test, droprate=0.1) # T15 droprate = 0.1
        train_loader = DataLoader(traindata_list, batch_size=batchsize, shuffle=True, num_workers=2)
        test_loader = DataLoader(testdata_list, batch_size=batchsize, shuffle=False, num_workers=2)     
        avg_loss = [] 
        avg_acc = []
        batch_idx = 0
        tqdm_train_loader = tqdm(train_loader)
        NUM=1
        beta=0.001
        for Batch_data in tqdm_train_loader:
            Batch_data.to(device)
            aug_data1 = augment(Batch_data, augs1)
            out_labels, cl_loss, y = model(Batch_data) 
            finalloss = F.nll_loss(out_labels,y)
            loss = finalloss + beta*cl_loss
            avg_loss.append(loss.item())
            ##------------- S1 ---------------##
            '''
            optimizer.zero_grad()
            loss.backward(retain_graph=True)
            avg_loss.append(loss.item())
            optimizer.step()
            epsilon = 3
            loss_ad = epsilon/(finalloss + 0.001*cl_loss)
            print('loss_ad: ', loss_ad)
            optimizer_hard.zero_grad()
            loss_ad.backward()
            optimizer_hard.step()
            '''
            ##--------------------------------##

            ##------------- S2 ---------------##
            optimizer.zero_grad()
            loss.backward()
            fgm.attack()
            out_labels, cl_loss, y = model(Batch_data) 
            finalloss = F.nll_loss(out_labels,y)
            loss_adv = finalloss + beta*cl_loss
            loss_adv.backward()
            fgm.restore()
            optimizer.step()
            ##--------------------------------##


            _, pred = out_labels.max(dim=-1)
            correct = pred.eq(y).sum().item()
            train_acc = correct / len(y) 
            avg_acc.append(train_acc)
            print("Epoch {:05d} | Batch{:02d} | Train_Loss {:.4f}| Train_Accuracy {:.4f}".format(epoch, batch_idx,loss.item(),train_acc))
            batch_idx = batch_idx + 1
            NUM += 1
            #print('train_loss: ', loss.item())
        train_losses.append(np.mean(avg_loss))
        train_accs.append(np.mean(avg_acc))
        
        temp_val_losses = []
        temp_val_accs = []
        temp_val_Acc_all, temp_val_Acc1, temp_val_Prec1, temp_val_Recll1, temp_val_F1, \
        temp_val_Acc2, temp_val_Prec2, temp_val_Recll2, temp_val_F2, \
        temp_val_Acc3, temp_val_Prec3, temp_val_Recll3, temp_val_F3, \
        temp_val_Acc4, temp_val_Prec4, temp_val_Recll4, temp_val_F4 = [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], [], []
        model.eval()  
        tqdm_test_loader = tqdm(test_loader)
        for Batch_data in tqdm_test_loader:
            Batch_data.to(device)
            aug_data1 = augment(Batch_data, augs1)
            val_out, val_cl_loss, y = model(Batch_data)
            val_loss = F.nll_loss(val_out, y)
            temp_val_losses.append(val_loss.item())
            _, val_pred = val_out.max(dim=1)
            correct = val_pred.eq(y).sum().item()
            val_acc = correct / len(y) 
            Acc_all, Acc1, Prec1, Recll1, F1, Acc2, Prec2, Recll2, F2 = evaluationclass( val_pred, y) 
            temp_val_Acc_all.append(Acc_all), temp_val_Acc1.append(Acc1), temp_val_Prec1.append(
                Prec1), temp_val_Recll1.append(Recll1), temp_val_F1.append(F1), \
            temp_val_Acc2.append(Acc2), temp_val_Prec2.append(Prec2), temp_val_Recll2.append(
                Recll2), temp_val_F2.append(F2)
            temp_val_accs.append(val_acc)
        val_losses.append(np.mean(temp_val_losses))
        val_accs.append(np.mean(temp_val_accs))
        print(f'{time.strftime('%Y%m%d %H:%M:%S')}')
        print("Epoch {:05d} | Val_Loss {:.4f} | Val_Accuracy {:.4f}".format(epoch, np.mean(avg_loss), np.mean(temp_val_losses),
                                                                           np.mean(temp_val_accs)))
        res = ['acc:{:.4f}'.format(np.mean(temp_val_Acc_all)),
               'C1:{:.4f},{:.4f},{:.4f},{:.4f}'.format(np.mean(temp_val_Acc1), np.mean(temp_val_Prec1),
                                                       np.mean(temp_val_Recll1), np.mean(temp_val_F1)),
               'C2:{:.4f},{:.4f},{:.4f},{:.4f}'.format(np.mean(temp_val_Acc2), np.mean(temp_val_Prec2),
                                                       np.mean(temp_val_Recll2), np.mean(temp_val_F2))]
        print('results:', res)
      
        if epoch > 50:
            early_stopping(np.mean(temp_val_losses), np.mean(temp_val_accs), np.mean(temp_val_F1), np.mean(temp_val_F2),
                        np.mean(temp_val_F3), np.mean(temp_val_F4), model, 'AGCAT', dataname)
        accs = np.mean(temp_val_Acc_all)
        acc1 = np.mean(temp_val_Acc1)
        acc2 = np.mean(temp_val_Acc2)
        pre1 = np.mean(temp_val_Prec1)
        pre2 = np.mean(temp_val_Prec2)
        rec1 = np.mean(temp_val_Recll1)
        rec2 = np.mean(temp_val_Recll2)
        F1 = np.mean(temp_val_F1)
        F2 = np.mean(temp_val_F2)
        if early_stopping.early_stop:
            print("Early stopping")
            accs = early_stopping.temp_val_Acc_all
            acc1 = early_stopping.temp_val_Acc1
            acc2 = early_stopping.temp_val_Acc2
            pre1 = early_stopping.temp_val_Prec1
            pre2 = early_stopping.temp_val_Prec2
            rec1 = early_stopping.temp_val_Recll1
            rec2 = early_stopping.temp_val_Recll2
            F1 = early_stopping.temp_val_F1
            F2 = early_stopping.temp_val_F1
            break
    
    show_val = list(val_accs)

    dt = datetime.now()
    save_time = dt.strftime('%Y_%m_%d_%H_%M_%S')

    fig = plt.figure()
    plt.plot(range(1, len(train_accs) + 1), train_accs, color='b', label='train')
    plt.plot(range(1, len(show_val) + 1), show_val, color='r', label='dev')
    plt.grid()
    plt.ylabel('accuracy')
    plt.xlabel('epochs')
    plt.legend()
    plt.xticks(np.arange(1, len(train_accs), step=4))
    fig.savefig('/Data/yangmei/GAAC-20250921/result/' + '{}_accuracy_{}.png'.format(dataname, save_time))

    fig = plt.figure()
    plt.plot(range(1, len(train_losses) + 1), train_losses, color='b', label='train')
    plt.plot(range(1, len(val_losses) + 1), val_losses, color='r', label='dev')
    plt.grid()
    plt.ylabel('loss')
    plt.xlabel('epochs')
    plt.legend()
    plt.xticks(np.arange(1, len(train_losses) + 1, step=4))
    fig.savefig('result/' + '{}_loss_{}.png'.format(dataname, save_time))
    
    return train_losses, val_losses, train_accs, val_accs, accs, acc1, pre1, rec1, F1, acc2, pre2, rec2, F2


##---------------------------------main---------------------------------------
scale = 1
lr=0.0005 * scale
weight_decay=1e-4
patience=10
n_epochs=200
batchsize=1200  
# datasetname='Pheme' # (1)Twitter15  (2)pheme  (3)weibo
datasetname='Pheme'
#model="GCN" 
num_classes = 2
pooling_ratio = 0.2
dropout_ratio = 0.2
device = th.device('cuda:1' if th.cuda.is_available() else 'cpu')
aug1 = "DropEdge,mean,0.2,0.7"
datasetname=sys.argv[1] #"Twitter15"、"Twitter16"、"pheme"
iterations=int(sys.argv[2]) 


test_accs,ACC1,ACC2,PRE1,PRE2,REC1,REC2,F1,F2 = [],[],[],[],[],[],[],[],[]

for iter in range(iterations):
    fold0_x_test, fold0_x_train, \
    fold1_x_test,  fold1_x_train,  \
    fold2_x_test, fold2_x_train, \
    fold3_x_test, fold3_x_train, \
    fold4_x_test,fold4_x_train = load5foldData(datasetname) 
    train_losses, val_losses, train_accs, val_accs, accs_0, acc1_0, pre1_0, rec1_0, F1_0, acc2_0, pre2_0, rec2_0, F2_0 = train_GCN(fold0_x_test,fold0_x_train,lr,weight_decay, patience,n_epochs,batchsize,datasetname,num_classes, pooling_ratio, dropout_ratio,aug1,iter)
    train_losses, val_losses, train_accs, val_accs,accs_1, acc1_1, pre1_1, rec1_1, F1_1, acc2_1, pre2_1, rec2_1, F2_1 = train_GCN(fold1_x_test,fold1_x_train,lr,weight_decay, patience,n_epochs,batchsize,datasetname,num_classes, pooling_ratio, dropout_ratio,aug1,iter)
    train_losses, val_losses, train_accs, val_accs, accs_2, acc1_2, pre1_2, rec1_2, F1_2, acc2_2, pre2_2, rec2_2, F2_2 = train_GCN(fold2_x_test,fold2_x_train,lr,weight_decay, patience,n_epochs,batchsize,datasetname,num_classes, pooling_ratio, dropout_ratio,aug1,iter)
    train_losses, val_losses, train_accs, val_accs, accs_3, acc1_3, pre1_3, rec1_3, F1_3, acc2_3, pre2_3, rec2_3, F2_3 = train_GCN(fold3_x_test,fold3_x_train,lr,weight_decay, patience,n_epochs,batchsize,datasetname,num_classes, pooling_ratio, dropout_ratio,aug1,iter)
    train_losses, val_losses, train_accs, val_accs, accs_4, acc1_4, pre1_4, rec1_4, F1_4, acc2_4, pre2_4, rec2_4, F2_4 = train_GCN(fold4_x_test,fold4_x_train,lr,weight_decay, patience,n_epochs,batchsize,datasetname,num_classes, pooling_ratio, dropout_ratio,aug1,iter)
    test_accs.append((accs_0+accs_1+accs_2+accs_3+accs_4)/5)
    ACC1.append((acc1_0 + acc1_1 + acc1_2 + acc1_3 + acc1_4) / 5)
    ACC2.append((acc2_0 + acc2_1 +acc2_2 + acc2_3 +acc2_4) / 5)
    PRE1.append((pre1_0 + pre1_1 + pre1_2 + pre1_3 + pre1_4) / 5)
    PRE2.append((pre2_0 + pre2_1 + pre2_2 + pre2_3 + pre2_4) / 5)
    REC1.append((rec1_0 + rec1_1 + rec1_2 + rec1_3 + rec1_4) / 5)
    REC2.append((rec2_0 + rec2_1 + rec2_2 + rec2_3 + rec2_4) / 5)
    F1.append((F1_0+F1_1+F1_2+F1_3+F1_4)/5)
    F2.append((F2_0 + F2_1 + F2_2 + F2_3 + F2_4) / 5)
print(f'{time.strftime('%Y%m%d %H:%M:%S')}')
print("pheme:|Total_Test_ Accuracy: {:.4f}|acc1: {:.4f}|acc2: {:.4f}|pre1: {:.4f}|pre2: {:.4f}"
                  "|rec1: {:.4f}|rec2: {:.4f}|F1: {:.4f}|F2: {:.4f}".format(sum(test_accs) / iterations, sum(ACC1) / iterations,
                                                                            sum(ACC2) / iterations, sum(PRE1) / iterations, sum(PRE2) /iterations,
                                                                            sum(REC1) / iterations, sum(REC2) / iterations, sum(F1) / iterations, sum(F2) / iterations))

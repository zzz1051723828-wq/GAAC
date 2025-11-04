import sys,os
from numpy.matrixlib.defmatrix import matrix
sys.path.append(os.getcwd())
from Process.process_15 import * 
#from Process.process_user import *
import torch as th
import torch.nn as nn
from torch_scatter import scatter_mean
import torch.nn.functional as F
import numpy as np
from others.earlystopping import EarlyStopping
from torch_geometric.data import DataLoader
from tqdm import tqdm
from Process.rand5fold import *
from others.evaluate import *
from torch_geometric.nn import GCNConv
import copy
import random
import matplotlib.pyplot as plt
from datetime import datetime
from torch_scatter import scatter_add
from torch.nn import Parameter
from torch_geometric.utils import to_undirected
from torch_geometric.nn.dense import diff_pool
from math import ceil
from torch.nn import Linear
from torch_geometric.nn import DenseGraphConv, GCNConv, dense_mincut_pool
from torch_geometric.utils import to_dense_adj, to_dense_batch
from typing import Optional, Tuple
import torch
from torch import Tensor



def setup_seed(seed):
     th.manual_seed(seed)
     th.cuda.manual_seed_all(seed) 
     np.random.seed(seed)
     random.seed(seed)
     th.backends.cudnn.deterministic = True

setup_seed(2024)

def normalize_adjacency(x, edge_index):
    """
    对无向图的边进行归一化，不考虑自环，每条边的权重都为1。
    
    参数:
    x (Tensor): 节点特征矩阵。
    edge_index (Tensor): 无向图的边索引，形状为 [2, num_edges]。
    
    返回:
    Tensor: 归一化的邻接矩阵。
    """
    # 确定图中节点的数量
    x = x.float()
    num_nodes = x.shape[0]    
    # 移除自环
    self_loops_mask = edge_index[0] != edge_index[1]
    edge_index = edge_index[:, self_loops_mask]
    # 创建边权重张量
    edge_weight = th.ones((edge_index.size(1), ), dtype=th.float32).to(device)
    # 计算每个节点的度
    row, col = edge_index
    edge_weight = edge_weight.to(device)
    #print("edge_weight 类型：", type(edge_weight)) torch.Tensor
    #print("col 类型：", type(col)) torch.Tensor
    #print("num_nodes 类型：", type(num_nodes)) int
    col = col.to(th.int64)
    deg = scatter_add(edge_weight, col, dim=0, dim_size=num_nodes)
    # 计算度的逆平方根
    deg_inv_sqrt = deg.pow(-0.5)
    deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0
    # 应用对称归一化
    edge_weight_normalized = deg_inv_sqrt[row] * edge_weight * deg_inv_sqrt[col]
    # 创建稀疏的归一化邻接矩阵
    normalized_adjacency_sparse = th.sparse.FloatTensor(edge_index, edge_weight_normalized, th.Size([num_nodes, num_nodes]))    
    # 转换为密集矩阵
    normalized_adjacency_dense = normalized_adjacency_sparse.to_dense()
    return normalized_adjacency_dense
def caculation(adjacency_matrix):
    num_nodes = adjacency_matrix.size(0)
    adjacency_matrix = adjacency_matrix.float()

    sibling_matrix = th.mm(adjacency_matrix, adjacency_matrix) + adjacency_matrix

    sibling_matrix[range(num_nodes), range(num_nodes)] = 0

    # mask_hadamard = sibling_matrix.unsqueeze(2).expand(-1, num_nodes, -1)

    mask_hadamard = sibling_matrix.unsqueeze(1).expand(-1, 1, -1).float()
    mask_father = adjacency_matrix.unsqueeze(1).expand(-1, 1, -1).float()

    return mask_father, mask_hadamard


class DynamicLinear(nn.Module):
    def __init__(self, output_features):
        super(DynamicLinear, self).__init__()
        self.output_features = output_features
        self.linear = None

    def forward(self, x):
        if self.linear is None:
            input_features = x.size(-1)
            self.linear = nn.Linear(input_features, self.output_features)
            self.linear.to(x.device)  
        return self.linear(x)

class Interaction_GraphConvolution(nn.Module):
    def __init__(self, in_features, out_features):
        super(Interaction_GraphConvolution, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = Parameter(th.FloatTensor(in_features, out_features))
        self.bias = Parameter(th.FloatTensor(out_features))
        self.reset_parameters()
        
    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, mode='fan_in', nonlinearity='relu')
        nn.init.zeros_(self.bias)  

    def forward(self, node_features, adjacency_matrix, mask_father, mask_hadamard):
        weight_features = th.mm(node_features.float(), self.weight) + self.bias
        
        num_nodes = weight_features.size(0)
        features_expanded = weight_features.unsqueeze(2).expand(-1, -1, num_nodes)
        features_transpose_expanded = weight_features.unsqueeze(0).expand(num_nodes, -1, -1).transpose(1, 2)
        all_hadamard = th.mul(features_expanded, features_transpose_expanded)

        masked_hadamard = all_hadamard * mask_hadamard

        adjacency_matrix = adjacency_matrix.unsqueeze(0)
        masked_hadamard = masked_hadamard.transpose(0, 1).transpose(0, 2)
        same_father_nodes = th.matmul(adjacency_matrix, masked_hadamard)
        same_father_nodes = same_father_nodes.transpose(0, 2).transpose(0, 1)
        same_father_nodes *= mask_father
        
        sum_hadamard = same_father_nodes.sum(dim=2)

        return sum_hadamard

    def __repr__(self):
        return self.__class__.__name__ + ' (' \
               + str(self.in_features) + ' -> ' \
               + str(self.out_features) + ')'

class hard_fc(th.nn.Module):
    def __init__(self, d_in,d_hid, DroPout=0):
        super().__init__()
        self.w_1 = nn.Linear(d_in, d_hid) # position-wise
        self.w_2 = nn.Linear(d_hid, d_in) # position-wise
        self.layer_norm = nn.LayerNorm(d_in, eps=1e-6)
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

class Net(th.nn.Module):
    def __init__(self,in_channels, out_channels, hidden_channels=64):
        super().__init__()
        
        self.conv1 = GCNConv(in_channels, hidden_channels)
        num_nodes = ceil(0.5 * 200)
        self.mlp1 = Linear(hidden_channels, num_nodes)

        self.conv2 = DenseGraphConv(hidden_channels, hidden_channels)
        num_nodes = ceil(0.5 * num_nodes)
        self.mlp2 = Linear(hidden_channels, num_nodes)

        self.conv3 = DenseGraphConv(hidden_channels, hidden_channels)

        self.lin1 = Linear(hidden_channels, hidden_channels)
        self.lin2 = Linear(hidden_channels, out_channels)

    def forward(self, x, edge_index, batch):
        #print('**********',x.shape)
        x = self.conv1(x, edge_index).relu()
        #print('**********',x.shape)

        x, mask = to_dense_batch(x, batch)
        adj = to_dense_adj(edge_index, batch)

        s = self.mlp1(x)
        x, adj, mc1, o1 = dense_mincut_pool(x, adj, s, mask)
        #x, adj, mc1, o1 = diff_pool(x, adj,s, mask)
        #print('**********',x.shape)

        x = self.conv2(x, adj).relu()
        s = self.mlp2(x)

        x, adj, mc2, o2 = dense_mincut_pool(x, adj, s)
        #x, adj, mc2, o2 = diff_pool(x, adj,s)

        x = self.conv3(x, adj)

        x = x.mean(dim=1)   
        x = self.lin1(x).relu()
        x = self.lin2(x)
        #print('**********',x.shape)
        #print('**********',F.log_softmax(x, dim=-1).shape)
        return F.log_softmax(x, dim=-1), mc1 + mc2, o1 + o2


class rumorGCN(th.nn.Module):
    def __init__(self,in_feats,hid_feats,out_feats): 
        super(rumorGCN, self).__init__() 
        self.conv11 = GCNConv(in_feats, hid_feats)
        self.conv1 = Interaction_GraphConvolution(in_feats, hid_feats)
        self.conv2 = GCNConv(hid_feats, out_feats)
        self.conv3 = DenseGraphConv(hid_feats, hid_feats)
        self.fc=th.nn.Linear(2*out_feats,4)
        self.hard_fc1 = hard_fc(out_feats, out_feats)
        self.hard_fc2 = hard_fc(out_feats, out_feats) # optional
        self.net = Net(in_feats, out_feats, hid_feats)
        self.lin1 = Linear(hid_feats, hid_feats)
        self.lin2 = Linear(hid_feats,out_feats)

    def forward(self, data):
        init_x0, init_x, edge_index1, edge_index2 = data.x0, data.x, data.edge_index, data.edge_index2

        x1, _ ,_ = self.net(init_x0, edge_index1,data.batch)
        x1 = F.relu(x1)
        #print('***********',x1.shape)
        x1_g = x1
        x1 = self.hard_fc1(x1)
        x1_t = x1
        x1 = th.cat((x1_g, x1_t), 1)

        '''
        num_nodes = ceil(0.5 * 200)
        x1 = self.conv11(init_x0, edge_index1).relu()       
        x1, mask1 = to_dense_batch(x1, data.batch)
        adj1 = to_dense_adj(edge_index1, data.batch)
        s1 =  th.tensor([num_nodes,4], dtype=torch.long)
        s1 = s1.float().to(device) 
        x1, adj1, mc11, o11 = diff_pool(x1, adj1,s1,mask1)
        print('**********',x1.shape)
        x1 = self.conv3(x1, adj1).relu()
        s1 = self.mlp(x1)
        x1, adj1, mc2, o2 = self.diffpool(x1, adj1,s1)
        x1 = self.conv3(x1, adj1)
        x1 = x1.mean(dim=1)   
        x1 = self.lin1(x1).relu()

        x1,adj1, mc2, o2= diff_pool(init_x0, edge_index1,data.batch)
        x1 = self.conv2(x1, edge_index1)
        x1 = F.relu(x1)
        x1 = scatter_mean(x1, data.batch, dim=0)
        #print('***********',x1.shape)
        x1_g = x1
        x1 = self.hard_fc1(x1)
        x1_t = x1
        x1 = th.cat((x1_g, x1_t), 1)
        #print('***********',x1.shape)'''


        x2, _, _ = self.net(init_x, edge_index2,data.batch)
        x2 = F.relu(x2)
        x2_g = x2
        x2 = self.hard_fc1(x2)
        x2_t = x2 
        x2 = th.cat((x2_g, x2_t), 1)
        x = th.cat((x1, x2), 0)
        y = th.cat((data.y1, data.y2), 0)

        '''
        x2 = self.conv11(init_x, edge_index2)
        x2 = F.relu(x2)
        x2 = self.conv2(x2, edge_index2)
        x2 = F.relu(x2)
        x2 = scatter_mean(x2, data.batch, dim=0)
        x2_g = x2
        x2 = self.hard_fc1(x2)
        x2_t = x2 
        x2 = th.cat((x2_g, x2_t), 1)
        x = th.cat((x1, x2), 0)
        y = th.cat((data.y1, data.y2), 0)'''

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
        div = div / 2
        log = th.log(div)
        SUM = th.sum(log)
        cl_loss = -SUM

        x = self.fc(x) 
        x = F.log_softmax(x, dim=1)

        return x, cl_loss, y

def train_GCN(x_test, x_train,lr, weight_decay,patience,n_epochs,batchsize,dataname):
    model = rumorGCN(768,64,64).to(device) 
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
    early_stopping = EarlyStopping(patience=patience, verbose=True) 

    for epoch in range(n_epochs): 
        traindata_list, testdata_list = loadData(dataname, x_train, x_test, droprate=0.1) # T15 droprate = 0.1
        train_loader = DataLoader(traindata_list, batch_size=batchsize, shuffle=True, num_workers=5)
        test_loader = DataLoader(testdata_list, batch_size=batchsize, shuffle=True, num_workers=5)     
        avg_loss = [] 
        avg_acc = []
        batch_idx = 0
        tqdm_train_loader = tqdm(train_loader)
        NUM=1
        beta=0.001
        for Batch_data in tqdm_train_loader:
            Batch_data.to(device)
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
            val_out, val_cl_loss, y = model(Batch_data)
            val_loss = F.nll_loss(val_out, y)
            temp_val_losses.append(val_loss.item())
            _, val_pred = val_out.max(dim=1)
            correct = val_pred.eq(y).sum().item()
            val_acc = correct / len(y) 
            Acc_all, Acc1, Prec1, Recll1, F1, Acc2, Prec2, Recll2, F2, Acc3, Prec3, Recll3, F3, Acc4, Prec4, Recll4, F4 = evaluation4class(
                val_pred, y) 
            temp_val_Acc_all.append(Acc_all), temp_val_Acc1.append(Acc1), temp_val_Prec1.append(
                Prec1), temp_val_Recll1.append(Recll1), temp_val_F1.append(F1), \
            temp_val_Acc2.append(Acc2), temp_val_Prec2.append(Prec2), temp_val_Recll2.append(
                Recll2), temp_val_F2.append(F2), \
            temp_val_Acc3.append(Acc3), temp_val_Prec3.append(Prec3), temp_val_Recll3.append(
                Recll3), temp_val_F3.append(F3), \
            temp_val_Acc4.append(Acc4), temp_val_Prec4.append(Prec4), temp_val_Recll4.append(
                Recll4), temp_val_F4.append(F4)
            temp_val_accs.append(val_acc)
        val_losses.append(np.mean(temp_val_losses))
        val_accs.append(np.mean(temp_val_accs))
        print("Epoch {:05d} | Val_Loss {:.4f} | Val_Accuracy {:.4f}".format(epoch, np.mean(avg_loss), np.mean(temp_val_losses),
                                                                           np.mean(temp_val_accs)))
        res = ['acc:{:.4f}'.format(np.mean(temp_val_Acc_all)),
               'C1:{:.4f},{:.4f},{:.4f},{:.4f}'.format(np.mean(temp_val_Acc1), np.mean(temp_val_Prec1),
                                                       np.mean(temp_val_Recll1), np.mean(temp_val_F1)),
               'C2:{:.4f},{:.4f},{:.4f},{:.4f}'.format(np.mean(temp_val_Acc2), np.mean(temp_val_Prec2),
                                                       np.mean(temp_val_Recll2), np.mean(temp_val_F2)),
               'C3:{:.4f},{:.4f},{:.4f},{:.4f}'.format(np.mean(temp_val_Acc3), np.mean(temp_val_Prec3),
                                                       np.mean(temp_val_Recll3), np.mean(temp_val_F3)),
               'C4:{:.4f},{:.4f},{:.4f},{:.4f}'.format(np.mean(temp_val_Acc4), np.mean(temp_val_Prec4),
                                                       np.mean(temp_val_Recll4), np.mean(temp_val_F4))]
        print('results:', res)
      
        if epoch > 25:
            early_stopping(np.mean(temp_val_losses), np.mean(temp_val_accs), np.mean(temp_val_F1), np.mean(temp_val_F2),
                        np.mean(temp_val_F3), np.mean(temp_val_F4), model, 'AGCAT', dataname)
        accs =np.mean(temp_val_accs)
        F1 = np.mean(temp_val_F1)
        F2 = np.mean(temp_val_F2)
        F3 = np.mean(temp_val_F3)
        F4 = np.mean(temp_val_F4)
        if early_stopping.early_stop:
            print("Early stopping")
            accs=early_stopping.accs
            F1=early_stopping.F1
            F2 = early_stopping.F2
            F3 = early_stopping.F3
            F4 = early_stopping.F4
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
    fig.savefig('result/' + '{}_accuracy_{}.png'.format(dataname, save_time))

    fig = plt.figure()
    plt.plot(range(1, len(train_losses) + 1), train_losses, color='b', label='train')
    plt.plot(range(1, len(val_losses) + 1), val_losses, color='r', label='dev')
    plt.grid()
    plt.ylabel('loss')
    plt.xlabel('epochs')
    plt.legend()
    plt.xticks(np.arange(1, len(train_losses) + 1, step=4))
    fig.savefig('result/' + '{}_loss_{}.png'.format(dataname, save_time))
    
    return accs,F1,F2,F3,F4


##---------------------------------main---------------------------------------
scale = 1
lr=0.0005 * scale
weight_decay=1e-4
patience=10
n_epochs=200
batchsize=120  
datasetname='Twitter15' # (1)Twitter15  (2)pheme  
#model="GCN" 
device = th.device('cuda:0' if th.cuda.is_available() else 'cpu')
test_accs = [] 
NR_F1 = [] # NR
FR_F1 = [] # FR
TR_F1 = [] # TR
UR_F1 = [] # UR

data_path = './data/Twitter15/'
laebl_path = './data/Twitter15/Twitter15_label_All.txt'

fold0_x_test, fold0_x_train, \
fold1_x_test,  fold1_x_train,\
fold2_x_test, fold2_x_train, \
fold3_x_test, fold3_x_train, \
fold4_x_test,fold4_x_train = load5foldData(data_path,laebl_path)

print('fold0 shape: ', len(fold0_x_test), len(fold0_x_train))
print('fold1 shape: ', len(fold1_x_test), len(fold1_x_train))
print('fold2 shape: ', len(fold2_x_test), len(fold2_x_train))
print('fold3 shape: ', len(fold3_x_test), len(fold3_x_train))
print('fold4 shape: ', len(fold4_x_test), len(fold4_x_train))


accs0, F1_0, F2_0, F3_0, F4_0 = train_GCN(fold0_x_test,fold0_x_train,lr,weight_decay, patience,n_epochs,batchsize,datasetname)
accs1, F1_1, F2_1, F3_1, F4_1 = train_GCN(fold1_x_test,fold1_x_train,lr,weight_decay,patience,n_epochs,batchsize,datasetname)
accs2, F1_2, F2_2, F3_2, F4_2 = train_GCN(fold2_x_test,fold2_x_train,lr,weight_decay,patience,n_epochs,batchsize,datasetname)
accs3, F1_3, F2_3, F3_3, F4_3 = train_GCN(fold3_x_test,fold3_x_train,lr,weight_decay,patience,n_epochs,batchsize,datasetname)
accs4, F1_4, F2_4, F3_4, F4_4 = train_GCN(fold4_x_test,fold4_x_train,lr,weight_decay,patience,n_epochs,batchsize,datasetname)
test_accs.append((accs0+accs1+accs2+accs3+accs4)/5) 
NR_F1.append((F1_0+F1_1+F1_2+F1_3+F1_4)/5) 
FR_F1.append((F2_0 + F2_1 + F2_2 + F2_3 + F2_4) / 5) 
TR_F1.append((F3_0 + F3_1 + F3_2 + F3_3 + F3_4) / 5) 
UR_F1.append((F4_0 + F4_1 + F4_2 + F4_3 + F4_4) / 5)
print("AVG_result: {:.4f}|UR F1: {:.4f}|NR F1: {:.4f}|TR F1: {:.4f}|FR F1: {:.4f}".format(sum(test_accs), sum(NR_F1), sum(FR_F1), sum(TR_F1), sum(UR_F1)))

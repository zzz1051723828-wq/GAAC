import sys,os
from numpy.matrixlib.defmatrix import matrix
sys.path.append(os.getcwd())
from Process.process import * 
import torch as th
import torch.nn as nn
from torch_scatter import scatter_mean
import torch.nn.functional as F
import numpy as np
from torch_geometric.data import DataLoader
from Process.rand5fold import *
from others.evaluate import *
from torch_geometric.nn import SAGPooling
from models.layers import *

class GCN_Net(th.nn.Module): 
    def __init__(self,args): 
        super(GCN_Net, self).__init__() 
        self.args = args
        self.dropout_rate = args.dropout_ratio
        self.conv1 = GCNConv(args.in_feats, args.hid_feats)
        self.conv2 = GCNConv(args.hid_feats, args.out_feats)
        self.pool = SAGPooling(args.in_feats)
        self.hard_fc1 = hard_fc(args.out_feats, args.out_feats)
        self.hard_fc2 = hard_fc(args.out_feats, args.out_feats) # optional
        self.fc1 = th.nn.Linear(args.in_feats,args.out_feats+args.hid_feats)
        self.prelu = th.nn.PReLU()
        self.attention = nn.MultiheadAttention(embed_dim=args.in_feats, num_heads=1)
        self.fc=th.nn.Linear(3*args.hid_feats,4)

    def forward(self, data):
        init_x0, init_x, edge_index1, edge_index2 = data.x0, data.x, data.edge_index, data.edge_index2
        
        x1 = data.x0
        text, _ = self.attention(x1, x1, x1)
        text = F.relu(text)
        text = self.fc1(text)
        text = F.dropout(text, p=self.dropout_rate, training=self.training)
        text = scatter_mean(text,data.batch,dim=0)
        #print('3333^^^^^^^',text.shape) #[120, 128]
        text = F.log_softmax(text, dim=1)
        
        #x1 = self.net(x=init_x0, edge_index=edge_index1, batch=data.batch)
        #print("&&&&&&&&&&",x1.shape)
   
        
        #x1, edge_index1 , _, batch1, _, _ = self.pool(x=init_x0,edge_index=edge_index1,batch=data.batch)
        x1 = self.conv1(init_x0, edge_index1)
        #x1 = F.relu(x1)
        x1, edge_index1 , _, batch1, _, _ = self.pool(x=init_x0,edge_index=edge_index1,batch=data.batch)
        x1 = self.conv1(x1, edge_index1)
        x1 = F.relu(x1)
        x1 = self.conv2(x1, edge_index1)
        x1 = F.relu(x1)
        #print("&&&&&&&&&&",x1.shape)
        x1 = scatter_mean(x1, batch1, dim=0)
        x1_g = x1
        #print("**********",x1_g.shape)
        x1 = self.hard_fc1(x1)
        x1_t = x1
        x1 = th.cat((x1_t, text), 1)
        #out1 = th.cat((x1, text), dim=1)

        #x2,edge_index2,_,batch,_,_ = self.pool(x=init_x, edge_index=edge_index2, batch=data.batch)
        x2 = data.x
        text1, _ = self.attention(x2, x2, x2)
        text1 = F.relu(text1)
        text1 = self.fc1(text1)
        text1 = F.dropout(text1, p=self.dropout_rate, training=self.training)
        text1 = scatter_mean(text1,data.batch,dim=0)
        #print('3333^^^^^^^',text.shape) #[128, 128]
        
        text1 = F.log_softmax(text1, dim=1)     
        
        #x2 = self.net(x=init_x, edge_index=edge_index2, batch=data.batch)
        
        x2 = self.conv1(init_x, edge_index2)
        #x2 = F.relu(x2)
        x2, edge_index2 , _, batch2, _, _ = self.pool(x=init_x, edge_index=edge_index2, batch=data.batch)
        x2 = self.conv1(x2, edge_index2)
        x2 = F.relu(x2)
        x2 = self.conv2(x2, edge_index2)
        x2 = F.relu(x2)
        x2 = scatter_mean(x2, batch2, dim=0)
        x2_g = x2
        x2 = self.hard_fc1(x2)
        x2_t = x2 
        x2 = th.cat((x2_t, text1), 1)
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
        div = div / self.args.batchsize
        log = th.log(div)
        SUM = th.sum(log)
        cl_loss = -SUM

        x = self.fc(x) 
        x = F.log_softmax(x, dim=1)

        return x, cl_loss, y
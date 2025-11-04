import os
import numpy as np
import torch
import random
from torch.utils.data import Dataset
from torch_geometric.data import Data
import pickle
#from transformers import *
import json
from torch.utils.data import DataLoader


# global
# label2id = {
#             "rumor": 0,
#             "non-rumor": 1,
#             }


# global
label2id = {
            "0": 0,
            "1": 1,
            }

def random_pick(list, probabilities): 
    x = random.uniform(0,1)
    cumulative_probability = 0.0 
    for item, item_probability in zip(list, probabilities): 
         cumulative_probability += item_probability 
         if x < cumulative_probability:
               break 
    return item 


class GraphDataset(Dataset):
    def __init__(self, fold_x, droprate): 
        
        self.fold_x = fold_x
        self.droprate = droprate

    def __len__(self):
        return len(self.fold_x)

    def __getitem__(self, index): 
        id =self.fold_x[index]
  
        # ====================================edgeindex========================================

        with open('./data/checked/CHECKED-DATASET/'+ id + '/tree.pkl', 'rb') as t:
            tweets = pickle.load(t)

        dict = {}
        for index, tweet in enumerate(tweets):
            dict[tweet] = index
        #print('dict: ', dict)


        with open('./data/checked/CHECKED-DATASET/'+ id + '/structure.pkl', 'rb') as f:
            inf = pickle.load(f)
        inf = inf[1:]#切片删除列表第一个元素，保留后边的元素
        new_inf = []
        for pair in inf:
            new_pair = []
            for E in pair:
                if E == 'ROOT':
                    break
                E = dict[E]
                new_pair.append(E)
            if E != 'ROOT':
                new_inf.append(new_pair)
        new_inf = np.array(new_inf).T
        edgeindex = new_inf
        # if new_inf.shape[1]>5000:
        #     print(id, new_inf.shape)
        
        #定义无向图
        init_row = list(edgeindex[0]) 
        init_col = list(edgeindex[1]) 
        burow = list(edgeindex[1]) 
        bucol = list(edgeindex[0]) 
        row = init_row + burow 
        col = init_col + bucol
      
        new_edgeindex = [row, col]

       #==================================- dropping + adding + misplacing -===================================#

        choose_list = [1,2,3] # 1-drop 2-add 3-misplace
        probabilities = [0.7,0.2,0.1]# T15: probabilities =  [0.7,0.2,0.1] [0.5,0.3,0.2]
        choose_num = random_pick(choose_list, probabilities)

        if self.droprate > 0:
            if choose_num == 1:
            
                length = len(row)
                poslist = random.sample(range(length), int(length * (1 - self.droprate)))
                poslist = sorted(poslist)
                row2 = list(np.array(row)[poslist])
                col2 = list(np.array(col)[poslist])
                new_edgeindex2 = [row2, col2]
                
            elif choose_num == 2:
                length = len(list(set(sorted(row))))
                add_row = random.sample(range(length), int(length * self.droprate)) 
                add_col = random.sample(range(length), int(length * self.droprate))
                row2 = row + add_row + add_col
                col2 = col + add_col + add_row

                new_edgeindex2 = [row2, col2]
       
            elif choose_num == 3: 
                length = len(init_row)
                mis_index_list = random.sample(range(length), int(length * self.droprate))
                Sort_len = len(list(set(sorted(row))))
                if Sort_len > int(length * self.droprate):
                    mis_value_list = random.sample(range(Sort_len), int(length * self.droprate))
                    for i, item in enumerate(init_row):
                        for mis_i,mis_item in enumerate(mis_index_list):
                            if i == mis_item and mis_value_list[mis_i] != item:
                                init_row[i] = mis_value_list[mis_i]
                    row2 = init_row + init_col
                    col2 = init_col + init_row
                    new_edgeindex2 = [row2, col2]


                else:
                    length = len(row)
                    poslist = random.sample(range(length), int(length * (1 - self.droprate)))
                    poslist = sorted(poslist)
                    row2 = list(np.array(row)[poslist])
                    col2 = list(np.array(col)[poslist])
                    new_edgeindex2 = [row2, col2]
        else:
             new_edgeindex = [row, col]
             new_edgeindex2 = [row, col]

        new_edgeindex2 = [row, col]
        
        
        
        # =========================================X===============================================
        with open('./data/checked/merged_embeddings/' + id + '.json', 'r') as j_f0:
            json_inf0 = json.load(j_f0)
        x0 = np.array(list(json_inf0.values()))
        
        with open('./data/checked/merged_embeddings/' + id + '.json', 'r') as j_f:
            json_inf = json.load(j_f)
        
        x_list = x0
        x = x0
        with open('./data/checked/label.json', 'r') as j_tags:
            tags = json.load(j_tags)
        y = label2id[tags[id]]#读取对应id的标签
        #y = np.array(y)
        if self.droprate > 0:
            if choose_num == 1:
                zero_list = [0]*768
                x_length = len(x_list)
                r_list = random.sample(range(x_length), int(x_length * self.droprate))
                r_list = sorted(r_list)
                for idex, line in enumerate(x_list):
                    for r in r_list:
                        if idex == r:
                            x_list[idex] = zero_list
                
                x2 = np.array(x_list)
                x = x2


        return Data(x0=torch.tensor(x0,dtype=torch.float32),
                    x=torch.tensor(x,dtype=torch.float32), 
                    edge_index=torch.LongTensor(new_edgeindex),
                    edge_index2=torch.LongTensor(new_edgeindex2),
                    y1=torch.LongTensor([y]),
                    y2=torch.LongTensor([y])) 



class test_GraphDataset(Dataset):
    def __init__(self, fold_x, droprate): 
        
        self.fold_x = fold_x
        self.droprate = droprate

    def __len__(self):
        return len(self.fold_x)

    def __getitem__(self, index): 
        id =self.fold_x[index] 
        # ====================================edgeindex==============================================
        with open('./data/checked/CHECKED-DATASET/'+ id + '/tree.pkl', 'rb') as t:
            tweets = pickle.load(t)
        #print(tweets)
        dict = {}
        for index, tweet in enumerate(tweets):
            dict[tweet] = index
        #print('dict: ', dict)

        with open('./data/checked/CHECKED-DATASET/'+ id + '/structure.pkl', 'rb') as f:
            inf = pickle.load(f)

        inf = inf[1:]
        new_inf = []
        for pair in inf:
            new_pair = []
            for E in pair:
                if E == 'ROOT':
                    break
                E = dict[E]
                new_pair.append(E)
            if E != 'ROOT':
                new_inf.append(new_pair)
        new_inf = np.array(new_inf).T
        edgeindex = new_inf
        
        row = list(edgeindex[0]) 
        col = list(edgeindex[1])
        burow = list(edgeindex[1])
        bucol = list(edgeindex[0])
        row.extend(burow)
        col.extend(bucol)

        new_edgeindex = [row, col] 
        new_edgeindex2 = [row, col]


        # =========================================X====================================================
        with open('./data/checked/merged_embeddings/' + id + '.json', 'r') as j_f:
            json_inf = json.load(j_f)
        
        x0 = np.array(list(json_inf.values()))
        
        with open('./data/checked/label.json', 'r') as j_tags:
            json_inf0 = json.load(j_tags)

        x_list = x0
        x = x0
        with open(os.path.join('./data/checked/label.json'), 'r') as j_tags:
            tags = json.load(j_tags)
        y = label2id[tags[id]]    
        return Data(x0=torch.tensor(x0,dtype=torch.float32),
                    x=torch.tensor(x,dtype=torch.float32), 
                    edge_index=torch.LongTensor(new_edgeindex),
                    edge_index2=torch.LongTensor(new_edgeindex2), 
                    y1=torch.LongTensor([y]),
                    y2=torch.LongTensor([y]))



from math import e
import random
from random import shuffle
import os




def load5foldData(data_path,label_path):
    path = data_path
    label_path = label_path

    labelPath = os.path.join(label_path)
    labelset_nonR, labelset_f, labelset_t, labelset_u = ['non-rumor'], ['false'], ['true'], ['unverified']
    # labelset_nonR, labelset_f, labelset_t, labelset_u = ["0"], ["1"], ["0"], ["1"]
    t_path = path
    file_list = os.listdir(t_path)
    print('The len of file_list: ', len(file_list))

    NR,F,T,U = [],[],[],[]
    l1=l2=l3=l4=0
    labelDic = {} 
    for line in open(labelPath): 
        line = line.rstrip() 
        # label, eid = line.split('\t')[0], line.split('\t')[2] 
        label, eid = line.split()[0], line.split()[2] 

        if eid in file_list:
            labelDic[eid] = label.lower() 
                
            if label in labelset_nonR: 
                NR.append(eid)
                l1 += 1
            if labelDic[eid] in labelset_f: # F
                F.append(eid)
                l2 += 1
            if labelDic[eid] in labelset_t: # T
                T.append(eid)
                l3 += 1
            if labelDic[eid] in labelset_u: # U
                U.append(eid)
                l4 += 1
    print(len(labelDic)) 
    print(l1,l2,l3,l4) 
    random.shuffle(NR) 
    random.shuffle(F) 
    random.shuffle(T) 
    random.shuffle(U) 

    
    fold0_x_test,fold1_x_test,fold2_x_test,fold3_x_test,fold4_x_test=[],[],[],[],[] 
    fold0_x_train, fold1_x_train, fold2_x_train, fold3_x_train, fold4_x_train = [], [], [], [], []
    leng1 = int(l1 * 0.2) 
    leng2 = int(l2 * 0.2)
    leng3 = int(l3 * 0.2)
    leng4 = int(l4 * 0.2)

    
    fold0_x_test.extend(NR[0:leng1]) 
    fold0_x_test.extend(F[0:leng2]) 
    fold0_x_test.extend(T[0:leng3]) 
    fold0_x_test.extend(U[0:leng4]) 
    fold0_x_train.extend(NR[leng1:]) 
    fold0_x_train.extend(F[leng2:])
    fold0_x_train.extend(T[leng3:])
    fold0_x_train.extend(U[leng4:])

    fold1_x_train.extend(NR[0:leng1]) 
    fold1_x_train.extend(NR[leng1 * 2:]) 
    fold1_x_train.extend(F[0:leng2]) 
    fold1_x_train.extend(F[leng2 * 2:])
    fold1_x_train.extend(T[0:leng3])
    fold1_x_train.extend(T[leng3 * 2:])
    fold1_x_train.extend(U[0:leng4])
    fold1_x_train.extend(U[leng4 * 2:])
    fold1_x_test.extend(NR[leng1:leng1*2]) 
    fold1_x_test.extend(F[leng2:leng2*2])
    fold1_x_test.extend(T[leng3:leng3*2])
    fold1_x_test.extend(U[leng4:leng4*2])

    fold2_x_train.extend(NR[0:leng1*2])
    fold2_x_train.extend(NR[leng1*3:])
    fold2_x_train.extend(F[0:leng2*2])
    fold2_x_train.extend(F[leng2*3:])
    fold2_x_train.extend(T[0:leng3*2])
    fold2_x_train.extend(T[leng3*3:])
    fold2_x_train.extend(U[0:leng4*2])
    fold2_x_train.extend(U[leng4*3:])
    fold2_x_test.extend(NR[leng1*2:leng1*3])
    fold2_x_test.extend(F[leng2*2:leng2*3])
    fold2_x_test.extend(T[leng3*2:leng3*3])
    fold2_x_test.extend(U[leng4*2:leng4*3])

    fold3_x_train.extend(NR[0:leng1*3]) 
    fold3_x_train.extend(NR[leng1*4:])
    fold3_x_train.extend(F[0:leng2*3])
    fold3_x_train.extend(F[leng2*4:])
    fold3_x_train.extend(T[0:leng3*3])
    fold3_x_train.extend(T[leng3*4:])
    fold3_x_train.extend(U[0:leng4*3])
    fold3_x_train.extend(U[leng4*4:])
    fold3_x_test.extend(NR[leng1*3:leng1*4])
    fold3_x_test.extend(F[leng2*3:leng2*4])
    fold3_x_test.extend(T[leng3*3:leng3*4])
    fold3_x_test.extend(U[leng4*3:leng4*4])

    fold4_x_train.extend(NR[0:leng1*4])
    fold4_x_train.extend(NR[leng1*5:])
    fold4_x_train.extend(F[0:leng2*4])
    fold4_x_train.extend(F[leng2*5:])
    fold4_x_train.extend(T[0:leng3*4])
    fold4_x_train.extend(T[leng3*5:])
    fold4_x_train.extend(U[0:leng4*4])
    fold4_x_train.extend(U[leng4*5:])
    fold4_x_test.extend(NR[leng1*4:leng1*5])
    fold4_x_test.extend(F[leng2*4:leng2*5])
    fold4_x_test.extend(T[leng3*4:leng3*5])
    fold4_x_test.extend(U[leng4*4:leng4*5])


    fold0_test = list(fold0_x_test) 
    shuffle(fold0_test)
    fold0_train = list(fold0_x_train)
    shuffle(fold0_train)
    fold1_test = list(fold1_x_test)
    shuffle(fold1_test)
    fold1_train = list(fold1_x_train)
    shuffle(fold1_train)
    fold2_test = list(fold2_x_test)
    shuffle(fold2_test)
    fold2_train = list(fold2_x_train)
    shuffle(fold2_train)
    fold3_test = list(fold3_x_test)
    shuffle(fold3_test)
    fold3_train = list(fold3_x_train)
    shuffle(fold3_train)
    fold4_test = list(fold4_x_test)
    shuffle(fold4_test)
    fold4_train = list(fold4_x_train)
    shuffle(fold4_train)
    
    return list(fold0_test),list(fold0_train),\
           list(fold1_test),list(fold1_train),\
           list(fold2_test),list(fold2_train),\
           list(fold3_test),list(fold3_train),\
           list(fold4_test), list(fold4_train)

def loadFoldData(obj, data_path, label_path):
    if 'fnn' in obj:
        labelPath = os.path.join(label_path)
        labelset_f, labelset_t = ["0"], ["1"]
        # labelset_nonR, labelset_f, labelset_t, labelset_u = ["0"], ["1"], ["0"], ["1"]
        t_path = data_path
        file_list = os.listdir(t_path)
        print('The len of file_list: ', len(file_list))

        F,T= [],[]
        l1=l2 = 0
        labelDic = {} 
        for line in open(labelPath): 
            line = line.rstrip() 
            # label, eid = line.split('\t')[0], line.split('\t')[2] 
            label, eid = line.split()[0], line.split()[1] 

            if eid in file_list:
                labelDic[eid] = label.lower() 
                    
                if label in labelset_f:  # F
                    F.append(eid)
                    l1 += 1
                if labelDic[eid] in labelset_t: # T
                    T.append(eid)
                    l2 += 1
        print(len(labelDic)) 

        idx = list(labelDic.keys())
        random.shuffle(idx)

        # print(l1,l2) 
        # random.shuffle(F) 
        # random.shuffle(T) 
        # print(f'^^^^^^^^^^^^^^^^^^^^^^^^^\n正样本为：{T}\n负样本为：{F}') 
        # print(l1,l2) 
        # fold0_x_test, fold1_x_test, fold2_x_test, fold3_x_test, fold4_x_test=[],[],[],[],[] 
        # fold0_x_train, fold1_x_train, fold2_x_train, fold3_x_train, fold4_x_train = [], [], [], [], []


        fold_x_test, fold1_x_test, fold2_x_test, fold3_x_test, fold4_x_test=[],[],[],[],[] 
        fold_x_train, fold1_x_train, fold2_x_train, fold3_x_train, fold4_x_train = [], [], [], [], []

        # leng1 = int(l1 * 0.2) 
        leng2 = int(len(idx) * 0.2)

        print(f'训练集个数为：{len(idx)-leng2}\n测试集个数为:{leng2}')
        fold_x_test = idx[0:leng2]
        fold_x_train = idx[leng2:]

    return fold_x_test,fold_x_train


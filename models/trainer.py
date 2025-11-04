import sys
sys.path.append("/Data/yangmei/111/models")
from utils import loadData
from model import *
from layers import *
import sys,os
sys.path.append(os.getcwd())
from Process.process import * 
import torch as th
import torch.nn.functional as F
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.distributed as dist
import numpy as np
from others.earlystopping import EarlyStopping
from torch_geometric.data import DataLoader
from tqdm import tqdm
from Process.rand5fold import *
from others.evaluate import *
import sys
from sklearn.metrics import classification_report

# sys.path.append("/Data/yangmei/111")
from models.evaluate import evaluation4class, evaluationclass
class Trainer(object):
    def __init__(self,args):
        super(Trainer,self).__init__()
        self.args = args
    def train_GCN(self, x_test, x_train, iter):
        model = GCN_Net(self.args).to(self.args.device) 
        # 1. 初始化进程组（仅在 DDP 模式下需要）
        # dist.init_process_group(backend='nccl')  # 使用 NCCL 后端
        # model = DDP(model.to(f'cuda:{dist.get_rank()}'))  # 每个进程使用不同的 GPU
        # 检查是否有多个 GPU
        # if torch.cuda.device_count() > 1:
        #     print(f"Using {torch.cuda.device_count()} GPUs!")
            # model = nn.DataParallel(model)  # 自动使用所有可用的 GPU


        fgm = FGM(model)
        for para in model.hard_fc1.parameters():
            para.requires_grad = False
        for para in model.hard_fc2.parameters():
            para.requires_grad = False
        optimizer = th.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=self.args.lr, weight_decay=self.args.weight_decay)
        
        # optional ------ S1 ----------
        for para in model.hard_fc1.parameters():
            para.requires_grad = True
        for para in model.hard_fc2.parameters():
            para.requires_grad = True
        optimizer_hard = th.optim.SGD([{'params': model.hard_fc1.parameters()},
                                        {'params': model.hard_fc2.parameters()}], lr=0.001)

        model.train() 
        train_losses = []
        val_losses = []
        train_accs = []
        val_accs = []
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True) 
        for epoch in range(self.args.n_epochs): 
            traindata_list, testdata_list = loadData(self.args.data_path, self.args.open_path_1, self.args.open_path_2, self.args.open_path_3, x_train, x_test, droprate=0.1) # T15 droprate = 0.1
            # print(traindata_list, testdata_list)#测试点
            
            train_loader = DataLoader(traindata_list, batch_size=self.args.batchsize, shuffle=True, num_workers=20)
            test_loader = DataLoader(testdata_list, batch_size=self.args.batchsize, shuffle=True, num_workers=20)     
            avg_loss = [] 
            avg_acc = []
            batch_idx = 0
            tqdm_train_loader = tqdm(train_loader)
            NUM=1
            beta=0.001
            for Batch_data in tqdm_train_loader:
                Batch_data.to(self.args.device)
                out_labels, cl_loss, y = model(Batch_data) 
                # print(f"Training results: ->out_labels:{out_labels}\ncl_loss{cl_loss}\ny:{y}")

                finalloss = F.nll_loss(out_labels,y)
                loss = finalloss + beta*cl_loss
                avg_loss.append(loss.item())
                # print(f"###########Train Loss:{loss}##############")

                optimizer.zero_grad()
                loss.backward()
                fgm.attack()
                out_labels, cl_loss, y = model(Batch_data) 
                finalloss = F.nll_loss(out_labels,y)
                loss_adv = finalloss + beta*cl_loss
                loss_adv.backward()
                fgm.restore()
                optimizer.step()

                _, pred = out_labels.max(dim=-1)
                correct = pred.eq(y).sum().item()
                train_acc = correct / len(y) 
                avg_acc.append(train_acc)
                #print("Epoch {:05d} | Batch{:02d} | Train_Loss {:.4f}| Train_Accuracy {:.4f}".format(epoch, batch_idx,loss.item(),train_acc))
                print("Iter {:03d} | Epoch {:03d} | Batch{:02d} | Train_Loss {:.4f}| Train_Accuracy {:.4f}".format(iter,epoch, batch_idx, loss.item(), train_acc))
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
                Batch_data.to(self.args.device)
                # print(Batch_data)#测试点
                val_out, val_cl_loss, y = model(Batch_data)
                val_loss = F.nll_loss(val_out, y)
                temp_val_losses.append(val_loss.item())
                _, val_pred = val_out.max(dim=1)
                correct = val_pred.eq(y).sum().item()
                val_acc = correct / len(y) 

                '''#针对四分类问题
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
                '''
                # 针对2分类问题
                Acc_all, Acc1, Prec1, Recll1, F1, Acc2, Prec2, Recll2, F2 = evaluationclass(val_pred, y)  
                temp_val_Acc_all.append(Acc_all), temp_val_Acc1.append(Acc1), temp_val_Prec1.append(Prec1), temp_val_Recll1.append(Recll1), temp_val_F1.append(F1), \
                temp_val_Acc2.append(Acc2), temp_val_Prec2.append(Prec2), temp_val_Recll2.append(Recll2), temp_val_F2.append(F2)
                temp_val_accs.append(val_acc)

                # print(classification_report(val_pred.cpu(), y.cpu()))

            val_losses.append(np.mean(temp_val_losses))
            val_accs.append(np.mean(temp_val_accs))
            print("Epoch {:05d} | Val_Loss {:.4f} | Val_Accuracy {:.4f}".format(epoch, np.mean(avg_loss), np.mean(temp_val_losses), np.mean(temp_val_accs)))
            res = ['acc:{:.4f}'.format(np.mean(temp_val_Acc_all)),
                'C1:{:.4f},{:.4f},{:.4f},{:.4f}'.format(np.mean(temp_val_Acc1), np.mean(temp_val_Prec1),
                                                        np.mean(temp_val_Recll1), np.mean(temp_val_F1)),
                'C2:{:.4f},{:.4f},{:.4f},{:.4f}'.format(np.mean(temp_val_Acc2), np.mean(temp_val_Prec2),
                                                        np.mean(temp_val_Recll2), np.mean(temp_val_F2)),
                # 'C3:{:.4f},{:.4f},{:.4f},{:.4f}'.format(np.mean(temp_val_Acc3), np.mean(temp_val_Prec3),
                #                                         np.mean(temp_val_Recll3), np.mean(temp_val_F3)),
                # 'C4:{:.4f},{:.4f},{:.4f},{:.4f}'.format(np.mean(temp_val_Acc4), np.mean(temp_val_Prec4),
                #                                         np.mean(temp_val_Recll4), np.mean(temp_val_F4))
                                                        ]
            print('results:', res)
        
            if epoch > 25:
                early_stopping(np.mean(temp_val_losses), np.mean(temp_val_accs), np.mean(temp_val_F1), np.mean(temp_val_F2),
                            np.mean(temp_val_F3), np.mean(temp_val_F4), model, 'AGCAT', self.args.dataname)
            accs =np.mean(temp_val_accs)
            F1 = np.mean(temp_val_F1)
            F2 = np.mean(temp_val_F2)
            # F3 = np.mean(temp_val_F3)
            # F4 = np.mean(temp_val_F4)
            if early_stopping.early_stop:
                print("Early stopping")
                accs=early_stopping.accs
                F1=early_stopping.F1
                F2 = early_stopping.F2
                # F3 = early_stopping.F3
                # F4 = early_stopping.F4
                break
        
        '''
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
        fig.savefig('result/' + '{}_accuracy_{}.png'.format(self.args.dataname, save_time))

        fig = plt.figure()
        plt.plot(range(1, len(train_losses) + 1), train_losses, color='b', label='train')
        plt.plot(range(1, len(val_losses) + 1), val_losses, color='r', label='dev')
        plt.grid()
        plt.ylabel('loss')
        plt.xlabel('epochs')
        plt.legend()
        plt.xticks(np.arange(1, len(train_losses) + 1, step=4))
        fig.savefig('result/' + '{}_loss_{}.png'.format(self.args.dataname, save_time))'''

        # return accs,F1,F2,F3,F4
        return accs, F1, F2
from torch.cuda.amp import autocast, GradScaler
from torch_geometric.loader import DataLoader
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
sys.path.append("/Data/yangmei/111")
from models.evaluate import evaluation4class


def dynamic_batch(dataset, max_nodes=20000):
    """按最大节点数动态拼 batch，避免显存爆炸"""
    batch, count = [], 0
    for data in dataset:
        if count + data.num_nodes > max_nodes and len(batch) > 0:
            yield batch
            batch, count = [], 0
        batch.append(data)
        count += data.num_nodes
    if len(batch) > 0:
        yield batch

class Trainer(object):
    def __init__(self, args):
        super(Trainer, self).__init__()
        self.args = args

    def train_GCN(self, x_test, x_train, iter):
        model = GCN_Net(self.args).to(self.args.device)
        fgm = FGM(model)

        # 先冻结 hard_fc 层
        for para in model.hard_fc1.parameters():
            para.requires_grad = False
        for para in model.hard_fc2.parameters():
            para.requires_grad = False

        optimizer = th.optim.Adam(
            filter(lambda p: p.requires_grad, model.parameters()), 
            lr=self.args.lr, weight_decay=self.args.weight_decay
        )

        # 再解冻 hard_fc 层
        for para in model.hard_fc1.parameters():
            para.requires_grad = True
        for para in model.hard_fc2.parameters():
            para.requires_grad = True

        optimizer_hard = th.optim.SGD(
            [{'params': model.hard_fc1.parameters()},
             {'params': model.hard_fc2.parameters()}],
            lr=0.001
        )

        # AMP 工具
        scaler = GradScaler()

        train_losses, val_losses = [], []
        train_accs, val_accs = [], []
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)

        for epoch in range(self.args.n_epochs):
            traindata_list, testdata_list = loadData(
                self.args.data_path, self.args.open_path_1, self.args.open_path_2, self.args.open_path_3, 
                x_train, x_test, droprate=0.1
            )

            # --- 动态 batch：train ---
            train_batches = []
            for batch in dynamic_batch(traindata_list, max_nodes=20000):
                train_batches.append(DataLoader(batch, batch_size=len(batch), shuffle=True))

            # --- 动态 batch：test ---
            test_batches = []
            for batch in dynamic_batch(testdata_list, max_nodes=20000):
                test_batches.append(DataLoader(batch, batch_size=len(batch), shuffle=False))

            avg_loss, avg_acc = [], []
            model.train()

            for train_loader in train_batches:
                for Batch_data in tqdm(train_loader):
                    Batch_data = Batch_data.to(self.args.device)

                    optimizer.zero_grad()
                    with autocast():   # 开启 AMP
                        out_labels, cl_loss, y = model(Batch_data)
                        finalloss = F.nll_loss(out_labels, y)
                        loss = finalloss + 0.001 * cl_loss

                    scaler.scale(loss).backward()

                    # --- FGM 对抗训练 ---
                    fgm.attack()
                    with autocast():
                        out_labels_adv, cl_loss_adv, y_adv = model(Batch_data)
                        finalloss_adv = F.nll_loss(out_labels_adv, y_adv)
                        loss_adv = finalloss_adv + 0.001 * cl_loss_adv
                    scaler.scale(loss_adv).backward()
                    fgm.restore()

                    scaler.step(optimizer)
                    scaler.update()

                    _, pred = out_labels.max(dim=-1)
                    correct = pred.eq(y).sum().item()
                    train_acc = correct / len(y)
                    avg_loss.append(loss.item())
                    avg_acc.append(train_acc)

                    print("Iter {:03d} | Epoch {:05d} | Train_Loss {:.4f} | Train_Acc {:.4f}".format(
                        iter, epoch, loss.item(), train_acc
                    ))

                    del loss, out_labels, cl_loss, finalloss, loss_adv
                    th.cuda.empty_cache()

            train_losses.append(np.mean(avg_loss))
            train_accs.append(np.mean(avg_acc))

            # --- 验证 ---
            val_losses_epoch, val_accs_epoch = [], []
            temp_val_F1, temp_val_F2, temp_val_F3, temp_val_F4 = [], [], [], []

            model.eval()
            with th.no_grad():
                for test_loader in test_batches:
                    for Batch_data in tqdm(test_loader):
                        Batch_data = Batch_data.to(self.args.device)
                        with autocast():
                            val_out, val_cl_loss, y = model(Batch_data)
                            val_loss = F.nll_loss(val_out, y)
                        val_losses_epoch.append(val_loss.item())

                        _, val_pred = val_out.max(dim=1)
                        correct = val_pred.eq(y).sum().item()
                        val_acc = correct / len(y)
                        val_accs_epoch.append(val_acc)

                        _, _, _, _, F1, _, _, _, F2, _, _, _, F3, _, _, _, F4 = evaluation4class(val_pred, y)
                        temp_val_F1.append(F1)
                        temp_val_F2.append(F2)
                        temp_val_F3.append(F3)
                        temp_val_F4.append(F4)

            val_losses.append(np.mean(val_losses_epoch))
            val_accs.append(np.mean(val_accs_epoch))

            print("Epoch {:05d} | Val_Loss {:.4f} | Val_Acc {:.4f}".format(
                epoch, np.mean(val_losses_epoch), np.mean(val_accs_epoch)
            ))

            if epoch > 25:
                early_stopping(np.mean(val_losses_epoch), np.mean(val_accs_epoch),
                               np.mean(temp_val_F1), np.mean(temp_val_F2),
                               np.mean(temp_val_F3), np.mean(temp_val_F4),
                               model, 'AGCAT', self.args.dataname)

            if early_stopping.early_stop:
                print("Early stopping")
                return early_stopping.accs, early_stopping.F1, early_stopping.F2, early_stopping.F3, early_stopping.F4

        return np.mean(val_accs), np.mean(temp_val_F1), np.mean(temp_val_F2), np.mean(temp_val_F3), np.mean(temp_val_F4)

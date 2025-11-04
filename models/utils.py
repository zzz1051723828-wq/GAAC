import torch as th
import numpy as np
import random
import os
from Process.datasetT import GraphDataset, test_GraphDataset

cwd=os.getcwd()

def setup_seed(seed):
     th.manual_seed(seed)
     th.cuda.manual_seed_all(seed) 
     np.random.seed(seed)
     random.seed(seed)
     th.backends.cudnn.deterministic = True
     


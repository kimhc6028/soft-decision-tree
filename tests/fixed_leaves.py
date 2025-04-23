import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.model import SoftDecisionTree
from utils.general import SoftTreeArgs
import torch
import torch.nn as nn
import torch.nn.functional as F

tree_args = SoftTreeArgs(4,2,max_depth=3)
tree_args._set_even_leaf_dist()
print(tree_args.leaf_dist)

for t in tree_args.leaf_dist.values():
    print(F.softmax(t))
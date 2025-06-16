import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import matplotlib.pyplot as plt
from src.model import SoftDecisionTree
from utils.general import SoftTreeArgs
import numpy as np
import utils.tuning as tuning
import torch
from torchvision import datasets
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import MinMaxScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import torch.nn.functional as F
from torch import nn, optim, autograd

#MODEL CLASSES

class ConvNet(nn.Module):
    def __init__(self,input_shape=(14,14),output_dim=1,grey_scale=False):
        super(ConvNet,self).__init__()
        self.grey_scale = grey_scale
        h,w = input_shape
        if grey_scale:
            self.conv1 = nn.Conv2d(in_channels=1,out_channels=1,kernel_size=3,padding=1)
            self.pool = nn.MaxPool2d(2,2)
            self.lin1 = nn.Linear((h//2)*(w//2),output_dim)
        else:
            self.conv1 = nn.Conv2d(in_channels=2,out_channels=1,kernel_size=3,padding=1)
            self.pool = nn.MaxPool2d(2,2)
            self.lin1 = nn.Linear((h//2)*(w//2),output_dim)

        self.weight = [self.conv1.weight]+[self.lin1.weight]
        self.bias = [self.conv1.bias]+[self.lin1.bias]
    def forward(self,x):
        x = self.conv1(x)
        x = F.relu(x)
        x = self.pool(x)
        x = torch.flatten(x,1)
        x  = self.lin1(x)
        return x

#Data processing
#torch.manual_seed(0)

mnist = datasets.MNIST(root='~/datasets/mnist', train=True,download=True)
train_imgs,train_labels = mnist.data[:50000].float(), mnist.targets[:50000]
val_imgs, val_labels = mnist.data[50000:].float(),mnist.targets[50000:]

#binarising train and val labels
train_labels = (train_labels>4).float()
val_labels = (val_labels>4).float()
def add_noise(labels,e):
    flip = (torch.rand(len(labels))<e).float()
    noisy_labels = torch.abs(flip-labels)
    return noisy_labels

train_labels = add_noise(train_labels,0.25)
val_labels = add_noise(val_labels,0.25)

def make_envs(img_list:list,label_list:list,e_list:list,batch_size=None,random_seed=None):
    """
    This function takes a list of image batches and corresponding labels and environment parameter e and
    returns a list of torch dataloaders each one corresponding to the environment defined by e_list

    """
    try:
        assert len(img_list)==len(label_list)
        assert len(label_list)==len(e_list)
    except:
        raise Exception(f"Expected imgs,labels and e_list to be lists of equal length.")
    
    if random_seed==None:
        pass
    else:
        torch.manual_seed(random_seed)
    
    envs = []
    X = []
    y = []

    for id,e in enumerate(e_list):
        try:
            assert e>= 0 and e<=1
        except:
            raise Exception(f"e should be a list of probabilities. Instead got {e} in position {id}.")
        
        imgs = img_list[id]
        labels = label_list[id].long()
        if batch_size==None:
            batch_size = len(imgs)

        flip = (torch.rand(len(labels))<e).float()
        colour = torch.abs(flip-labels)
        imgs = imgs.reshape((-1,28,28))[:,::2,::2]
        coloured_imgs = torch.stack([imgs,imgs],dim=1)
        coloured_imgs[torch.tensor(range(len(imgs))),(1-colour).long(),:,:] *= 0
        coloured_imgs /= 255.0
        X.append(coloured_imgs)
        y.append(labels)
        
        envs.append(DataLoader(TensorDataset(coloured_imgs,labels),batch_size=batch_size))
    
    X,y = torch.cat(X),torch.cat(y).long()
    erm_loader = DataLoader(TensorDataset(X,y),batch_size=batch_size)
    return {'irm_envs':envs, 'erm_loader':erm_loader, 'raw_data':(X,y)}

img_list = [train_imgs[::10],train_imgs[1::10]]
label_list = [train_labels[::10],train_labels[1::10]]
envs_train = [0.2,0.1]
envs_val = [0.9]

train_data = make_envs(img_list,label_list,envs_train,random_seed=0,batch_size=1000)
val_loader = make_envs([val_imgs],[val_labels],envs_val)['erm_loader']


train_envs = train_data['irm_envs']
train_loader = train_data['erm_loader']
X_raw,y_raw = train_data['raw_data']

best_lr = 0.05 #0.1
best_l1_feat = 0.001 #100
best_l1_tree = 1 #10
best_penalty_weight = 0.1 #1
best_penalty_anneal = 95 #95

init_values = {}
#pre-train a ConvNet and then use this as the initial value for the node functions
tree_args = SoftTreeArgs(in_features=(14,14),output_dim=2,max_depth=3,lr=best_lr,node_func=ConvNet,init_values=init_values)
soft_tree = SoftDecisionTree(tree_args)
for epoch in range(1,101):
    soft_tree.train_erm(train_loader,epoch,l1_weight_tree=best_l1_tree,fix_leaves=True)
    #soft_tree.train_irm(train_envs,epoch,penalty_anneal_iters=best_penalty_anneal,penalty_weight=best_penalty_weight,
                        #l1_weight_feat=best_l1_feat,l1_weight_tree=best_l1_tree)
    #import pdb; pdb.set_trace()


"""erm_mlp = MLP(hidden_dim=256).to(device)
irm_mlp = MLP().to(device)
oracle_mlp = MLP(hidden_dim=83,grey_scale=True).to(device)

def mean_nll(logits,y):
    return nn.functional.binary_cross_entropy_with_logits(logits,y)

def mean_acc(logits,y):
    pred = (logits>0).float()
    return (torch.abs((pred-y))).float().mean()

def inv_penalty(logits,y):
    scale = torch.tensor(1.).to(device).requires_grad_()
    loss = mean_nll(logits*scale,y)
    grad = autograd.grad(loss,[scale],create_graph=True)[0]
    return torch.sum(grad**2)"""
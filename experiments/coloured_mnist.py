import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import matplotlib.pyplot as plt
from src.model import SoftDecisionTree
from utils.general import SoftTreeArgs,init_hard_tree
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
import copy
import pickle
from scipy import stats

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
            self.conv1 = nn.Conv2d(in_channels=2,out_channels=32,kernel_size=3,padding=1)
            self.pool1 = nn.MaxPool2d(2,2)
            self.conv2 = nn.Conv2d(in_channels=32,out_channels=64,kernel_size=3,padding=1)
            self.pool2 = nn.MaxPool2d(2,2)
            self.lin1 = nn.Linear(64*(h//4)*(w//4),128)
            self.lin2= nn.Linear(128,output_dim)

        self.weight = [self.conv1.weight]+[self.lin1.weight]+[self.conv2.weight]+[self.lin2.weight]
        self.bias = [self.conv1.bias]+[self.lin1.bias]+[self.conv2.bias]+[self.lin2.bias]
        self.output_dim = output_dim 
        self.layers = [self.conv1,self.conv2,self.lin1,self.lin2]
    def forward(self,x):
        x = F.relu(self.conv1(x))
        x = self.pool1(x)
        x = F.relu(self.conv2(x))
        x = self.pool2(x)
        x = torch.flatten(x,1)
        x  = self.lin2(self.lin1(x))
        return x

#Data processing
#torch.manual_seed(0)

mnist = datasets.MNIST(root='~/datasets/mnist', train=True,download=True)
train_imgs,train_labels = mnist.data[:50000].float(), mnist.targets[:50000]
val_imgs, val_labels = mnist.data[50000:].float(),mnist.targets[50000:]

mnist_loader = DataLoader(TensorDataset(train_imgs,train_labels))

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
val_loader = make_envs([val_imgs],[val_labels],envs_val,batch_size=val_imgs.shape[0])['erm_loader']


train_envs = train_data['irm_envs']
train_loader = train_data['erm_loader']
X_raw,y_raw = train_data['raw_data']

best_lr = 0.01 #0.1
best_l1_feat = 0. #100
best_l1_tree = 0. #10
best_penalty_weight = 1 #1
best_penalty_anneal = 10 #95

def penalty(logits, y):
    scale = torch.tensor(1.).requires_grad_()
    loss = F.binary_cross_entropy_with_logits(logits * scale, y)
    grad = autograd.grad(loss, [scale], create_graph=True)[0]
    return torch.sum(grad**2)
#pre-training a single CNN with a linear and softmax layer on top (a root node of a tree of depth 0)
def train_cnn(cnn,num_epochs,penalty_weight=0.,penalty_anneal_iters=10,l2_reg_weight=0.1):
    classifier = nn.Linear(in_features=cnn.output_dim,out_features=2)
    param_list = list(cnn.parameters())+list(classifier.parameters())
    optimiser = optim.Adam(param_list,lr=0.01) #optim.SGD(param_list,lr=0.01) #
    for epoch in range(1,num_epochs+1):
        for i,(data,target) in enumerate(train_loader):
            batch_size = data.shape[0]
            target_one_hot = torch.full(size=(target.shape[0],2),fill_value=0.)
            target_one_hot.scatter_(1,target.view(-1,1),1.)
            logits = classifier(F.relu(cnn(data)))
            #train_loss = F.binary_cross_entropy_with_logits(logits,target_one_hot)
            pred = F.softmax(classifier(F.relu(cnn(data))),dim=1)
            eps = 1e-10   
            pred_clipped = torch.clamp(pred, eps, 1 - eps)
            loss = torch.bmm(target_one_hot.view(batch_size,1,-1),torch.log(pred_clipped).view(batch_size,-1,1))
            loss = torch.mean(-1*loss)
            if epoch > penalty_anneal_iters:
                loss += penalty_weight*penalty(logits,target_one_hot)
            #for w in param_list:
                #loss += l2_reg_weight*w.norm().pow(2)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            print(f"Epoch {epoch}  Batch [{i+1}/{len(train_loader)}] \t Loss: {loss:.4f}")

        val_data,val_target = next(iter(train_loader))
        val_pred = torch.argmax(classifier(cnn(val_data)),dim=1)
        correct = torch.sum(val_pred==val_target)
        print(f"Train Accuracy: {100*correct/val_target.shape[0]:.2f}%")
    return classifier

#pre-train a ConvNet and then use this as the initial value for the node functions
def experiment(num_trials,max_depth,pre_train_epochs=50,total_num_epochs=100,save_results=False):
    cnn_erm_acc = []
    cnn_irm_acc = []
    soft_tree_erm_acc = []
    soft_tree_irm_acc = []
    for trial in range(num_trials):
        pre_trained_cnn = ConvNet(output_dim=10)
        _ = train_cnn(pre_trained_cnn,num_epochs=pre_train_epochs,penalty_anneal_iters=total_num_epochs)
        cnn_erm = ConvNet(output_dim=10)
        cnn_irm = ConvNet(output_dim=10)
    
        tree_args = SoftTreeArgs(in_features=10,output_dim=2,max_depth=max_depth,lr=best_lr,device='cpu')
        tree_args.set_alternating_leaf_dist_()
        soft_tree_erm = SoftDecisionTree(tree_args,phi=pre_trained_cnn.to(tree_args.device))
        soft_tree_irm = SoftDecisionTree(tree_args,phi=copy.deepcopy(pre_trained_cnn).to(tree_args.device))
        print(f"cnn (erm) training {trial+1}")
        clf_erm = train_cnn(cnn_erm,num_epochs=total_num_epochs,penalty_anneal_iters=total_num_epochs)
        print(f"cnn (irm) training {trial+1}")
        clf_irm = train_cnn(cnn_irm,num_epochs=total_num_epochs,penalty_anneal_iters=10,penalty_weight=1.)
        print(f"ERM Training {trial+1}")
        for epoch in range(1,total_num_epochs-pre_train_epochs+1):
            soft_tree_erm.train_erm(train_loader,epoch,l1_weight_tree=best_l1_tree,fix_leaves=True)

        print(f"IRM Training {trial+1}")
        for epoch in range(1,total_num_epochs-pre_train_epochs+1):
            soft_tree_irm.train_irm(train_envs,epoch,penalty_anneal_iters=best_penalty_anneal,penalty_weight=best_penalty_weight,
                                l1_weight_feat=best_l1_feat,l1_weight_tree=best_l1_tree,fix_leaves=True)
            
        val_data,val_target = next(iter(val_loader))
        val_pred_erm,val_pred_irm = torch.argmax(clf_erm(cnn_erm(val_data)),dim=1),torch.argmax(clf_irm(cnn_irm(val_data)),dim=1)
        correct_erm,correct_irm = torch.sum(val_pred_erm==val_target),torch.sum(val_pred_irm==val_target)
    
        cnn_erm_acc.append(100*correct_erm/val_target.shape[0])
        cnn_irm_acc.append(100*correct_irm/val_target.shape[0])
        soft_tree_erm_acc.append(soft_tree_erm.test_(val_loader,print_result=False,return_stats=True)['acc'])
        soft_tree_irm_acc.append(soft_tree_irm.test_(val_loader,print_result=False,return_stats=True)['acc'])
    
    print(f"cnn (erm) test accuracy:{np.mean(cnn_erm_acc):.2f}%")
    print(f"cnn (irm) test accuracy:{np.mean(cnn_erm_acc):.2f}%")
    print(f"soft tree (erm) test accuracy:{np.mean(soft_tree_erm_acc):.2f}%")
    print(f"soft tree (irm) test accuracy:{np.mean(soft_tree_irm_acc):.2f}%")

    acc = {'cnn_erm':cnn_erm_acc,'cnn_irm':cnn_irm_acc,
           'soft tree (erm)':soft_tree_erm_acc,'soft tree (irm)':soft_tree_irm_acc}
    if save_results:
            with open("experiments/synthetic/results/coloured-mnist","wb") as file:
                pickle.dump(acc,file)
    
    return acc
    
def compute_error_bars(results:dict,confidence=0.95):
    results_with_error_bars = {}
    for model in results.keys():
        output = results[model]
        n_runs = len(output)
        std_output = np.std(output,axis=0,ddof=1)
        standard_error = std_output/np.sqrt(n_runs)
        t_critical = stats.t.ppf((1 + confidence) / 2, df=n_runs - 1)
        error = t_critical*standard_error
        output_mean = np.mean(output)
        output_lower = max(output_mean-standard_error,0)
        output_upper = min(output_mean+standard_error,100)

        results_with_error_bars[model] = (output_lower,output_mean,output_upper)

    return results_with_error_bars

#results_with_error_bars = compute_error_bars(experiment(10,2,pre_train_epochs=50,save_results=True))
with open("experiments/synthetic/results/coloured-mnist","rb") as file:
     acc = pickle.load(file) 

plt.violinplot([acc[model] for model in acc.keys()],showmeans=True,showextrema=True)
plt.title('OOD Performance (Coloured-MNIST)', fontsize=16)
plt.xlabel('Model', fontsize=12)
plt.ylabel('Accuracy (%)', fontsize=12)
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.xticks(rotation=0, ha='center',labels=[model for model in acc.keys()],ticks=range(1,len(acc)+1))
plt.show()
results_with_error_bars = compute_error_bars(acc) #diictonary with model name as keys and (low,mean,upper) values as values
x_axis = list(results_with_error_bars.keys())
y_mean = [results_with_error_bars[k][1] for k in x_axis]
y_lower = [results_with_error_bars[k][0] for k in x_axis]
y_upper = [results_with_error_bars[k][2] for k in x_axis]
yerr_lower = np.array(y_mean) - np.array(y_lower)
yerr_upper = np.array(y_upper) - np.array(y_mean)
yerr = np.array([yerr_lower, yerr_upper])

plt.figure(figsize=(10, 6)) 
plt.errorbar(
    x_axis,
    y_mean,
    yerr=yerr,
    fmt='o',          # Format string: 'o' for circles, '-' for line, '--' for dashed line etc.
                      # 'o-' would plot points connected by a line
    capsize=5,        # Length of the error bar caps
    color='blue',     # Color of the points and error bars
    ecolor='grey',    # Color of the error bar lines (can be different from 'color')
    marker='o',       # Marker style for data points
    markersize=8,     # Size of the data point markers
    linestyle='None',    # Line style connecting the points (if fmt doesn't specify it)
    linewidth=1.5,
    label='Mean Accuracy with standard error bars' # Label for the legend
)

plt.title('OOD Performance (Coloured-MNIST)', fontsize=16)
plt.xlabel('Model', fontsize=12)
plt.ylabel('Accuracy (%)', fontsize=12)
plt.xticks(rotation=45, ha='right') # Rotate x-axis labels for readability if they overlap
plt.grid(axis='y', linestyle='--', alpha=0.7) # Add a grid for easier reading of y-values
plt.ylim(min(y_lower) * 0.95, max(y_upper) * 1.05) # Adjust y-axis limits to fit error bars
plt.legend()
plt.tight_layout() # Adjust layout to prevent labels from being cut off
plt.show()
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
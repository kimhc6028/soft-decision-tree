import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import matplotlib.pyplot as plt
from src.model import SoftDecisionTree
from utils.general import SoftTreeArgs, init_hard_tree,decision_tree_penalty, new_tree_penalty,invariant_feature_selection
import numpy as np
import torch
import torch.nn as nn
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import pickle
from generate_data import generate_and_save,func_stochastic
from utils.featuriser import FeatureMask

#LOADING DATA
LOAD_NEW_DATA = False
curr_dir = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(curr_dir,"data/umbrella_data.pickle")
if os.path.exists(file_path) and not LOAD_NEW_DATA:
    print("loading existing data..")
    with open(file_path,'rb') as file:
        train_data,test_data,best_params = pickle.load(file)
else:
    print(f"generating new data..")
    train_envs = [0.05,0.1,0.6] #if we bring an umbrella, we are likely to also bring a raincoat 0.1,0.2,0.3
    val_envs = [0.75]
    test_envs = [0.9] # if we bring an umbrella, we are unlikely to also bring a raincoat
    param_grid = {
        'penalty_anneal_iters': [10,50,90],
        'penalty_weight': [1,5,10],
        'l1_weight_feat': [10],
        'l1_weight_tree': [10],
        'lr':[0.1,1],
        'num_epochs':[100],
        'lmbda': [0.1],
        'depth_discount_factor': [1]}

    train_data,test_data,best_params = generate_and_save(n_train_samples=5000,n_test_samples=1000,train_envs=train_envs,test_envs=test_envs,
          y_func=func_stochastic,param_grid=param_grid,save_as="data/umbrella_data.pickle",batch_size=1000,random_seed=0,tune=False)
    _,val_data,_ = generate_and_save(n_train_samples=None,n_test_samples=5000,train_envs=train_envs,test_envs=val_envs,
          y_func=func_stochastic,param_grid=param_grid,save_as=None,batch_size=1000,random_seed=0,tune=False)

train_data_irm = train_data['irm_envs']
train_data_erm = train_data['erm_loader']
X_train_raw,y_train_raw = train_data['raw_data']

test_loader = test_data['erm_loader']
try:
    val_loader = val_data['erm_loader']
except:
    pass
X_test_raw,y_test_raw = test_data['raw_data']
#best_params = None
if best_params == None:
    best_lr = 0.1
    best_l1_feat = 1 #1?
    best_l1_tree = 1
    best_penalty_weight = 10
    best_penalty_anneal = 50
    best_num_epochs = 100
else:
    print(f"best_params = {best_params}")
    best_lr = best_params['lr'] #0.1
    best_l1_feat = best_params['l1_weight_feat'] #100
    best_l1_tree = best_params['l1_weight_tree'] #10
    best_penalty_weight = best_params['penalty_weight'] #1
    best_penalty_anneal = best_params['penalty_anneal_iters'] #95
    best_num_epochs = best_params['num_epochs']

#EXPERIMENT 1: soft tree (irm) vs soft tree (erm) vs hard tree vs random forest test accuracy
def experiment_1(num_trials,fix_leaves=False,save_results=False,max_depth=3):
    print("Running Experiment 1..")
    hard_tree,random_forest = DecisionTreeClassifier(max_depth=max_depth,random_state=0), RandomForestClassifier(n_estimators=10,random_state=0)
    hard_tree.fit(X_train_raw,y_train_raw)
    random_forest.fit(X_train_raw,y_train_raw)

    tree_preds,forest_preds = hard_tree.predict(X_test_raw),random_forest.predict(X_test_raw)
    tree_acc, forest_acc = accuracy_score(y_test_raw,tree_preds),accuracy_score(y_test_raw,forest_preds)

    erm_test_accuracy = []
    irm_test_accuracy = []

    for trial in range(num_trials):
        init_values,leaf_dist = init_hard_tree(in_features=3,max_depth=3,X_train_raw=X_train_raw,y_train_raw=y_train_raw)
        tree_args_erm = SoftTreeArgs(in_features=3,output_dim=2,batch_size=1000,lr=0.1,max_depth=3,log_interval=1,init_values=init_values,leaf_dist=leaf_dist)
        tree_args_irm = SoftTreeArgs(in_features=3,output_dim=2,batch_size=1000,lr=best_lr,max_depth=3,log_interval=1,init_values=init_values,leaf_dist=leaf_dist)
        """if fix_leaves or True:
            tree_args_erm.set_even_leaf_dist_()
            tree_args_irm.set_even_leaf_dist_()"""
        soft_tree_erm = SoftDecisionTree(tree_args_erm,mask=FeatureMask(3,device=tree_args_erm.device))
        soft_tree_irm = SoftDecisionTree(tree_args_irm,mask=FeatureMask(3,device=tree_args_irm.device))
        print(f"ERM Training {trial+1}")
        for epoch in range(1,101):
            #soft_tree_erm.train_erm(train_data_erm,epoch,l1_weight_tree=best_l1_tree,fix_leaves=fix_leaves)
            pass
            
        print(f"IRM Training {trial+1}")
        for epoch in range(1,121):
            soft_tree_irm.train_new(train_data_erm,train_data_irm,epoch,best_l1_tree,penalty_scheduler=5,penalty_stop=90,mask_lr=50,fix_leaves=False)
            #soft_tree_irm.train_irm(train_data_irm,epoch,penalty_anneal_iters=2,
                                    #l1_weight_tree=best_l1_tree,penalty_weight=best_penalty_weight)
            pass
        
        soft_tree_irm.mask.best_sample_() #important to get most likely mask before test
        erm_test_accuracy.append(soft_tree_erm.test_(test_loader,print_result=False,return_stats=True,mask_input=False)['acc'])
        irm_test_accuracy.append(soft_tree_irm.test_(test_loader,print_result=False,return_stats=True,mask_input=True)['acc'])
        print(f"Learned Features: {soft_tree_irm.mask.z}")



    print(f"hard tree acc: {100*tree_acc:0.2f}%")
    print(f"random forest acc: {100*forest_acc:.2f}%")
    print(f"soft tree (erm) acc: {np.mean(erm_test_accuracy):0.2f}%")
    print(f"soft tree (irm) acc: {np.mean(irm_test_accuracy):0.2f}%")

    results_file_path = os.path.join(curr_dir,'results/umbrella-experiment-1.pickle')

    models = ['hard tree', 'random forest', 'soft tree (erm)', 'soft tree (irm)']
    acc = [100*tree_acc,100*forest_acc,np.mean(erm_test_accuracy),np.mean(irm_test_accuracy)]
    if save_results:
        with open(results_file_path,"wb") as file:
            pickle.dump({'models':models,'accuracy':acc,'hard_tree':hard_tree},file)

    colours = ['green','red','orange','blue']
    plt.bar(models,acc,color=colours)
    plt.title("Umbrella Use Prediction")
    plt.xlabel("model")
    plt.ylabel("test accuracy (%)")

    if save_results:
        plot_file_path = os.path.join(curr_dir,'plots/umbrella-experiment-1')
        plt.savefig(plot_file_path)
    plt.show()

#FIXED LEAVES EXPERIMENT
def fixed_leaves_exp(num_trials,leaf_tweaking_epochs=10,save_results=False,best_num_epochs=best_num_epochs):
    """
    Trains with the leaves fixed (i.e. their gradient is not computed and this parameter is not learned) for num_epochs
    then learns the leaf parameters together with the other parameters for leaf_tweaking_epochs. I compare this approach 
    with the standard approach for both erm and irm training.
    """
    
    erm_test_accuracy = []
    irm_test_accuracy = []
    erm_test_accuracy_fixed = []
    irm_test_accuracy_fixed = []
    for fix_leaves in [False,True]:
        for trial in range(num_trials):
            tree_args_erm = SoftTreeArgs(input_dim=3,output_dim=2,batch_size=1000,lr=0.1,max_depth=3,log_interval=1)
            tree_args_irm = SoftTreeArgs(input_dim=3,output_dim=2,batch_size=1000,lr=best_lr,max_depth=3,log_interval=1)
            if fix_leaves:
                tree_args_erm.set_even_leaf_dist_()
                tree_args_irm.set_even_leaf_dist_()
            soft_tree_erm = SoftDecisionTree(tree_args_erm)
            print(f"ERM Training {trial+1}")
            for epoch in range(1,best_num_epochs+1):
                soft_tree_erm.train_erm(train_data_erm,epoch,l1_weight_tree=best_l1_tree,fix_leaves=fix_leaves)
            if fix_leaves:
                print(f"tweaking leaves..")
                for epoch in range(best_num_epochs+1,best_num_epochs+leaf_tweaking_epochs+1):
                    soft_tree_erm.train_erm(train_data_erm,epoch,l1_weight_tree=best_l1_tree,fix_leaves=False)
                erm_test_accuracy_fixed.append(soft_tree_erm.test_(test_loader,print_result=False,return_stats=True)['acc'])
            else:
                erm_test_accuracy.append(soft_tree_erm.test_(test_loader,print_result=False,return_stats=True)['acc'])
            
            soft_tree_irm = SoftDecisionTree(tree_args_irm)
            print(f"IRM Training {trial+1}")
            for epoch in range(1,best_num_epochs+1):
                soft_tree_irm.train_irm(train_data_irm,epoch,penalty_anneal_iters=best_penalty_anneal,l1_weight_feat=best_l1_feat,
                                        l1_weight_tree=best_l1_tree,penalty_weight=best_penalty_weight,phi_clip_val=1.,fix_leaves=fix_leaves)
            if fix_leaves:
                print(f"tweaking leaves..")
                for epoch in range(best_num_epochs+1,best_num_epochs+leaf_tweaking_epochs+1):
                    soft_tree_irm.train_irm(train_data_irm,epoch,penalty_anneal_iters=best_penalty_anneal,l1_weight_feat=best_l1_feat,
                                        l1_weight_tree=best_l1_tree,penalty_weight=best_penalty_weight,phi_clip_val=1.,fix_leaves=False)
                irm_test_accuracy_fixed.append(soft_tree_irm.test_(test_loader,print_result=False,return_stats=True)['acc'])
            else:
                irm_test_accuracy.append(soft_tree_irm.test_(test_loader,print_result=False,return_stats=True)['acc'])

    print(f"erm acc (not fixed): {np.mean(erm_test_accuracy):0.2f}%")
    print(f"erm acc (fixed): {np.mean(erm_test_accuracy_fixed):0.2f}%")
    print(f"irm acc (not fixed): {np.mean(irm_test_accuracy):0.2f}%")
    print(f"irm acc (fixed): {np.mean(irm_test_accuracy_fixed):0.2f}%")

    results_file_path = os.path.join(curr_dir,'results/fixed-leaves-experiment.pickle')

    models = ['erm (not fixed)', 'erm (fixed)', 'irm (not fixed)', 'irm (fixed)']
    acc = [np.mean(erm_test_accuracy),np.mean(erm_test_accuracy_fixed),np.mean(irm_test_accuracy),np.mean(irm_test_accuracy_fixed)]
    if save_results:
        with open(results_file_path,"wb") as file:
            pickle.dump({'models':models,'accuracy':acc},file)

    colours = ['green','red','orange','blue']
    plt.bar(models,acc,color=colours)
    plt.title("Fixed Leaves Experiment")
    plt.xlabel("model")
    plt.ylabel("test accuracy (%)")

    if save_results:
        plot_file_path = os.path.join(curr_dir,'plots/fixed-leaves-experiment')
        plt.savefig(plot_file_path)
    plt.show()

                  

#EXPERIMENT 2: tracking the evolution of the learnable weights (phi, inner node weights and leaf weights) over the course of training
ideal_phi = torch.tensor([1.,1.,0])
ideal_node_weights = [torch.tensor([0.,1.,0.]),torch.tensor([1.,0.,0.]),None,None,torch.tensor([1.,0.,0.]),None,None]             
ideal_node_bias = [torch.tensor(0.),torch.tensor(0.2),None,None,torch.tensor(0.5),None,None]
ideal_leaf_dist = [torch.tensor([0.,torch.log(torch.tensor(0.1/(1-0.1)))]),torch.tensor([0.,torch.log(torch.tensor(0.1/(1-0.1)))]),torch.tensor([0.,torch.log(torch.tensor(0.6/(1-0.6)))]),torch.tensor([0.,torch.log(torch.tensor(0.9/(1-0.9)))]),
                torch.tensor([0.,torch.log(torch.tensor(0.1/(1-0.1)))]),torch.tensor([0.,torch.log(torch.tensor(0.1/(1-0.1)))]),torch.tensor([0.,torch.log(torch.tensor(0.1/(1-0.1)))]),torch.tensor([0.,torch.log(torch.tensor(0.1/(1-0.1)))])] #logits to be passed to a softmax operator can be compressed to just their difference (p-q)

tree_args = SoftTreeArgs(in_features=3,output_dim=2,batch_size=1000,lr=0.1,max_depth=3,log_interval=1)
def learnable_params(num_epochs=100,even_leaf_dist=True,tree_args=tree_args,train_type='irm',save_=False,open_=False):
    path = os.path.join(curr_dir,'results/parameter-values.pickle')
    if open_:
        try:
            with open(path,"rb") as file:
                param_vals = pickle.load(file)
            return param_vals
        except:
            pass

    print("Running Experiment 2..")


    soft_tree = SoftDecisionTree(tree_args)

    if even_leaf_dist:
        tree_args.set_even_leaf_dist_()

    phi_vals = [torch.sigmoid(soft_tree.mask.weight)]
    node_weight_vals = [[fc.weight for fc in soft_tree.module_list]]
    node_bias_vals = [[fc.bias for fc in soft_tree.module_list]]
    leaf_dist_vals = [[param for param in soft_tree.leaf_params]]

    for epoch in range(1,num_epochs+1):
        if train_type=='irm':
            soft_tree.train_new(train_data_erm,train_data_irm,epoch,best_l1_tree,penalty_anneal_iters=10,mask_lr=0.1)
        elif train_type=='erm':
            soft_tree.train_erm(train_data_erm,epoch)

        phi_vals.append(torch.sigmoid(soft_tree.mask.weight))
        node_weight_vals.append([fc.weight for fc in soft_tree.module_list])
        node_bias_vals.append([fc.bias for fc in soft_tree.module_list])
        leaf_dist_vals.append([param for param in soft_tree.leaf_params])
    
    param_vals = {'phi':phi_vals,'node_weight':node_weight_vals,'node_bias':node_bias_vals,'leaf_dist':leaf_dist_vals}
    if save_:
        try:
            with open(path,"wb") as f:
                pickle.dump(param_vals,f)
        except:
            import pdb;pdb.set_trace()
    return param_vals
    

#EXPERIMENT 3: graphing test accuracy against penalty_anneal_iters
def experiment_3(num_trials,anneal_list=[i for i in range(0,110,10)],num_epochs=100,fix_leaves=False):
    print("Running Experiment 3..")
    irm_test_accuracy = [[] for _ in anneal_list]
    for trial in range(num_trials):
        tree_args_erm = SoftTreeArgs(input_dim=3,output_dim=2,batch_size=1000,lr=0.1,max_depth=3,log_interval=1)
        tree_args_irm = SoftTreeArgs(input_dim=3,output_dim=2,batch_size=1000,lr=best_lr,max_depth=3,log_interval=1)
        if fix_leaves or True:
            tree_args_erm.set_even_leaf_dist_()
            tree_args_irm.set_even_leaf_dist_()
        print(f"IRM Training {trial+1}")
        for id,anneal in enumerate(anneal_list):
            soft_tree_irm = SoftDecisionTree(tree_args_irm)
            for epoch in range(1,num_epochs+1):
                soft_tree_irm.train_irm(train_data_irm,epoch,penalty_anneal_iters=anneal,l1_weight_feat=best_l1_feat,
                                        l1_weight_tree=best_l1_tree,penalty_weight=best_penalty_weight,print_progress=False)
                
            irm_test_accuracy[id].append(soft_tree_irm.test_(test_loader,print_result=False,return_stats=True)['acc'])
    
    mean_accuracy = np.mean(irm_test_accuracy,axis=1)
    results_file_path = os.path.join(curr_dir,'results/umbrella-experiment-3.pickle')
    with open(results_file_path,"wb") as file:
        pickle.dump({'penalty_anneal_iters':anneal_list,'mean_accuracy':mean_accuracy},file)

    plt.plot(anneal_list,mean_accuracy)
    plt.xlabel("penalty_anneal_iters")
    plt.ylabel("mean test accuracy")
    plt.title(f"Test accuracy versus penalty_anneal_iters over {num_epochs}")

    plot_file_path = os.path.join(curr_dir,'plots/umbrella-experiment-3')
    plt.savefig(plot_file_path)
    plt.show()
    return mean_accuracy

#EXPERIMENT 4: Fix the weights of the soft tree to their ideal weights. Let phi = {0,1}^(3) be every combination of feature masks.
#For each choice of phi, fit a hard tree and compute the decision tree penalty between this hard tree and the soft tree over phi
def experiment_4(phi_weights:list):
    init_tree_weights = {}
    init_leaf_dist = {}
    init_beta = {}

    weight_values = [torch.tensor([0.,1.,0.]),torch.tensor([1.,0.,0.]),None,None,torch.tensor([1.,0.,0.]),None,None]             
    bias_values = [torch.tensor(0.),torch.tensor(0.2),None,None,torch.tensor(0.5),None,None]
    beta_values = [torch.tensor(1.) for _ in range(7)]

    leaf_dist = [torch.tensor([0.,torch.log(torch.tensor(0.1/(1-0.1)))]),torch.tensor([0.,torch.log(torch.tensor(0.1/(1-0.1)))]),torch.tensor([0.,torch.log(torch.tensor(0.6/(1-0.6)))]),torch.tensor([0.,torch.log(torch.tensor(0.9/(1-0.9)))]),
                 torch.tensor([0.,torch.log(torch.tensor(0.1/(1-0.1)))]),torch.tensor([0.,torch.log(torch.tensor(0.1/(1-0.1)))]),torch.tensor([0.,torch.log(torch.tensor(0.1/(1-0.1)))]),torch.tensor([0.,torch.log(torch.tensor(0.1/(1-0.1)))])]
    
    for pos in range(7):
        init_tree_weights[pos] = nn.Linear(3,1)
        if weight_values[pos]!=None:
            init_tree_weights[pos].weight.data = weight_values[pos].view(1,-1)
            init_tree_weights[pos].bias.data = bias_values[pos].clone()
        init_beta[pos] = beta_values[pos].clone()

    for pos in range(7,15):
        init_leaf_dist[pos] = leaf_dist[pos-7].clone() 

    penalty = []
    for w in phi_weights:
        env_penalty = 0.
        phi = FeatureMask(input_dim=3,init_weight=w)
        tree_args = SoftTreeArgs(in_features=3,output_dim=2,batch_size=1000,lr=best_lr,max_depth=3,log_interval=1,phi=phi,
                                 tree_weights=init_tree_weights,beta=init_beta,leaf_dist=init_leaf_dist,device='cpu',dtype=torch.float)
        soft_tree = SoftDecisionTree(tree_args)
        for num in range(0,15000,5000):
            X = phi(torch.tensor(X_train_raw).to(tree_args.device))[num:num+5000,:]
            y = y_train_raw[num:num+5000]
            env_penalty += new_tree_penalty(soft_tree,X,y).item()
        penalty.append(env_penalty/3)
    
    labels = ['(0,0,0)','(0,0,1)','(0,1,0)','(0,1,1)','(1,0,0)','(1,0,1)','(1,1,0)','(1,1,1)']
    x = [1.*i for i in range(8)]
    inv_penalty = [penalty[5] for _ in range(8)]

    file_path = os.path.join(curr_dir,'results/umbrella-experiment-4.pickle')
    with open(file_path,"wb") as file:
        pickle.dump((labels,penalty),file)

    plt.scatter(x,penalty,s=50,c='skyblue',alpha=0.5,marker='o')
    plt.plot(x,inv_penalty,linestyle=':')
    for i,label in enumerate(labels):
        plt.annotate(label,(x[i],penalty[i]))
    plt.xlabel('phi')
    plt.xticks([])
    plt.ylabel('penalty')

    plot_file_path = os.path.join(curr_dir,'plots/umbrella-experiment-4')
    #plt.savefig(plot_file_path)
    #plt.show()

#RUN EXPERIMENTS HERE
#experiment_1(1,fix_leaves=False,save_results=False)
phi_best = invariant_feature_selection(train_data_irm,max_depth=3,output_dim=2,forward=False)
hard_tree,random_forest = DecisionTreeClassifier(max_depth=3,random_state=0), RandomForestClassifier(n_estimators=10,random_state=0)
hard_tree.fit(X_train_raw,y_train_raw)
random_forest.fit(X_train_raw,y_train_raw)

my_tree = DecisionTreeClassifier(max_depth=3,random_state=0)
my_tree.fit(phi_best*X_train_raw,y_train_raw)
my_preds = my_tree.predict(X_test_raw)
my_acc = accuracy_score(y_test_raw,my_preds)

tree_preds,forest_preds = hard_tree.predict(X_test_raw),random_forest.predict(X_test_raw)
tree_acc, forest_acc = accuracy_score(y_test_raw,tree_preds),accuracy_score(y_test_raw,forest_preds)
print(f"hard tree acc: {100*tree_acc:0.2f}%")
print(f"random forest acc: {100*forest_acc:.2f}%")
print(f"my tree acc: {100*my_acc:0.2f}%")

models = ['hard tree', 'random forest', 'my tree']
acc = [100*tree_acc,100*forest_acc,100*my_acc]
colours = ['green','red','orange']

plt.bar(models,acc,color=colours)
plt.title("Umbrella Use Prediction")
plt.xlabel("model")
plt.ylabel("test accuracy (%)")

save_results=False
if save_results:
    plot_file_path = os.path.join(curr_dir,'plots/umbrella-experiment-1')
    plt.savefig(plot_file_path)
plt.show()

#fixed_leaves_exp(1)
#experiment_3(10)
"""experiment_4(phi_weights=[torch.tensor([0.,0.,0.]),torch.tensor([0.,0.,1.]),
                        torch.tensor([0.,1.,0.]),torch.tensor([0.,1.,1.]),
                        torch.tensor([1.,0.,0.]),torch.tensor([1.,0.,1.]),
                        torch.tensor([1.,1.,0.]),torch.tensor([1.,1.,1.])])"""

#PLOT GRAPHS HERE
"""params = learnable_params(num_epochs=100,save_=True,open_=True)
x_1 = []
x_2 = []
x_3 = []
for phi in params['phi']:
x_1.append(phi[0].item())
x_2.append(phi[1].item())
x_3.append(phi[2].item())

plt.scatter(x_1,x_2,linestyle='dotted')
plt.scatter([1.],[1.])
plt.show()"""

"""file_path = os.path.join(curr_dir,'results/umbrella-experiment-1.pickle')
with open(file_path,"rb") as file:
results = pickle.load(file)

colours = ['green','red','orange','blue']
models = results['models']
acc = results['accuracy']
plt.bar(models,acc,color=colours)
plt.title("Umbrella Use Prediction")
plt.xlabel("model")
plt.ylabel("test accuracy (%)")

plot_file_path = os.path.join(curr_dir,'plots/umbrella-experiment-1')
plt.savefig(plot_file_path)
plt.show()

def find_best_epoch(min_num=100,max_num=200):
soft_tree_irm = SoftDecisionTree(tree_args_irm)
epoch = 0
train_loss = []
val_loss = []
while epoch < max_num:
        epoch += 1
        train_loss.append(soft_tree_irm.train_irm(train_data_irm,epoch,penalty_anneal_iters=best_penalty_anneal,l1_weight_feat=best_l1_feat,
                                l1_weight_tree=best_l1_tree,penalty_weight=best_penalty_weight,phi_clip_val=1.,return_stats=True)['loss'].cpu().item())
        
        val_loss.append(soft_tree_irm.test_(val_loader,print_result=False,return_stats=True)['loss'].cpu().item())

plt.plot([i+1 for i in range(epoch)],train_loss,label='train_loss')
plt.plot([i+1 for i in range(epoch)],val_loss,label='val_loss')
plt.xlabel('epoch')
plt.ylabel('loss')
plt.legend()

plot_file_path = os.path.join(curr_dir,'plots/training-curve')
plt.savefig(plot_file_path)
plt.show()"""

#find_best_epoch()
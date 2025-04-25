import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import matplotlib.pyplot as plt
from src.model import SoftDecisionTree
from utils.general import SoftTreeArgs
import numpy as np
import torch
import torch.nn as nn
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import pickle
from generate_data import generate_and_save,func_stochastic
from utils.general import FeatureMask, new_tree_penalty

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
    best_lr = 1
    best_l1_feat = 10 #1?
    best_l1_tree = 10
    best_penalty_weight = 1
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

tree_args_erm = SoftTreeArgs(input_dim=3,output_dim=2,batch_size=1000,lr=0.1,max_depth=3,log_interval=1)
tree_args_irm = SoftTreeArgs(input_dim=3,output_dim=2,batch_size=1000,lr=best_lr,max_depth=3,log_interval=1)

#EXPERIMENT 1: soft tree (irm) vs soft tree (erm) vs hard tree vs random forest test accuracy
def experiment_1(num_trials,fix_leaves=False,save_results=False):
    print("Running Experiment 1..")
    hard_tree,random_forest = DecisionTreeClassifier(max_depth=tree_args_erm.max_depth,random_state=0), RandomForestClassifier(n_estimators=10,random_state=0)
    hard_tree.fit(X_train_raw,y_train_raw)
    random_forest.fit(X_train_raw,y_train_raw)

    tree_preds,forest_preds = hard_tree.predict(X_test_raw),random_forest.predict(X_test_raw)
    tree_acc, forest_acc = accuracy_score(y_test_raw,tree_preds),accuracy_score(y_test_raw,forest_preds)

    erm_test_accuracy = []
    irm_test_accuracy = []

    if fix_leaves or True:
        tree_args_erm._set_even_leaf_dist()
        tree_args_irm._set_even_leaf_dist()

    for trial in range(num_trials):
        soft_tree_erm = SoftDecisionTree(tree_args_erm)
        soft_tree_irm = SoftDecisionTree(tree_args_irm)
        print(f"ERM Training {trial+1}")
        for epoch in range(1,51):
            soft_tree_erm.train_erm(train_data_erm,epoch,l1_weight_tree=best_l1_tree,fix_leaves=fix_leaves)
        print(f"IRM Training {trial+1}")
        for epoch in range(1,101):
            soft_tree_irm.train_irm(train_data_irm,epoch,penalty_anneal_iters=best_penalty_anneal,l1_weight_feat=best_l1_feat,
                                    l1_weight_tree=best_l1_tree,penalty_weight=best_penalty_weight,phi_clip_val=1.,fix_leaves=fix_leaves,grad_clip_val=10.)
        
        erm_test_accuracy.append(soft_tree_erm.test_(test_loader,print_result=False,return_stats=True)['acc'])
        irm_test_accuracy.append(soft_tree_irm.test_(test_loader,print_result=False,return_stats=True)['acc'])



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

    plt.bar(models,acc)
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
        if fix_leaves:
            best_num_epochs = best_num_epochs-leaf_tweaking_epochs
            tree_args_erm._set_even_leaf_dist()
            tree_args_irm._set_even_leaf_dist()
        for trial in range(num_trials):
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

    plt.bar(models,acc)
    plt.title("Fixed Leaves Experiment")
    plt.xlabel("model")
    plt.ylabel("test accuracy (%)")

    if save_results:
        plot_file_path = os.path.join(curr_dir,'plots/fixed-leaves-experiment')
        plt.savefig(plot_file_path)
    plt.show()

                  

#EXPERIMENT 2: initialising feature mask weights and seeing how this affects learning and final accuracy
def experiment_2(num_trials,init_weights:list,ideal_weight=np.array([1,1,0]),num_epochs=100):
    """
    Takes a list (init_weights) of 1D tensors of size input_dim. These are passed as the initial
    weights of a feature mask for a soft decision tree which is then trained for num_epochs epochs.
    The softmax-negative-cross-entropy loss between the learned weights and ideal_weights is
    calculated after each epoch. After num_epochs, the test accuracy is also calculated.
    """

    print("Running Experiment 2..")

    irm_test_accuracy = []
    weight_loss = []
    figure = plt.figure()
    num_plots = len(init_weights)
    for i,w in enumerate(init_weights):
        phi = FeatureMask(input_dim=3,init_weight=nn.Parameter(w))
        tree_args = SoftTreeArgs(input_dim=3,output_dim=2,batch_size=1000,lr=best_lr,max_depth=3,log_interval=1,phi=phi)

        acc = []
        loss = [[] for _ in range(num_epochs)]
        for trial in range(num_trials):
            soft_tree_irm = SoftDecisionTree(tree_args)
            print(f"IRM Training {trial+1}")
            for epoch in range(1,num_epochs+1):
                soft_tree_irm.train_irm(train_data_irm,epoch,penalty_anneal_iters=best_penalty_anneal,l1_weight_feat=best_l1_feat,
                                        l1_weight_tree=best_l1_tree,penalty_weight=best_penalty_weight)
                learned_weight = soft_tree_irm.phi.weight.detach().cpu().numpy()

                #computing softmax and then negative cross-entropy
                learned_prob = np.exp(learned_weight-np.max(learned_weight))/np.exp(learned_weight-np.max(learned_weight)).sum()
                ideal_prob = np.exp(ideal_weight-np.max(ideal_weight))/np.exp(ideal_weight-np.max(ideal_weight)).sum()
                nce = -np.sum(learned_prob*np.log(ideal_prob))

                loss[epoch-1].append(nce)
           
            acc.append(soft_tree_irm.test_(test_loader,print_result=False,return_stats=True)['acc'])

        weight_loss.append(np.mean(loss,axis=1))
        irm_test_accuracy.append(np.mean(acc))

        #plotting epochs vs weight loss
        figure.add_subplot(1,num_plots,i+1)
        plt.plot([1.*i for i in range(1,num_epochs+1)],np.mean(loss,axis=1))
        plt.xlabel('epoch')
        plt.ylabel('feature weight loss (nce)')
    
    results_file_path = os.path.join(curr_dir,'results/umbrella-experiment-1.pickle')
    with open(results_file_path,"wb") as file:
        pickle.dump({'weight_loss':weight_loss,'irm_test_accuracy':irm_test_accuracy},file)

    plot_file_path = os.path.join(curr_dir,'plots/umbrella-experiment-2')
    plt.savefig(plot_file_path)
    plt.show()


#EXPERIMENT 3: graphing test accuracy against penalty_anneal_iters
def experiment_3(num_trials,anneal_list=[i for i in range(0,110,10)],num_epochs=100):
    print("Running Experiment 3..")
    irm_test_accuracy = [[] for _ in anneal_list]
    for trial in range(num_trials):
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
    bias_values = [torch.tensor(0.),torch.tensor(0.2),None,None,torch.tensor(0.5),None,None,None,None,None,None,None,None,None,None]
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
        tree_args = SoftTreeArgs(input_dim=3,output_dim=2,batch_size=1000,lr=best_lr,max_depth=3,log_interval=1,phi=phi,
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
experiment_1(1,fix_leaves=True)
#fixed_leaves_exp(1)
#experiment_2(10,init_weights=[torch.tensor([.5,.5,.5]),torch.tensor([0.,0.,0.]),torch.tensor([1.,1.,1.])])
#experiment_3(10)
"""experiment_4(phi_weights=[torch.tensor([0.,0.,0.]),torch.tensor([0.,0.,1.]),
                          torch.tensor([0.,1.,0.]),torch.tensor([0.,1.,1.]),
                          torch.tensor([1.,0.,0.]),torch.tensor([1.,0.,1.]),
                          torch.tensor([1.,1.,0.]),torch.tensor([1.,1.,1.])])"""

#PLOT GRAPHS HERE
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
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
from generate_data import generate_and_save,func_sigmoid
from utils.general import invariant_feature_selection,decision_tree_penalty

#LOADING DATA
LOAD_NEW_DATA = False
curr_dir = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(curr_dir,"data/sigmoid_data.pickle")
if os.path.exists(file_path) and not LOAD_NEW_DATA:
    print("loading existing data..")
    with open(file_path,'rb') as file:
        x_axis,sigmoid_weights,train_data_list,test_data_list,best_params_list = pickle.load(file)
else:
    print(f"generating new data..")
    train_envs = [0.05,0.1,0.6] #if we bring an umbrella, we are likely to also bring a raincoat
    val_envs = [0.75]
    test_envs = [0.9] # if we bring an umbrella, we are unlikely to also bring a raincoat
    param_grid = {
        'penalty_anneal_iters': [10,50,90],
        'penalty_weight': [1],
        'l1_weight_feat': [1,10],
        'l1_weight_tree': [1,10],
        'lr':[0.1,1],
        'num_epochs':[100],
        'lmbda': [0.1],
        'depth_discount_factor': [1]}
    
    k_inv = np.linspace(0.1,2,20)
    x_axis = np.array([1/k for k in k_inv[::-1]])
    sigmoid_weights = [((1/k)*torch.tensor([2.,-2.]),(1/k)*torch.tensor(-1.)) for k in x_axis]
    spurious_sigmoid_param = (torch.tensor(2.),torch.tensor(-1.))
    train_data_list,val_data_list,test_data_list,best_params_list = [],[],[],[]

    for w,b in sigmoid_weights:
        train_data,test_data,best_params = generate_and_save(n_train_samples=5000,n_test_samples=1000,train_envs=train_envs,test_envs=test_envs,
          y_func=func_sigmoid(w,b),param_grid=param_grid,save_as=None,batch_size=1000,random_seed=0,spurious_sigmoid_param=spurious_sigmoid_param,tune=False)
        _,val_data,_ = generate_and_save(n_train_samples=None,n_test_samples=5000,train_envs=train_envs,test_envs=val_envs,
          y_func=func_sigmoid(w,b),param_grid=param_grid,save_as=None,batch_size=1000,random_seed=0,tune=False)
        
        train_data_list.append(train_data)
        val_data_list.append(val_data)
        test_data_list.append(test_data)
        best_params_list.append(best_params)
    
    with open(file_path,"wb") as file:
        pickle.dump((x_axis,sigmoid_weights,train_data_list,test_data_list,best_params_list),file)

def experiment(num_trials):
    print("Running Experiment..")
    irm_acc = []
    erm_acc = []
    inv_tree_acc = []
    hard_tree_acc = []
    random_forest_acc = []

    for train_data,test_data,best_params in zip(train_data_list,test_data_list,best_params_list):

        train_data_irm = train_data['irm_envs']
        train_data_erm = train_data['erm_loader']
        X_train_raw,y_train_raw = train_data['raw_data']

        test_loader = test_data['erm_loader']
        X_test_raw,y_test_raw = test_data['raw_data']
        if best_params == None:
            best_lr = 0.1
            best_l1_feat = 1
            best_l1_tree = 1
            best_penalty_weight = 1
            best_penalty_anneal = 10
        else:
            best_lr = best_params['lr'] #0.1
            best_l1_feat = best_params['l1_weight_feat'] #100
            best_l1_tree = best_params['l1_weight_tree'] #10
            best_penalty_weight = best_params['penalty_weight'] #1
            best_penalty_anneal = best_params['penalty_anneal_iters'] #95

        tree_args = SoftTreeArgs(in_features=3,output_dim=2,batch_size=1000,lr=best_lr,max_depth=3,log_interval=1)

        inv_tree_test_acc = []
        hard_tree_test_acc = []
        forest_test_acc = []

        for trial in range(num_trials):
            inv_features = invariant_feature_selection(train_data_irm,max_depth=3,output_dim=2,forward=False)    
            inv_tree,hard_tree,random_forest = DecisionTreeClassifier(max_depth=3), DecisionTreeClassifier(max_depth=3), RandomForestClassifier(n_estimators=10)
            inv_tree.fit(inv_features*X_train_raw,y_train_raw)
            hard_tree.fit(X_train_raw,y_train_raw)
            random_forest.fit(X_train_raw,y_train_raw)

            inv_tree_preds,tree_preds,forest_preds = inv_tree.predict(X_test_raw),hard_tree.predict(X_test_raw),random_forest.predict(X_test_raw)
            inv_acc, tree_acc, forest_acc = accuracy_score(y_test_raw,inv_tree_preds), accuracy_score(y_test_raw,tree_preds),accuracy_score(y_test_raw,forest_preds)
            inv_tree_test_acc.append(100*inv_acc)
            hard_tree_test_acc.append(100*tree_acc)
            forest_test_acc.append(100*forest_acc)
        
        inv_tree_acc.append(np.mean(inv_tree_test_acc))
        hard_tree_acc.append(np.mean(hard_tree_test_acc))
        random_forest_acc.append(np.mean(forest_test_acc))

    #saving results   
    file_path = os.path.join(curr_dir,'results/sigmoid-experiment.pickle')
    #with open(file_path,"wb") as file:
        #pickle.dump((x_axis,irm_acc,erm_acc,hard_tree_acc,random_forest_acc),file)

    #plt.plot(x_axis,irm_acc,label="soft tree (irm)")
    plt.plot(x_axis,inv_tree_acc,label="invariant tree")
    plt.plot(x_axis,hard_tree_acc,label="hard tree")
    plt.plot(x_axis,random_forest_acc,label="random forest")
    plt.plot(x_axis,[50.0 for _ in x_axis],linestyle=':',label="random")
    plt.xlabel("relative strength of spurious signal (k)")
    plt.ylabel("test accuracy (%)")
    plt.legend()
    
    plot_file_path = os.path.join(curr_dir,'plots/sigmoid-experiment')
    plt.savefig(plot_file_path)
    plt.show()

#RUN EXPERIMENT HERE
experiment(10)
#try irm training for 500 epochs!
"""file_path = os.path.join(curr_dir,'results/sigmoid-experiment.pickle')
with open(file_path,"rb") as file:
        x_axis,irm_acc,erm_acc,hard_tree_acc,random_forest_acc=pickle.load(file)

#import pdb; pdb.set_trace()
plt.plot(x_axis[:-1],irm_acc[:-1],label="soft tree (irm)")
plt.plot(x_axis[:-1],erm_acc[:-1],label="soft tree (erm)")
plt.plot(x_axis[:-1],hard_tree_acc[:-1],label="hard tree")
plt.plot(x_axis[:-1],random_forest_acc[:-1],label="random forest")
plt.plot(x_axis[:-1],[50.0 for _ in x_axis[:-1]],linestyle=':',label="random")
plt.xlabel("relative strength of spurious signal (k)")
plt.ylabel("test accuracy (%)")
plt.legend()

plot_file_path = os.path.join(curr_dir,'plots/sigmoid-experiment')
plt.savefig(plot_file_path)
plt.show()"""
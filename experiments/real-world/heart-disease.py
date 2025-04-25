import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import matplotlib.pyplot as plt
import pandas as pd
from src.model import SoftDecisionTree
from utils.general import SoftTreeArgs
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from ucimlrepo import fetch_ucirepo
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import MinMaxScaler
import pickle 
  
# fetch dataset 
heart_disease = fetch_ucirepo(id=45) 
  
# data (as pandas dataframes) 
X = heart_disease.data.features 
y = heart_disease.data.targets 

df = pd.concat([X,y],axis=1)
df.dropna(inplace=True)
print(df.describe())

train_df = df.sample(frac=0.8,random_state=0)
val_df = df.drop(train_df.index)

# metadata 
#print(heart_disease.metadata.keys()) 
  
# variable information 
#print(heart_disease.variables) 

#format data
def make_envs(train_df,batch_size=20,scaler=MinMaxScaler()):
    y = (train_df[['num']] != 0).astype(int)
    X_ = train_df.drop(columns=['num']).copy()
    if scaler is not None:
        try:
            assert (scaler.n_samples_seen_ > 0)
            X = scaler.transform(X_.values)
        except:
            X = scaler.fit_transform(X_.values)
    else:
        X = X_.values
       
    envs = []
    X_envs = []
    y_envs = []
    
    #inefficient
    for sex in (0,1):
        for age in (48,56,61,77): #these are the quartile boundaries
            X_envs.append([])
            y_envs.append([])
    for i,idx in enumerate(train_df.index):
        age,sex = train_df['age'][idx],train_df['sex'][idx]
        if sex == 0 or sex == 1:
            if age <= 48:
                X_envs[0].append(torch.tensor(X[i,:]))
                y_envs[0].append(torch.tensor(y.loc[idx].values))
            elif age <= 56:
                X_envs[1].append(torch.tensor(X[i,:]))
                y_envs[1].append(torch.tensor(y.loc[idx].values))
            elif age <= 61:
                X_envs[2].append(torch.tensor(X[i,:]))
                y_envs[2].append(torch.tensor(y.loc[idx].values))
            else:
                X_envs[3].append(torch.tensor(X[i,:]))
                y_envs[3].append(torch.tensor(y.loc[idx].values))

    #need to deal with empty environments.. or else ignore sex
    #X = torch.tensor(scaler.fit_transform(torch.cat([x_0,x_1,x_2],dim=1))).float()
    X_envs = [torch.stack(x,dim=0).float() for x in X_envs if x != []]
    y_envs = [torch.tensor(y) for y in y_envs if torch.tensor(y).numel()>0]
    
    for _X,_y in zip(X_envs,y_envs):
        envs.append(DataLoader(TensorDataset(_X,_y),batch_size=batch_size))
    
    erm_loader = DataLoader(TensorDataset(torch.tensor(X).float(),torch.tensor(y.values)),batch_size=batch_size)     
    return {'irm_envs':envs, 'erm_loader':erm_loader,'raw_data':(X_.values,y.values),'scaler':scaler}

train_data = make_envs(train_df)
train_envs,train_loader =train_data['irm_envs'],train_data['erm_loader']
X_train_raw,y_train_raw = train_data['raw_data']
scaler = train_data['scaler']


val_data = make_envs(val_df,scaler=scaler)
val_loader = val_data['erm_loader']
X_val_raw,y_val_raw = val_data['raw_data']

def experiment_1(num_trials,fix_leaves=False,save_results=False,curr_dir = os.path.dirname(os.path.abspath(__file__)),max_depth=2):
    print("Running Experiment 1..")
    hard_tree,random_forest = DecisionTreeClassifier(max_depth=max_depth,random_state=0), RandomForestClassifier(n_estimators=10,random_state=0)
    hard_tree.fit(X_train_raw,y_train_raw)
    random_forest.fit(X_train_raw,y_train_raw)

    tree_preds,forest_preds = hard_tree.predict(X_val_raw),random_forest.predict(X_val_raw)
    tree_acc, forest_acc = accuracy_score(y_val_raw,tree_preds),accuracy_score(y_val_raw,forest_preds)

    erm_test_accuracy = []
    irm_test_accuracy = []


    for trial in range(num_trials):
        tree_args = SoftTreeArgs(input_dim=13,output_dim=2,batch_size=20,lr=0.1,max_depth=max_depth,log_interval=1,device='cpu')
        if fix_leaves:
            tree_args._set_even_leaf_dist()

        soft_tree_erm = SoftDecisionTree(tree_args)
        soft_tree_irm = SoftDecisionTree(tree_args)
        
        print(f"ERM Training {trial+1}")
        for epoch in range(1,201):
            soft_tree_erm.train_erm(train_loader,epoch,l1_weight_tree=0.1,fix_leaves=fix_leaves)
            if epoch == 50:
                import pdb;pdb.set_trace()
        print(f"IRM Training {trial+1}")
        for epoch in range(1,201):
            soft_tree_irm.train_irm(train_envs,epoch,penalty_anneal_iters=50,l1_weight_feat=10.,
                                    l1_weight_tree=1.,penalty_weight=1.,phi_clip_val=1.,fix_leaves=fix_leaves,grad_clip_val=50.)
        
        erm_test_accuracy.append(soft_tree_erm.test_(val_loader,print_result=False,return_stats=True)['acc'])
        irm_test_accuracy.append(soft_tree_irm.test_(val_loader,print_result=False,return_stats=True)['acc'])
        



    print(f"hard tree acc: {100*tree_acc:0.2f}%")
    print(f"random forest acc: {100*forest_acc:.2f}%")
    print(f"soft tree (erm) acc: {np.mean(erm_test_accuracy):0.2f}%")
    print(f"soft tree (irm) acc: {np.mean(irm_test_accuracy):0.2f}%")

    results_file_path = os.path.join(curr_dir,'results/heart-disease-experiment-1.pickle')

    models = ['hard tree', 'random forest', 'soft tree (erm)', 'soft tree (irm)']
    acc = [100*tree_acc,100*forest_acc,np.mean(erm_test_accuracy),np.mean(irm_test_accuracy)]
    if save_results:
        with open(results_file_path,"wb") as file:
            pickle.dump({'models':models,'accuracy':acc,'hard_tree':hard_tree},file)

    plt.bar(models,acc)
    plt.title("Heart Disease Prediction")
    plt.xlabel("model")
    plt.ylabel("test accuracy (%)")

    if save_results:
        plot_file_path = os.path.join(curr_dir,'plots/heart-disease-experiment-1')
        plt.savefig(plot_file_path)
    plt.show()

experiment_1(10,fix_leaves=False)
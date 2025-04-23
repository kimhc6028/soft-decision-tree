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
  
# fetch dataset 
heart_disease = fetch_ucirepo(id=45) 
  
# data (as pandas dataframes) 
X = heart_disease.data.features 
y = heart_disease.data.targets 

df = pd.concat([X,y],axis=1)
train_df = df.sample(frac=0.8,random_state=0)
val_df = df.drop(train_df.index)

  
# metadata 
#print(heart_disease.metadata.keys()) 
  
# variable information 
#print(heart_disease.variables) 

#format data
def make_envs(train_df,batch_size=1):
    y = train_df[['num']]
    X = train_df.drop(columns=['num']).copy()
    envs = []
    X_envs = []
    y_envs = []
    #inefficient
    for sex in (0,1):
        for age in (48,56,61,77,None):
            X_envs.append([])
            y_envs.append([])
    for idx in train_df.index:
        age,sex = train_df['age'][idx],train_df['sex'][idx]
        if sex == 0:
            if age <= 48:
                X_envs[0].append(torch.tensor(X.loc[idx].values))
                y_envs[0].append(torch.tensor(X.loc[idx].values))
            elif age <= 56:
                X_envs[1].append(torch.tensor(X.loc[idx].values))
                y_envs[1].append(torch.tensor(X.loc[idx].values))
            elif age <= 61:
                X_envs[2].append(torch.tensor(X.loc[idx].values))
                y_envs[2].append(torch.tensor(X.loc[idx].values))
            elif age <= 77:
                X_envs[3].append(torch.tensor(X.loc[idx].values))
                y_envs[3].append(torch.tensor(X.loc[idx].values))
            else:
                X_envs[4].append(torch.tensor(X.loc[idx].values))
                y_envs[4].append(torch.tensor(X.loc[idx].values))
        else:
            if age <= 48:
                X_envs[5].append(torch.tensor(X.loc[idx].values))
                y_envs[5].append(torch.tensor(X.loc[idx].values))
            elif age <= 56:
                X_envs[6].append(torch.tensor(X.loc[idx].values))
                y_envs[6].append(torch.tensor(X.loc[idx].values))
            elif age <= 61:
                X_envs[7].append(torch.tensor(X.loc[idx].values))
                y_envs[7].append(torch.tensor(X.loc[idx].values))
            elif age <= 77:
                X_envs[8].append(torch.tensor(X.loc[idx].values))
                y_envs[8].append(torch.tensor(X.loc[idx].values))
            else:
                X_envs[9].append(torch.tensor(X.loc[idx].values))
                y_envs[9].append(torch.tensor(X.loc[idx].values))

    X_envs = [torch.cat(x,dim=0) for x in X_envs]
    y_envs = [torch.tensor(y) for y in y_envs]
    for X_,y_ in zip(X_envs,y_envs):
        envs.append(TensorDataset(DataLoader(X_,y_,batch_size=batch_size)))

    erm_loader = TensorDataset(DataLoader(torch.tensor(X.values),torch.tensor(y.values),batch_size=batch_size))        
    return {'irm_envs':envs, 'erm_loader':erm_loader}

train_data = make_envs(train_df)
train_envs,train_loader =train_data['irm_envs'],train_data['erm_loader']
val_loader = make_envs(val_df)['erm_loader']

import pdb;pdb.set_trace()
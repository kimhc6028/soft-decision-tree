import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import matplotlib.pyplot as plt
import pandas as pd
from src.model import SoftDecisionTree
from utils.general import SoftTreeArgs
from utils.general import forward_stepwise,best_invariant_subset,best_subset_selection,invariant_stepwise_selection
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from ucimlrepo import fetch_ucirepo
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from scipy import stats
import pickle 
  
curr_dir = os.path.dirname(os.path.abspath(__file__))
heart_disease = fetch_ucirepo(id=45)
column_header = list(heart_disease.data.headers) 
DF = []

for file in ['processed-data/processed.cleveland.data','processed-data/processed.hungarian.data',
             'processed-data/processed.switzerland.data','processed-data/processed.va.data']:
    file_path = os.path.join(curr_dir,file)
    print(file_path)
    DF.append(pd.read_csv(file_path,sep=',',header=None,names=column_header,na_values='?'))


#visualising missing data
num_missing_data = {}
for ft in column_header:
    num = []
    for i in range(4):
        num.append(DF[i][ft].isna().sum())
    num_missing_data[ft] = num 

print("Missing Data Count")
print(pd.DataFrame(num_missing_data))

#dealing with missing values
cols_to_drop = ['slope','ca','thal']
for df in DF:
    df.drop(inplace=True,columns=cols_to_drop)

int_cols = ['trestbps','chol','thalach','oldpeak']
cat_cols = ['fbs','restecg','exang']

for df in DF:
    mean = df[int_cols].mean()
    #mode = df[cat_cols].mode()

    df.loc[:,int_cols] = df[int_cols].fillna(mean)
    df.loc[:,cat_cols] = df[cat_cols].fillna(-1)
    print(df.describe())
    print(f"number of missing values = {df.isna().sum().sum()}")

# data (as pandas dataframes) 
#TRAIN_DF = [df.sample(frac=0.8,random_state=0) for df in DF]
#VAL_DF = [df.drop(TRAIN_DF[i].index) for i,df in enumerate(DF)]
TRAIN_DF = DF[:3]
VAL_DF = DF[3:]

y_train_envs = [(df['num'] != 0).astype(int).values for df in TRAIN_DF]
X_train_envs = [df.drop(columns='num').values for df in TRAIN_DF]
X_train_raw = np.concatenate(X_train_envs)
y_train_raw = np.concatenate(y_train_envs)

#X_train_envs = [scaler.transform(X) for X in X_train_envs]

#to tensor
X_train_envs = [torch.tensor(X).float() for X in X_train_envs]
y_train_envs = [torch.tensor(y) for y in y_train_envs if torch.tensor(y).numel()>0]
train_envs = [DataLoader(TensorDataset(X,y),batch_size=500) for X,y in zip(X_train_envs,y_train_envs)]

X_train_tensor = torch.tensor(X_train_raw).float()
y_train_tensor = torch.tensor(y_train_raw)
train_loader = DataLoader(TensorDataset(X_train_tensor,y_train_tensor),batch_size=50)

#val
X_val_envs = [df.drop(columns='num').values for df in VAL_DF]
y_val_envs = [(df['num'] != 0).astype(int).values for df in VAL_DF]
X_test_raw = np.concatenate(X_val_envs)
y_test_raw = np.concatenate(y_val_envs)

X_val_tensor = torch.tensor(X_test_raw).float()
y_val_tensor = torch.tensor(y_test_raw)
val_loader = DataLoader(TensorDataset(X_val_tensor,y_val_tensor),batch_size=50)
#import pdb; pdb.set_trace()
def evaluate_feature_selection_methods(num_trials,save_as=None):
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw)
    X_test_scaled = scaler.transform(X_test_raw)
    #result collection
    test_performance_results = {'lasso':[],'best_subset':[],'best_inv_subset':[],'fwd_stepwise':[],
                                'inv_fwd_stepwise':[], 'inv_bwd_stepwise':[]}
    features = {'lasso':[],'best_subset':[],'best_inv_subset':[],'fwd_stepwise':[],
                                'inv_fwd_stepwise':[], 'inv_bwd_stepwise':[]}
    for trial in range(1,num_trials+1):
        #the different methods
        best_inv_model = LogisticRegression(solver='lbfgs',penalty=None,max_iter=5000) #best invariant subset
        best_subset_model = LogisticRegression(solver='liblinear',max_iter=5000) #best subset selection
        sfs_model = LogisticRegression(solver='liblinear',max_iter=5000) #forward stepwise selection
        ifs_model = LogisticRegression(solver='lbfgs',penalty=None,max_iter=5000) #invariant forward stepwise selection
        ibs_model = LogisticRegression(solver='lbfgs',penalty=None,max_iter=5000) #invariant backward stepwise selection

        #lasso 
        #finetuning for inverse regularisation strength
        lasso_model_ = LogisticRegression(penalty='l1', solver='liblinear')
        param_grid = {'C': np.logspace(-4, 4, 20)}
        cv_strategy = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        grid_search = GridSearchCV(
            estimator=lasso_model_,
            param_grid=param_grid,
            scoring='roc_auc', 
            cv=cv_strategy,
            n_jobs=-1
        )
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train_raw)
        X_test_raw_scaled = scaler.transform(X_test_raw)
        grid_search.fit(X_train_scaled, y_train_raw)
        best_C = grid_search.best_params_['C']

        lasso_model = LogisticRegression(penalty='l1', C=best_C, solver='liblinear') #lasso
        lasso_model.fit(X_train_scaled,y_train_raw)
        lasso_features = np.where(lasso_model.coef_[0]!=0)[0].tolist()
        lasso_preds = lasso_model.predict(X_test_scaled)
        lasso_proba = lasso_model.predict_proba(X_test_scaled)[:, 1]
        test_performance_results['lasso'].append(roc_auc_score(y_test_raw,lasso_proba))
        #test_perfomance_results['lasso'].append(accuracy_score(y_test_raw,lasso_preds))

        #forward stepwise
        sfs_features = forward_stepwise(X_train_scaled,y_train_raw,sfs_model,n_splits=5)
        sfs_model.fit(X_train_scaled[:,sfs_features],y_train_raw)
        sfs_preds = sfs_model.predict(X_test_scaled[:,sfs_features])
        sfs_proba = sfs_model.predict_proba(X_test_scaled[:,sfs_features])[:,1]
        test_performance_results['fwd_stepwise'].append(roc_auc_score(y_test_raw,sfs_proba))
        #test_performance_results['fwd_stepwise'].append(accuracy_score(y_test_raw,sfs_preds))

        #best subset selection
        best_features,_ = best_subset_selection(X_train_scaled,y_train_raw,best_subset_model,n_splits=5)
        best_subset_model.fit(X_train_scaled[:,best_features],y_train_raw)
        best_subset_preds = best_subset_model.predict(X_test_scaled[:,best_features])
        best_subset_proba = best_subset_model.predict_proba(X_test_scaled[:,best_features])[:,1]
        test_performance_results['best_subset'].append(roc_auc_score(y_test_raw,best_subset_proba))
        #test_performance_results['best_subset'].append(accuracy_score(y_test_raw,best_subset_preds))

        #best invariant subset selection
        best_inv_features,_ = best_invariant_subset(train_envs,best_inv_model)
        best_inv_model.fit(X_train_scaled[:,best_inv_features],y_train_raw)
        best_inv_preds = best_inv_model.predict(X_test_scaled[:,best_inv_features])
        best_inv_proba = best_inv_model.predict_proba(X_test_scaled[:,best_inv_features])[:,1]
        test_performance_results['best_inv_subset'].append(roc_auc_score(y_test_raw,best_inv_proba))
        #test_performance_results['best_inv_subset'].append(accuracy_score(y_test_raw,best_inv_preds))

        #invariant forward stepwise
        ifs_features = invariant_stepwise_selection(train_envs,ifs_model,forward=True)
        ifs_model.fit(X_train_scaled[:,ifs_features],y_train_raw)
        ifs_preds = ifs_model.predict(X_test_scaled[:,ifs_features])
        ifs_proba = ifs_model.predict_proba(X_test_scaled[:,ifs_features])[:,1]
        test_performance_results['inv_fwd_stepwise'].append(roc_auc_score(y_test_raw,ifs_proba))
        #test_performance_results['inv_fwd_stepwise'].append(accuracy_score(y_test_raw,ifs_preds))

        #invariant backward stepwise
        ibs_features = invariant_stepwise_selection(train_envs,ibs_model,forward=False)
        ibs_model.fit(X_train_scaled[:,ibs_features],y_train_raw)
        ibs_preds = ibs_model.predict(X_test_scaled[:,ibs_features])
        ibs_proba = ibs_model.predict_proba(X_test_scaled[:,ibs_features])[:,1]
        test_performance_results['inv_bwd_stepwise'].append(roc_auc_score(y_test_raw,ibs_proba))
        #test_performance_results['inv_bwd_stepwise'].append(accuracy_score(y_test_raw,ibs_preds))

    return test_performance_results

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
        output_upper = min(output_mean+standard_error,1)

        results_with_error_bars[model] = (output_lower,output_mean,output_upper)

    return results_with_error_bars

results_with_error_bars = compute_error_bars(evaluate_feature_selection_methods(10))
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
    label='Mean ROC-AUC with standard error bars' # Label for the legend
)

plt.title('OOD Performance (Heart Disease)', fontsize=16)
plt.xlabel('Feature Selection Method', fontsize=12)
plt.ylabel('ROC-AUC', fontsize=12)
plt.xticks(rotation=45, ha='right') # Rotate x-axis labels for readability if they overlap
plt.grid(axis='y', linestyle='--', alpha=0.7) # Add a grid for easier reading of y-values
plt.ylim(min(y_lower) * 0.95, max(y_upper) * 1.05) # Adjust y-axis limits to fit error bars
plt.legend()
plt.tight_layout() # Adjust layout to prevent labels from being cut off
plt.show()


"""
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
X_val_raw,y_val_raw = val_data['raw_data']"""

"""def experiment_1(num_trials,fix_leaves=False,save_results=False,curr_dir = os.path.dirname(os.path.abspath(__file__)),max_depth=2):
    print("Running Experiment 1..")
    hard_tree,random_forest = DecisionTreeClassifier(max_depth=max_depth,random_state=0), RandomForestClassifier(n_estimators=10,random_state=0)
    hard_tree.fit(X_train_raw,y_train_raw)
    random_forest.fit(X_train_raw,y_train_raw)

    tree_preds,forest_preds = hard_tree.predict(X_val_raw),random_forest.predict(X_val_raw)
    tree_acc, forest_acc = accuracy_score(y_val_raw,tree_preds),accuracy_score(y_val_raw,forest_preds)

    erm_test_accuracy = []
    irm_test_accuracy = []


    for trial in range(num_trials):
        tree_args = SoftTreeArgs(input_dim=10,output_dim=2,batch_size=20,lr=0.01,max_depth=max_depth,log_interval=1,device='cpu')
        tree_args.set_even_leaf_dist_()

        soft_tree_erm = SoftDecisionTree(tree_args)
        soft_tree_irm = SoftDecisionTree(tree_args)
        
        print(f"ERM Training {trial+1}")
        for epoch in range(1,101):
            #soft_tree_erm.train_erm(train_loader,epoch,l1_weight_tree=0.1,fix_leaves=fix_leaves)
            pass

        print(f"IRM Training {trial+1}")
        for epoch in range(1,101):
            #soft_tree_irm.train_new(train_loader,train_envs,epoch,l1_weight_tree=1.,penalty_anneal_iters=10,mask_lr=1.)
            soft_tree_irm.train_irm(train_envs,epoch,l1_weight_tree=1.,penalty_anneal_iters=10,penalty_weight=10)
        
        soft_tree_irm.mask.best_sample_()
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
    
    colours = ['green','red','orange','blue']
    plt.bar(models,acc,color=colours)
    plt.title("Heart Disease Prediction")
    plt.xlabel("model")
    plt.ylabel("test accuracy (%)")

    if save_results:
        plot_file_path = os.path.join(curr_dir,'plots/heart-disease-experiment-1')
        plt.savefig(plot_file_path)
    plt.show()

experiment_1(1,fix_leaves=False,max_depth=3,save_results=False)"""
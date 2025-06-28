import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from src.model import SoftDecisionTree
from utils.general import invariant_feature_selection,forward_stepwise,best_invariant_subset,best_subset_selection,invariant_stepwise_selection
from utils.featuriser import FeatureMask
import pickle
import torch
from torch.utils.data import DataLoader,TensorDataset
import random
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
import warnings
import sys
import os
import random
import seaborn as sns
from plotnine import (
    ggplot,
    scale_x_log10,
    scale_color_manual,
    scale_shape,
    scale_color_brewer,
    geom_ribbon,
    scale_fill_manual,
    aes,
    geom_line,
    geom_errorbar,
    facet_grid,
    labs,
    theme,
    element_text, # Already imported
    element_line,  # Added for grid lines
    element_blank, # Added for blank elements
    element_rect   # Added for rectangle elements (backgrounds)
)

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
curr_dir = os.path.dirname(os.path.abspath(__file__))

def generate_random_graph(num_nodes,num_edges,p_cts,G=None):
    if G==None:
        G = nx.DiGraph()
    for node in range(num_nodes):
        G.add_node(node)
    
    while G.number_of_edges() < num_edges:
        u,v = random.sample(range(num_nodes),2)
        if not nx.has_path(G,v,u) and not G.has_edge(u,v):
            G.add_edge(u,v)

    ordered_nodes = nx.topological_sort(G)
    possible_targets = [] # we collect nodes that have incoming and outgoing edges as possible targets

    for node in ordered_nodes:
        cts = torch.bernoulli(torch.tensor(p_cts))
        if G.in_degree(node) == 0:
            G.nodes[node]['cts_data'] = bool(cts)
        elif G.out_degree(node) >= 1:
            G.nodes[node]['cts_data'] = bool(cts)
            possible_targets.append(node)
        else:
            G.nodes[node]['cts_data'] = bool(cts)

    
    return G,possible_targets

def generate_data_from_graph(graph,target_node,num_samples,snr=4,env_heterogeneity=1):
    noise_to_signal_ratio = 1/snr
    ordered_nodes = list(nx.topological_sort(graph))
    root_nodes = [node for node in ordered_nodes if graph.in_degree(node) == 0]
    N = len(root_nodes)

    #sampling the values for the root nodes
    mean = 2*np.random.rand(N)-1
    cov = 2*np.random.rand(N,N)-1 #np.random.choice([-1,1],size=(N,N))
    cov = np.dot(cov,cov.T) #ensuring non-negative determinant
    cov = (cov+cov.T)/2 #symmetric
    data = torch.tensor(np.random.multivariate_normal(mean,cov,size=num_samples)).float()
    print(f"mean: {mean}; covariance: {cov}")

    #computing the values of non-root nodes
    node_to_idx = {node:idx for idx,node in enumerate(root_nodes)} #keeps track of the corresponding column index in data for each node
    ordered_nodes_ = ordered_nodes[:]
    while ordered_nodes:
        node = ordered_nodes.pop(0)
        if graph.in_degree(node) == 0: 
            if not graph.nodes[node].get('cts_data'):
                outcome = torch.bernoulli(torch.sigmoid(data[:,node_to_idx[node]]))
                noise = torch.bernoulli(torch.full(outcome.shape,0.)) 
                data[:,node_to_idx[node]] = torch.abs(outcome - noise)
        else:
            node_value = torch.zeros(num_samples)
            for parent in graph.predecessors(node):
                try:
                    weight = graph.edges[(parent,node)].get('weight')
                    assert weight is not None
                except:
                    weight = 2*torch.rand(1)-1 #random.choice([-1.,1.])
                if node!=target_node:
                    weight += (2*torch.rand(1)-1)*env_heterogeneity #random environment variable U[-env_het,+env_het]   
                node_value += weight*data[:,node_to_idx[parent]]
                graph.edges[(parent,node)]['weight'] = weight            
            
            signal_power = torch.var(node_value) + torch.mean(node_value)**2
            noise_power = noise_to_signal_ratio*signal_power
            node_value += torch.normal(torch.tensor(0.),noise_power,size=node_value.shape) #standard normal noise fixed to the noise_to_signal_ratio
            #node_value = torch.sigmoid(1.*node_value).float()
            if not graph.nodes[node].get('cts_data'):
                outcome = torch.bernoulli(torch.sigmoid(node_value))
                noise = torch.bernoulli(torch.full(outcome.shape,0.)) 
                node_value = torch.abs(outcome - noise)
            data = torch.cat([data,node_value.view(-1,1)],dim=1)
            node_to_idx[node] = N
            N+=1
    
    """for node in ordered_nodes_:
        if not graph.nodes[node].get('cts_data'):
            #binary_outcome = (data[:,node_to_idx[node]]>=0.5).float()
            #binary_outcome = torch.abs(binary_outcome-torch.bernoulli(torch.full(binary_outcome.shape,0.15)))
            #data[:,node_to_idx[node]] = binary_outcome
            outcome = torch.bernoulli(torch.sigmoid(data[:,node_to_idx[node]]))
            noise = torch.bernoulli(torch.full(outcome.shape,0.)) 
            data[:,node_to_idx[node]] = torch.abs(outcome - noise)
            #data[:,node_to_idx[node]] = torch.bernoulli(torch.sigmoid(data[:,node_to_idx[node]]))"""

    #visualising the decision boundaries
    """x_axis = list(data[:,node_to_idx[list(graph.predecessors(target_node))[-1]]])
    y_axis = list(data[:,node_to_idx[target_node]])
    d = zip(x_axis,y_axis)
    x_1 = [x.item() for x,y in zip(x_axis,y_axis) if y.item()==1]
    x_0 = [x.item() for x,y in zip(x_axis,y_axis) if y.item()==0]
    y_1 = [y.item() for x,y in zip(x_axis,y_axis) if y.item()==1]
    y_0 = [y.item() for x,y in zip(x_axis,y_axis) if y.item()==0]
    
    plt.scatter(x_1,y_1,label='positive class')
    plt.scatter(x_0,y_0,label='negative class')
    plt.xlabel("causal parent")
    plt.ylabel("target")
    plt.legend()
    plt.show()"""
    return data,node_to_idx

def generate_data(num_nodes,num_edges,p_cts,num_samples,num_envs,batch_size=100,snr=4,env_sample_ratio=1,env_heterogeneity=1):
    try:
        assert(len(env_sample_ratio)==num_envs)
    except:
        env_sample_ratio = [1] + [env_sample_ratio for i in range(num_envs-1)]
    possible_targets = []
    while not possible_targets:
        G,possible_targets = generate_random_graph(num_nodes,num_edges,p_cts)
    #target_node = np.random.choice(possible_targets)
    target_node = possible_targets[np.argmax([G.in_degree(node) for node in possible_targets])] #select the node with maximum num of parents
    G.nodes[target_node]['cts_data'] = False #makes the target categorical
    #nx.draw(G, with_labels=True)
    #plt.show()

    #train data
    train_envs = []
    X_train_raw = []
    y_train_raw = []
    
    graphs = []
    NODE_TO_INDICES = []
    for e in range(num_envs):
        n_samples = int(np.floor(env_sample_ratio[e]*num_samples/sum(env_sample_ratio)))
        n_samples = max(n_samples,1)
        data,node_to_idx = generate_data_from_graph(G,target_node,n_samples,
                                                    snr=snr,env_heterogeneity=env_heterogeneity)
        y = data[:,node_to_idx[target_node]].type(torch.int64)
        if node_to_idx[target_node] < data.shape[1]-1:
            X = torch.cat([data[:,:node_to_idx[target_node]],data[:,node_to_idx[target_node]+1:]],dim=1)
        else:
            X = data[:,:node_to_idx[target_node]]
        X_train_raw.append(X.float())
        y_train_raw.append(y)
        train_envs.append(DataLoader(TensorDataset(X,y),batch_size=batch_size))
        graphs.append(G.copy())
        NODE_TO_INDICES.append(node_to_idx)

    X_train_raw,y_train_raw = torch.cat(X_train_raw,dim=0),torch.cat(y_train_raw,dim=0)
    train_loader = DataLoader(TensorDataset(X_train_raw,y_train_raw),batch_size=batch_size)
    X_train_raw,y_train_raw = np.array(X_train_raw),np.array(y_train_raw).astype(int)
    
    #test data
    test_data,node_to_idx = generate_data_from_graph(G,target_node,num_samples)
    y_test_raw = test_data[:,node_to_idx[target_node]].type(torch.int64)
    if node_to_idx[target_node] < test_data.shape[1]-1:
        X_test_raw = torch.cat([test_data[:,:node_to_idx[target_node]],test_data[:,node_to_idx[target_node]+1:]],dim=1)
    else:
        X_test_raw = test_data[:,:node_to_idx[target_node]].float()
    test_loader = DataLoader(TensorDataset(X_test_raw,y_test_raw),batch_size=batch_size)
    X_test_raw,y_test_raw = np.array(X_test_raw),np.array(y_test_raw).astype(int)
    NODE_TO_INDICES.append(node_to_idx)

    return {'train_envs': train_envs, 'train_loader':train_loader, 'train_raw': (X_train_raw,y_train_raw),
            'test_loader':test_loader, 'test_raw':(X_test_raw,y_test_raw), 
            'target_node':target_node, 'GRAPHS':graphs, 'node_to_idx':node_to_idx}

#visualise data
"""data = generate_data(5,6,0.6,2000,3)
X_train_raw,y_train_raw = data['train_raw']
graphs = data['GRAPHS']
IDX = data['NODE_TO_INDICES']

df = pd.DataFrame(np.concatenate([X_train_raw,y_train_raw.reshape(-1,1)],axis=1))
print(f"target node: {data['target_node']}")
print(IDX)
for G in graphs:
    print(G.edges(data=True))
    print(G.nodes(data=True))

print(df.head(10))
print(df.describe())
#nx.draw(G, with_labels=True)
#plt.show()"""

def experiment(num_trials,input_dim,data,max_depth=3,save_results=False):
    #print("Running Experiment 1..")
    X_train_raw,y_train_raw = data['train_raw']
    X_test_raw,y_test_raw = data['test_raw']
    train_loader = data['train_loader']
    train_envs = data['train_envs']
    test_loader = data['test_loader']

    target_node = data['target_node']
    node_to_idx = data['node_to_idx']
    target_idx = node_to_idx[target_node]
    G = data['GRAPHS'][0]
    causal_parents = list(G.predecessors(target_node))
    causal_parents_idx = []
    for node in causal_parents:
        idx = node_to_idx[node]
        if idx < target_idx:
            causal_parents_idx.append(idx)
        else:
            causal_parents_idx.append(idx-1)
    causal_features = np.zeros(X_train_raw.shape[1])
    causal_features[causal_parents_idx] = 1

    hard_tree_lst = []
    random_forest_lst = []
    inv_tree_lst = []
    oracle_tree_lst = []
    fwd_count,bwd_count = 0,0
    print(f"causal features {causal_features}")
    for trial in range(num_trials):
        hard_tree,random_forest = DecisionTreeClassifier(max_depth=max_depth), RandomForestClassifier(n_estimators=10)
        inv_tree,oracle_tree = DecisionTreeClassifier(max_depth=max_depth), DecisionTreeClassifier(max_depth=max_depth)

        inv_features_fwd = invariant_feature_selection(train_envs,max_depth,output_dim=2,forward=True)
        inv_features_bwd = invariant_feature_selection(train_envs,max_depth,output_dim=2,forward=False)
        #print(f"forward algo: {inv_features_fwd}")
        #print(f"backward algo: {inv_features_bwd}")
        fwd_count+= np.all(inv_features_fwd==causal_features)
        bwd_count+= np.all(inv_features_bwd==causal_features)

        oracle_tree.fit(causal_features*X_train_raw,y_train_raw)
        inv_tree.fit(inv_features_fwd*X_train_raw,y_train_raw)
        hard_tree.fit(X_train_raw,y_train_raw)
        random_forest.fit(X_train_raw,y_train_raw)

        tree_preds,forest_preds = hard_tree.predict(X_test_raw),random_forest.predict(X_test_raw)
        inv_tree_preds,oracle_tree_preds = inv_tree.predict(X_test_raw),oracle_tree.predict(X_test_raw)
        inv_tree_acc,oracle_tree_acc = accuracy_score(y_test_raw,inv_tree_preds),accuracy_score(y_test_raw,oracle_tree_preds)
        tree_acc, forest_acc = accuracy_score(y_test_raw,tree_preds),accuracy_score(y_test_raw,forest_preds)

        oracle_tree_lst.append(oracle_tree_acc)
        inv_tree_lst.append(inv_tree_acc)
        hard_tree_lst.append(tree_acc)
        random_forest_lst.append(forest_acc)

    print(f"hard tree acc: {100*np.mean(hard_tree_lst):0.2f}%")
    print(f"random forest acc: {100*np.mean(random_forest_lst):.2f}%")
    print(f"fwd algorithm acc: {100*fwd_count/num_trials:0.2f}%")
    print(f"bwd algorithm acc: {100*bwd_count/num_trials:0.2f}%")
    print(f"invariant tree acc: {100*np.mean(inv_tree_lst):0.2f}%")
    print(f"oracle tree acc: {100*np.mean(oracle_tree_lst):0.2f}%")

    #results_file_path = os.path.join(curr_dir,'results/random-DAGs-experiment-1.pickle')

    models = ['hard tree', 'random forest', 'invariant tree','oracle tree']
    acc = [100*np.mean(hard_tree_lst),100*np.mean(random_forest_lst),100*np.mean(inv_tree_lst),100*np.mean(oracle_tree_lst)]
    """if save_results:
        with open(results_file_path,"wb") as file:
            pickle.dump({'models':models,'accuracy':acc,'hard_tree':hard_tree},file)"""
    
    colours = ['green','red','orange','blue']
    plt.bar(models,acc,color=colours)
    plt.title(f"Random DAG-{input_dim+1}-nodes")
    plt.xlabel("model")
    plt.ylabel("test accuracy (%)")

    if save_results:
        plot_file_path = os.path.join(curr_dir,f'plots/random-DAGs-experiment-{input_dim+1}-nodes')
        plt.savefig(plot_file_path)
    #plt.show()

    return acc,fwd_count,bwd_count

def eval_causal_discovery(true_features,selected_features):
    true_set = set(tuple(true_features))
    selected_set = set(tuple(selected_features))

    tp = len(true_set.intersection(selected_set))
    fp = len(selected_set.difference(true_set))
    fn = len(true_set.difference(selected_set))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        'Precision': precision,
        'Recall': recall,
        'F1-Score': f1,
        'TP': tp,
        'FP': fp,
        'FN': fn
    }

def evaluate_feature_selection_methods(num_trials,data,save_as=None):
    X_train_raw,y_train_raw = data['train_raw']
    X_test_raw,y_test_raw = data['test_raw']
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw)
    X_test_scaled = scaler.transform(X_test_raw)
    
    train_envs = data['train_envs']

    target_node = data['target_node']
    node_to_idx = data['node_to_idx']
    target_idx = node_to_idx[target_node]
    G = data['GRAPHS'][0]
    causal_parents = list(G.predecessors(target_node))
    causal_features = []
    for node in causal_parents:
        idx = node_to_idx[node]
        if idx < target_idx:
            causal_features.append(idx)
        else:
            causal_features.append(idx-1)

    #result collection
    test_performance_results = {'lasso':[],'best_subset':[],'best_inv_subset':[],'fwd_stepwise':[],
                                'inv_fwd_stepwise':[], 'inv_bwd_stepwise':[]}
    causal_discovery_results = {'lasso':[],'best_subset':[],'best_inv_subset':[],'fwd_stepwise':[],
                                'inv_fwd_stepwise':[], 'inv_bwd_stepwise':[]}
    for trial in range(1,num_trials+1):
        #the different methods
        best_inv_model = LogisticRegression(solver='lbfgs',penalty=None,max_iter=5000) #best invariant subset
        best_subset_model = LogisticRegression(solver='liblinear',max_iter=5000) #best subset selection
        sfs_model = LogisticRegression(solver='liblinear',max_iter=5000) #forward stepwise selection
        ifs_model = LogisticRegression(solver='lbfgs',penalty=None,max_iter=5000) #invariant forward stepwise selection
        ibs_model = LogisticRegression(solver='lbfgs',penalty=None,max_iter=5000) #invariant backward stepwise selection
        
        #finetuning for inverse regularisation strength
        with warnings.catch_warnings(record=True) as w:
            warnings.filterwarnings('error',category=ConvergenceWarning)
            lasso_model_ = LogisticRegression(penalty='l1', solver='liblinear',max_iter=5000) #lasso
            param_grid = {'C': np.logspace(-4, 4, 20)}
            cv_strategy = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
            grid_search = GridSearchCV(
                estimator=lasso_model_,
                param_grid=param_grid,
                scoring='roc_auc', 
                cv=cv_strategy,
                n_jobs=-1
            )
            grid_search.fit(X_train_scaled, y_train_raw)
            best_C = grid_search.best_params_['C']

            lasso_model = LogisticRegression(penalty='l1', C=best_C, solver='liblinear',max_iter=1000)
            lasso_model.fit(X_train_scaled,y_train_raw)
            lasso_features = np.where(lasso_model.coef_[0]!=0)[0].tolist()
            lasso_preds = lasso_model.predict(X_test_scaled)
            lasso_proba = lasso_model.predict_proba(X_test_scaled)[:, 1]
            test_performance_results['lasso'].append(roc_auc_score(y_test_raw,lasso_proba))
            #test_perfomance_results['lasso'].append(accuracy_score(y_test_raw,lasso_preds))
            f1 = eval_causal_discovery(causal_features,lasso_features)['F1-Score']
            causal_discovery_results['lasso'].append(f1)
            for warning_message in w:
                print(f"LASSO: {warning_message.message}")

        #forward stepwise
        with warnings.catch_warnings(record=True) as w:
            warnings.filterwarnings('error',category=ConvergenceWarning)
            sfs_features = forward_stepwise(X_train_scaled,y_train_raw,sfs_model,n_splits=5)
            sfs_model.fit(X_train_scaled[:,sfs_features],y_train_raw)
            sfs_preds = sfs_model.predict(X_test_scaled[:,sfs_features])
            sfs_proba = sfs_model.predict_proba(X_test_scaled[:,sfs_features])[:,1]
            test_performance_results['fwd_stepwise'].append(roc_auc_score(y_test_raw,sfs_proba))
            #test_performance_results['fwd_stepwise'].append(accuracy_score(y_test_raw,sfs_preds))
            f1 = eval_causal_discovery(causal_features,sfs_features)['F1-Score']
            causal_discovery_results['fwd_stepwise'].append(f1)
            for warning_message in w:
                print(f"FORWARD STEPWISE: {warning_message.message}")

        #best subset selection
        with warnings.catch_warnings(record=True) as w:
            warnings.filterwarnings('error',category=ConvergenceWarning)
            best_features,_ = best_subset_selection(X_train_scaled,y_train_raw,best_subset_model,n_splits=5)
            best_subset_model.fit(X_train_scaled[:,best_features],y_train_raw)
            best_subset_preds = best_subset_model.predict(X_test_scaled[:,best_features])
            best_subset_proba = best_subset_model.predict_proba(X_test_scaled[:,best_features])[:,1]
            test_performance_results['best_subset'].append(roc_auc_score(y_test_raw,best_subset_proba))
            #test_performance_results['best_subset'].append(accuracy_score(y_test_raw,best_subset_preds))
            f1 = eval_causal_discovery(causal_features,best_features)['F1-Score']
            causal_discovery_results['best_subset'].append(f1)
            for warning_message in w:
                print(f"BEST SUBSET: {warning_message.message}")

        #best invariant subset selection
        with warnings.catch_warnings(record=True) as w:
            warnings.filterwarnings('error',category=ConvergenceWarning)
            best_inv_features,_ = best_invariant_subset(train_envs,best_inv_model)
            best_inv_model.fit(X_train_scaled[:,best_inv_features],y_train_raw)
            best_inv_preds = best_inv_model.predict(X_test_scaled[:,best_inv_features])
            best_inv_proba = best_inv_model.predict_proba(X_test_scaled[:,best_inv_features])[:,1]
            test_performance_results['best_inv_subset'].append(roc_auc_score(y_test_raw,best_inv_proba))
            #test_performance_results['best_inv_subset'].append(accuracy_score(y_test_raw,best_inv_preds))
            f1 = eval_causal_discovery(causal_features,best_inv_features)['F1-Score']
            causal_discovery_results['best_inv_subset'].append(f1)
            for warning_message in w:
                print(f"BEST INVARIANT SUBSET: {warning_message.message}")

        #invariant forward stepwise
        with warnings.catch_warnings(record=True) as w:
            warnings.filterwarnings('error',category=ConvergenceWarning)
            ifs_features = invariant_stepwise_selection(train_envs,ifs_model,forward=True)
            ifs_model.fit(X_train_scaled[:,ifs_features],y_train_raw)
            ifs_preds = ifs_model.predict(X_test_scaled[:,ifs_features])
            ifs_proba = ifs_model.predict_proba(X_test_scaled[:,ifs_features])[:,1]
            test_performance_results['inv_fwd_stepwise'].append(roc_auc_score(y_test_raw,ifs_proba))
            #test_performance_results['inv_fwd_stepwise'].append(accuracy_score(y_test_raw,ifs_preds))
            f1 = eval_causal_discovery(causal_features,ifs_features)['F1-Score']
            causal_discovery_results['inv_fwd_stepwise'].append(f1)
            for warning_message in w:
                print(f"INVARIANT FORWARD STEPWISE: {warning_message.message}")

        #invariant backward stepwise
        with warnings.catch_warnings(record=True) as w:
            warnings.filterwarnings('error',category=ConvergenceWarning)
            ibs_features = invariant_stepwise_selection(train_envs,ibs_model,forward=False)
            ibs_model.fit(X_train_scaled[:,ibs_features],y_train_raw)
            ibs_preds = ibs_model.predict(X_test_scaled[:,ibs_features])
            ibs_proba = ibs_model.predict_proba(X_test_scaled[:,ibs_features])[:,1]
            test_performance_results['inv_bwd_stepwise'].append(roc_auc_score(y_test_raw,ibs_proba))
            #test_performance_results['inv_bwd_stepwise'].append(accuracy_score(y_test_raw,ibs_preds))
            f1 = eval_causal_discovery(causal_features,ibs_features)['F1-Score']
            causal_discovery_results['inv_bwd_stepwise'].append(f1)
            for warning_message in w:
                print(f"INVARIANT BACKWARD STEPWISE: {warning_message.message}")

    return test_performance_results,causal_discovery_results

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

def run_experiment(n_nodes,enr,num_envs,sample_size,snr,env_sample_ratio,env_heterogeneity=1,p_cts=0.6,num_trials=1):
    data = generate_data(num_nodes=n_nodes,num_edges=enr*n_nodes,p_cts=p_cts,num_samples=sample_size,num_envs=num_envs,snr=snr,
                         batch_size=sample_size,env_sample_ratio=env_sample_ratio,env_heterogeneity=env_heterogeneity)
    X_train_raw,y_train_raw = data['train_raw']
    G = data['GRAPHS'][0]
    df = pd.DataFrame(np.concatenate([X_train_raw,y_train_raw.reshape(-1,1)],axis=1))
    print(df.head(10))
    print(df.describe())
    
    return evaluate_feature_selection_methods(num_trials=num_trials,data=data)
    
run_grand_experiment = True
save_results = True
results_file_path = os.path.join(curr_dir,'results/random-DAGs-experiment.pickle')
model_list = ['best_inv_subset','inv_fwd_stepwise','inv_bwd_stepwise','best_subset','fwd_stepwise','lasso']
results = []
if run_grand_experiment:
    for enr in [1,2,3]:
        for env_heterogeneity in [0.1,1]:
            n_nodes = 10
            #enr = 1.2
            snr = 2
            env_sample_ratio = 1
            #env_heterogeneity = 1
            for log_size in range(6,11):
                sample_size = 2**log_size
                test_results_ = {k:[] for k in model_list}
                causal_discovery_results_ = {k:[] for k in model_list}
                for trial in range(10):
                    test_performance,causal_discovery_performance = run_experiment(n_nodes,enr,num_envs=2,sample_size=sample_size,snr=snr,
                                                                                   env_sample_ratio=env_sample_ratio,env_heterogeneity=env_heterogeneity)
                    for model in test_performance.keys():
                        test_results_[model].extend(test_performance[model])
                        causal_discovery_results_[model].extend(causal_discovery_performance[model])
                
                test_results_with_error = compute_error_bars(test_results_)
                causal_discovery_results_with_error = compute_error_bars(causal_discovery_results_)
                for model in model_list:
                    results.append({
                        'enr':enr,
                        'n_nodes':n_nodes,
                        'sample_size':sample_size,
                        'log_size':log_size,
                        'snr':snr,
                        'env_sample_ratio':env_sample_ratio,
                        'env_heterogeneity':env_heterogeneity,
                        'model':model,
                        'avg_test_roc_auc':test_results_with_error[model][1],
                        'test_roc_auc_lower': test_results_with_error[model][0],
                        'test_roc_auc_upper':test_results_with_error[model][2],
                        'avg_test_f1':causal_discovery_results_with_error[model][1],
                        'test_f1_lower': causal_discovery_results_with_error[model][0],
                        'test_f1_upper':causal_discovery_results_with_error[model][2],
                    })


    if save_results:
            with open(results_file_path,"wb") as file:
                pickle.dump(results,file)

with open(results_file_path,"rb") as file:
    results = pickle.load(file)

#plot
df = pd.DataFrame(results)
df['enr'] = pd.Categorical(df['enr'])
df['n_nodes'] = pd.Categorical(df['n_nodes'])
df['model'] = pd.Categorical(df['model'],categories=model_list, ordered=True)
df_filtered = df[~df['model'].isin(['inv_bwd_stepwise','fwd_stepwise'])].copy()
df_filtered['model'] = df_filtered['model'].cat.remove_unused_categories()


colour_list = accent_palette_orig = sns.color_palette('Accent', n_colors=len(model_list)).as_hex()[::-1]
filtered_models = ['inv_bwd_stepwise','fwd_stepwise','lasso']
custom_colours = {method:colour for method,colour in zip(model_list,colour_list)}
#custom_colours = {'best_inv_subset':colour_list[0],'inv_fws_stepwise':colour_list[1],'best_subset':colour_list[3],'lasso':colour_list[5]}

def labeller(variable):
    def func(value):
        return [f"{variable} = {v}" for v in value]
    return func

# Create a dictionary to map column names to their respective labeller functions
custom_labeller_dict = {
    'enr': labeller('Sparsity'),
    'n_nodes': labeller('num_nodes'),
    'snr': labeller('SNR'),
    'env_sample_ratio':labeller('Environment Balance'),
    'env_heterogeneity':labeller('Environmental Heterogeneity')
}

# --- Plotting with Plotnine ---
# This section constructs the ggplot object with all the desired layers and customizations.
test_results_plot = (
    ggplot(df_filtered, aes(x='sample_size', y='avg_test_roc_auc', color='model', group='model'))
    + geom_line(size=1.0)
    + geom_errorbar(aes(ymin='test_roc_auc_lower', ymax='test_roc_auc_upper'),
                    width=0.1,
                    size=0.5,
                    alpha=0.7)
    + scale_x_log10()
    + facet_grid('enr ~ env_heterogeneity', labeller=custom_labeller_dict)
    + labs(x="Sample Size",y="ROC-AUC",color="Model",
           title="OOD Classification Performance",
           subtitle="Environmental Heterogeneity")
    +scale_color_manual(values=custom_colours)
    + theme(
        strip_text_x=element_text(size=10, color='black', weight='bold'),
        strip_background_x=element_rect(fill='#e0e0e0', color='black', linewidth=0.5), # Changed size to linewidth
        strip_text_y=element_text(size=10, color='black', angle=270, weight='bold'),
        strip_background_y=element_rect(fill='#e0e0e0', color='black', linewidth=0.5), # Changed size to linewidth
        figure_size=(10, 8),
        panel_grid_major=element_line(color='gray', linetype='dotted', linewidth=0.2), # Changed size to linewidth
        panel_grid_minor=element_blank(),
        panel_background=element_rect(fill='white', color='black', linewidth=0.5), # Changed size to linewidth
        axis_line=element_line(color='black', linewidth=0.5), # Changed size to linewidth
        axis_ticks=element_line(color='black', linewidth=0.5), # Changed size to linewidth
        text=element_text(size=11, color='black'),
        plot_title=element_text(size=14, ha='center', weight='bold'),
        legend_title=element_text(size=10, weight='bold'),
        legend_text=element_text(size=9),
        plot_subtitle=element_text(size=10,ha='center',margin={'b':1.5,'t':2.}),
        plot_margin=0.05
    )
)

causal_discovery_plot = (
    ggplot(df_filtered, aes(x='sample_size', y='avg_test_f1', color='model', group='model'))
    + geom_line(size=1.0)
    + geom_errorbar(aes(ymin='test_f1_lower',ymax='test_f1_upper'),width=0.1,size=0.5,alpha=0.7)
    + scale_x_log10()
    + facet_grid('enr ~ env_heterogeneity', labeller=custom_labeller_dict)
    + labs(x="Sample Size",y="F1 Score",color="Model",
           title= "Causal Discovery Performance",
           subtitle="Environmental Heterogeneity")
    +scale_color_manual(values=custom_colours)
    + theme(
        strip_text_x=element_text(size=10, color='black', weight='bold'),
        strip_background_x=element_rect(fill='#e0e0e0', color='black', linewidth=0.5), # Changed size to linewidth
        strip_text_y=element_text(size=10, color='black', angle=270, weight='bold'),
        strip_background_y=element_rect(fill='#e0e0e0', color='black', linewidth=0.5), # Changed size to linewidth
        figure_size=(10, 8),
        panel_grid_major=element_line(color='gray', linetype='dotted', linewidth=0.2), # Changed size to linewidth
        panel_grid_minor=element_blank(),
        panel_background=element_rect(fill='white', color='black', linewidth=0.5), # Changed size to linewidth
        axis_line=element_line(color='black', linewidth=0.5), # Changed size to linewidth
        axis_ticks=element_line(color='black', linewidth=0.5), # Changed size to linewidth
        text=element_text(size=11, color='black'),
        plot_title=element_text(size=14, ha='center', weight='bold'),
        legend_title=element_text(size=10, weight='bold',x=1),
        legend_text=element_text(size=9),
        plot_subtitle=element_text(size=10,ha='center',margin={'b':1.5,'t':2.}),
        plot_margin=0.05
    )
)


#causal_discovery_plot.show()
#test_results_plot.show()
fig = causal_discovery_plot.draw()
#fig.text(0.5, 0.95, 'Environmental Heterogeneity',ha='center', va='bottom', fontsize=12, weight='bold')
fig.text(0.785, 0.5, 'Edge-to-Node Ratio',
         ha='left', va='center', rotation=270, fontsize=10)
fig.savefig(fname="experiments/synthetic/plots/causal-discovery-plot-2.png",dpi=300)

fig = test_results_plot.draw()
fig.text(0.785, 0.5, 'Edge-to-Node Ratio',
         ha='left', va='center', rotation=270, fontsize=10)
fig.savefig(fname="experiments/synthetic/plots/OOD-performance-plot-2.png",dpi=300)

plt.show()
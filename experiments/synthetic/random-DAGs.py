import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from src.model import SoftDecisionTree
from utils.general import SoftTreeArgs,init_hard_tree
from utils.featuriser import FeatureMask
import pickle
import torch
from torch.utils.data import DataLoader,TensorDataset
import random
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import sys
import os
import random

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
curr_dir = os.path.dirname(os.path.abspath(__file__))

def generate_random_graph(num_nodes,num_edges,p_cts):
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

def generate_data_from_graph(graph,target_node,num_samples,noise_to_signal_ratio=0.25):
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
        if graph.in_degree(node)>0:
            node_value = torch.zeros(num_samples)
            if node == target_node:
                torch.manual_seed(0)
            else:
                torch.manual_seed(random.randint(0,2**10-1)+len(ordered_nodes))
            for parent in graph.predecessors(node):
                weight = random.choice([-1.,1.])
                node_value += weight*data[:,node_to_idx[parent]]
                graph.edges[(parent,node)]['weight'] = weight            
            
            signal_power = torch.var(node_value) + torch.mean(node_value)**2
            noise_power = noise_to_signal_ratio*signal_power
            node_value += torch.normal(torch.tensor(0.),noise_power,size=node_value.shape) #standard normal noise fixed to the noise_to_signal_ratio
            #node_value = torch.sigmoid(1.*node_value).float()
            data = torch.cat([data,node_value.view(-1,1)],dim=1)
            node_to_idx[node] = N
            N+=1
    
    for node in ordered_nodes_:
        if not graph.nodes[node].get('cts_data'):
            binary_outcome = (data[:,node_to_idx[node]]>=0.5).float()
            #binary_outcome = torch.abs(binary_outcome-torch.bernoulli(torch.full(binary_outcome.shape,0.15)))
            #data[:,node_to_idx[node]] = binary_outcome 
            data[:,node_to_idx[node]] = torch.bernoulli(torch.sigmoid(data[:,node_to_idx[node]]))

    
    return data,node_to_idx

def generate_data(num_nodes,num_edges,p_cts,num_samples,num_envs,batch_size=100):
    G,possible_targets = generate_random_graph(num_nodes,num_edges,p_cts)
    target_node = possible_targets[np.argmax([G.in_degree(node) for node in possible_targets])] #select the node with maximum num of parents
    G.nodes[target_node]['cts_data'] = False #makes the target categorical
    #nx.draw(G, with_labels=True)
    #plt.show()

    #train data
    train_envs = []
    X_train_raw = []
    y_train_raw = []

    for e in range(num_envs):
        data,node_to_idx = generate_data_from_graph(G,target_node,num_samples)
        y = data[:,node_to_idx[target_node]].type(torch.int64)
        if target_node < data.shape[1]-1:
            X = torch.cat([data[:,:target_node],data[:,target_node+1:]],dim=1)
        else:
            X = data[:,:target_node]
        X_train_raw.append(X.float())
        y_train_raw.append(y)
        train_envs.append(DataLoader(TensorDataset(X,y),batch_size=batch_size))

    X_train_raw,y_train_raw = torch.cat(X_train_raw,dim=0),torch.cat(y_train_raw,dim=0)
    train_loader = DataLoader(TensorDataset(X_train_raw,y_train_raw),batch_size=batch_size)
    X_train_raw,y_train_raw = np.array(X_train_raw),np.array(y_train_raw).astype(int)
    
    #test data
    test_data,node_to_idx = generate_data_from_graph(G,target_node,num_samples)
    y_test_raw = test_data[:,node_to_idx[target_node]].type(torch.int64)
    if target_node < test_data.shape[1]-1:
        X_test_raw = torch.cat([test_data[:,:target_node],test_data[:,target_node+1:]],dim=1)
    else:
        X_test_raw = test_data[:,:target_node].float()
    test_loader = DataLoader(TensorDataset(X_test_raw,y_test_raw),batch_size=batch_size)
    X_test_raw,y_test_raw = np.array(X_test_raw),np.array(y_test_raw).astype(int)

    return {'train_envs': train_envs, 'train_loader':train_loader, 'train_raw': (X_train_raw,y_train_raw),
            'test_loader':test_loader, 'test_raw':(X_test_raw,y_test_raw), 'target_node':target_node, 'graph':G}

#visualise data
"""data = generate_data(5,6,0.6,2000)
X_train_raw,y_train_raw = data['train_raw']
G = data['graph']

df = pd.DataFrame(np.concatenate([X_train_raw,y_train_raw.reshape(-1,1)],axis=1))
print(f"target node: {data['target_node']}")
print(G.edges(data=True))
print(G.nodes(data=True))

print(df.head(10))
print(df.describe())
#nx.draw(G, with_labels=True)
#plt.show()"""

def experiment(num_trials,input_dim,data,max_depth=3,save_results=False):
    print("Running Experiment 1..")
    X_train_raw,y_train_raw = data['train_raw']
    X_test_raw,y_test_raw = data['test_raw']
    hard_tree,random_forest = DecisionTreeClassifier(max_depth=max_depth,random_state=0), RandomForestClassifier(n_estimators=10,random_state=0)
    hard_tree.fit(X_train_raw,y_train_raw)
    random_forest.fit(X_train_raw,y_train_raw)

    tree_preds,forest_preds = hard_tree.predict(X_test_raw),random_forest.predict(X_test_raw)
    tree_acc, forest_acc = accuracy_score(y_test_raw,tree_preds),accuracy_score(y_test_raw,forest_preds)

    erm_test_accuracy = []
    irm_test_accuracy = []

    train_loader = data['train_loader']
    train_envs = data['train_envs']
    test_loader = data['test_loader']
    for trial in range(num_trials):
        init_values,leaf_dist = init_hard_tree(in_features=input_dim,max_depth=max_depth,X_train_raw=X_train_raw,y_train_raw=y_train_raw)
        tree_args = SoftTreeArgs(in_features=input_dim,output_dim=2,batch_size=20,lr=0.01,max_depth=max_depth,log_interval=1,device='cpu',init_values=init_values,leaf_dist=leaf_dist)
        #tree_args.set_even_leaf_dist_()

        soft_tree_erm = SoftDecisionTree(tree_args,mask=FeatureMask(input_dim,device=tree_args.device))
        soft_tree_irm = SoftDecisionTree(tree_args,mask=FeatureMask(input_dim,device=tree_args.device))
        
        print(f"ERM Training {trial+1}")
        for epoch in range(1,101):
            soft_tree_erm.train_erm(train_loader,epoch,l1_weight_tree=0.1)
            pass

        print(f"IRM Training {trial+1}")
        p_scheduler = 2
        num_epochs = 2*input_dim*p_scheduler*4+10
        for epoch in range(1,num_epochs+1):
            soft_tree_irm.train_new(train_loader,train_envs,epoch,l1_weight_tree=1.,penalty_scheduler=p_scheduler,penalty_stop=num_epochs-10,mask_lr=1.)
            #soft_tree_irm.train_irm(train_envs,epoch,l1_weight_tree=1.,penalty_anneal_iters=10,penalty_weight=10)
        
        soft_tree_irm.mask.best_sample_()
        erm_test_accuracy.append(soft_tree_erm.test_(test_loader,print_result=False,return_stats=True)['acc'])
        irm_test_accuracy.append(soft_tree_irm.test_(test_loader,print_result=False,return_stats=True)['acc'])

        G = data['graph']
        target_node = data['target_node']
        print(f"Target Node: {target_node}")
        print(f"Causal Features: {list(G.predecessors(target_node))}")
        soft_tree_irm.mask.best_sample_()
        print(f"Learned Features: {soft_tree_irm.mask.z}")
        



    print(f"hard tree acc: {100*tree_acc:0.2f}%")
    print(f"random forest acc: {100*forest_acc:.2f}%")
    print(f"soft tree (erm) acc: {np.mean(erm_test_accuracy):0.2f}%")
    print(f"soft tree (irm) acc: {np.mean(irm_test_accuracy):0.2f}%")

    #results_file_path = os.path.join(curr_dir,'results/random-DAGs-experiment-1.pickle')

    models = ['hard tree', 'random forest', 'soft tree (erm)', 'soft tree (irm)']
    acc = [100*tree_acc,100*forest_acc,np.mean(erm_test_accuracy),np.mean(irm_test_accuracy)]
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
    plt.show()

    return acc

save_results = True
results_file_path = os.path.join(curr_dir,'results/random-DAGs-experiment.pickle')
results = []
for n_nodes in [5,10]:
    for enr in [1.2,1.6]:
        for sample_size in [50,500,5000]:
            test_acc = []
            for trial in range(10):
                data = generate_data(num_nodes=n_nodes,num_edges=enr*n_nodes,p_cts=1.0,num_samples=sample_size,num_envs=5,batch_size=500)
                X_train_raw,y_train_raw = data['train_raw']
                G = data['graph']
                df = pd.DataFrame(np.concatenate([X_train_raw,y_train_raw.reshape(-1,1)],axis=1))
                print(df.head(10))
                print(df.describe())

                test_acc.append(experiment(num_trials=10,input_dim=n_nodes-1,data=data,save_results=True))
                #results[n_nodes][enr][sample_size] = avg_test_acc
            test_acc = np.array(test_acc)
            avg_test_acc = np.mean(test_acc,axis=1)
            n_runs = test_acc.shape[0]
            std_test_acc = np.std(test_acc,axis=1,ddof=1)
            standard_error = std_test_acc/np.sqrt(n_runs)

            # Calculating the t-critical value for 95% CI
            t_critical = stats.t.ppf((1 + 0.95) / 2, df=n_runs - 1)
            error = t_critical*standard_error

            test_acc_lower = avg_test_acc-error
            test_acc_upper = avg_test_acc+error
            for i,model in enumerate(['hard tree', 'random forest', 'soft tree (erm)', 'soft tree (irm)']):
                results.append({
                    'enr':enr,
                    'n_nodes':n_nodes,
                    'sample_size':sample_size,
                    'model':model,
                    'avg_test_acc':avg_test_acc[i],
                    'test_acc_lower': test_acc_lower[i],
                    'test_acc_upper':test_acc_upper[i]
                })
            #print(G.edges(data=True))
            #print(G.nodes(data=True))

if save_results:
        with open(results_file_path,"wb") as file:
            pickle.dump(results,file)

#plot
df = pd.DataFrame(results)
df['enr'] = pd.Categorical(df['enr'])
df['n_nodes'] = pd.Categorical(df['n_nodes'])
df['model'] = pd.Categorical(df['model'])
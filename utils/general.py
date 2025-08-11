from utils.featuriser import FeatureMask
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score,StratifiedKFold
from mlxtend.feature_selection import SequentialFeatureSelector as SFS
import itertools
import copy
import torch
import numpy as np
import math
from torch import nn

class SoftTreeArgs():
    def __init__(self,in_features,output_dim,
                 batch_size=16,device='mps',lmbda=0.1,max_depth=3,lr=0.001,momentum=0.1,log_interval=1,
                 init_values=None,beta=None,even_leaf_dist=False,dtype=torch.float16,leaf_dist=None,
                 node_func=None):
        self.in_features = in_features
        self.output_dim = output_dim
        self.batch_size = batch_size
        self.device = device
        self.lmbda = lmbda
        self.max_depth = max_depth
        self.lr = lr
        self.momentum = momentum
        self.log_interval = log_interval
        self.init_values = init_values
        self.beta = beta
        self.dtype=dtype
        self.node_func= node_func
        self.leaf_dist = leaf_dist
        if even_leaf_dist:
            self.set_even_leaf_dist_()

    def set_even_leaf_dist_(self,eps=0.0000001):
        try:
            assert self.output_dim == 2
        except:
            raise Exception(f"_set_even_leaf_dist only supports 2-dimensional distributions at this time. Received output_dim {self.output_dim}")
        leaf_dist ={}
        delta = 1/(2**self.max_depth-1)
        for i in range(2**self.max_depth):
            pos = 2**self.max_depth-1+i
            leaf_dist[pos] = torch.tensor([0,torch.log(torch.tensor((1.-i*delta+eps)/(i*delta+eps)))]) #from (0,1) to (1,0)

        self.leaf_dist = leaf_dist
    
    def set_alternating_leaf_dist_(self,eps=1e-10):
        leaf_dist = {pos+2**self.max_depth-1:torch.tensor([0,torch.log(torch.tensor((1.-(pos%2)+eps)/((pos%2)+eps)))]) 
                     for pos in range(2**self.max_depth)}
        self.leaf_dist = leaf_dist
        


class PaddedTree():
    def __init__(self,feature,threshold,max_depth,dummy_nodes,leaf):
        self.feature = feature
        self.threshold = threshold
        self.leaf = leaf
        self.max_depth = max_depth
        self.dummy_nodes = dummy_nodes
        self.node_count = len(feature)

class DummyNode():
    def __init__(self,feature,threshold,leaf):
        self.feature = feature
        self.threshold = threshold
        self.leaf = leaf

def add_dummy_nodes(tree_clf:DecisionTreeClassifier):
    """
    This function pads a hard decision tree by adding dummy nodes s.t. 
    if the tree has max_depth d, then it will return a tree with 2**(d+1) -1 nodes.
      
    Leaf nodes in the original tree at depth <d will become dummy nodes which
    inherit the feature and threshold values of their parents and pass these on
    to their children until we reach the max_depth d.
    """
    
    tree = tree_clf.tree_
    max_depth = tree.max_depth
    feature = [] #preferred ordering
    threshold = [] #preferred ordering
    leaf = []

    node_id = [0] #tracks the node in DecisionTreeClassifier.tree_ object. should be ordered in such a way that the nodes they point to follow our preferred ordering
    dummy_nodes = [] #tracks whether a node is dummy (1) or not (0)
    while len(feature) < (2**(max_depth+1))-1:
        node = node_id.pop(0)
        if type(node) == DummyNode:
            feature.append(node.feature)
            threshold.append(node.threshold)
            leaf.append(node.leaf)
            node_id.append(node) #left child
            node_id.append(node) #right child
            dummy_nodes.append(1)
            continue
        ft,th = tree.feature[node],tree.threshold[node]
        if ft!= -2: #inner node
            feature.append(ft)
            threshold.append(th)
            leaf.append(None)
            node_id.append(tree.children_left[node]) #left child
            node_id.append(tree.children_right[node]) #right child
            dummy_nodes.append(0)
        else: #leaf node 
            pos = len(feature) #position of current node in our preferred ordering
            if pos==0: #root node is leaf
                return PaddedTree(feature,threshold,max_depth,dummy_nodes)
            par_pos = (pos-1)//2 #position of parent node in our preferred ordering

            #compute leaf value
            class_count = tree.value[node][0]
            total_count = np.sum(class_count)
            if total_count>0:
                leaf_value = class_count/total_count
            else:
                leaf_value = np.zeros(tree_clf.n_classes_)

            dummy = DummyNode(feature[par_pos],threshold[par_pos],leaf=leaf_value)

            feature.append(dummy.feature)
            threshold.append(dummy.threshold)
            leaf.append(dummy.leaf)
            node_id.append(dummy) # left child
            node_id.append(dummy) # right child
            dummy_nodes.append(1)

    return PaddedTree(feature,threshold,max_depth,dummy_nodes,leaf)

def init_hard_tree(in_features,max_depth,X_train_raw,y_train_raw,random_state=None,dtype=torch.float32):
    hard_tree = DecisionTreeClassifier(max_depth=max_depth,random_state=random_state)
    hard_tree.fit(X_train_raw,y_train_raw)
    padded_tree = add_dummy_nodes(hard_tree)
    init_values = {}
    leaf_dist = {}
    for node in range(padded_tree.node_count):
        if padded_tree.leaf[node] is None:
            w = nn.Linear(in_features,1)
            ft,th = padded_tree.feature[node],padded_tree.threshold[node]
            tree_weight = torch.zeros(1,in_features)
            tree_weight[:,ft] = 1.
            tree_bias = torch.tensor(-1*th)
            w.weight.data = tree_weight
            w.bias.data = tree_bias
            init_values[node] = w.to(dtype=dtype)
        else:
            leaf_value = padded_tree.leaf[node]
            leaf_dist[node] = torch.tensor([0,torch.log(torch.tensor(leaf_value[0]/(1-leaf_value[0])))],dtype=dtype)
    

    return init_values,leaf_dist

def cross_entropy_penalty(model,X,y,output_dim,clip_eps=1e-10):
    if type(X) == torch.Tensor:
        X = X.detach().cpu().numpy()
    if type(y) == torch.Tensor:
        y  = y.detach().cpu().numpy()

    new_model = copy.deepcopy(model)
    new_model.fit(X,y)
    y_1 = model.predict_proba(X)
    y_2 = new_model.predict_proba(X)
    N = y_1.shape[0]
    try:
        assert(output_dim==len(model.classes_))
        assert(output_dim==len(new_model.classes_))
    except:
        missing_classes_1 = set([i for i in range(output_dim)])-set(model.classes_)
        missing_classes_2 = set([i for i in range(output_dim)])-set(new_model.classes_)
        y_1 = np.insert(y_1,list(missing_classes_1),0,axis=1)
        y_2 = np.insert(y_2,list(missing_classes_2),0,axis=1)

    y_1 = np.clip(y_1,clip_eps,1 - clip_eps)
    cross_entropy = -1*np.mean(np.matmul(y_2.reshape((N,1,output_dim)),np.log(y_1).reshape((N,output_dim,1))))

    return cross_entropy

def linear_penalty(model,X,y,output_dim,penalty='l2'):
    """
    model: a fitted linear model (e.g.Logistic regression)
    X,y: numpy arrays

    returns: fits a new linear model on X,y and returns a distance penalty between coefficients of input model and new model.
    """
    new_model = copy.deepcopy(model)
    new_model.fit(X,y)
    coef_1 = model.coef_
    coef_2 = new_model.coef_
    if penalty == 'l1':
        return np.sum(np.abs(coef_1 - coef_2))
    elif penalty == 'l2':
        return np.sqrt(np.sum((coef_1 - coef_2)**2))
    elif penalty == 'cosine':
        norm_1 = np.linalg.norm(coef_1)
        norm_2 = np.linalg.norm(coef_2)
        if norm_1 == 0 or norm_2 == 0:
            return 0
        return 1 - np.dot(coef_1,coef_2)/(norm_1*norm_2)
    else:
        raise ValueError(f"Unknown penalty type: {penalty}. Supported types are 'l1', 'l2', and 'cosine'.")

def decision_tree_penalty(tree,X,y,output_dim,clip_eps=1e-10):
    """
     tree: a fitted DecisionTreeClassifier object
     X,y: numpy arrays

     returns: fits a new tree on X,y and returns a cross-entropy loss between predictions of input tree and new tree
    """
    new_tree = DecisionTreeClassifier(max_depth=tree.max_depth,random_state=tree.get_params().get('random_state')) 
    new_tree.fit(X,y)
    y_1 = tree.predict_proba(X)
    y_2 = new_tree.predict_proba(X)
    N = y_1.shape[0]
    try:
        assert(output_dim == tree.tree_.n_classes)
        assert(output_dim == new_tree.tree_.n_classes)
    except:
        missing_classes_1 = set([i for i in range(output_dim)])-set(tree.classes_)
        missing_classes_2 = set([i for i in range(output_dim)])-set(new_tree.classes_)
        y_1 = np.insert(y_1,list(missing_classes_1),0,axis=1)
        y_2 = np.insert(y_2,list(missing_classes_2),0,axis=1)

    y_1 = np.clip(y_1,clip_eps,1 - clip_eps)
    cross_entropy = -1*np.mean(np.matmul(y_2.reshape((N,1,output_dim)),np.log(y_1).reshape((N,output_dim,1))))

    return cross_entropy

def new_tree_penalty(soft_tree,X,y,aug_multiplier=0):
    """this computes an optimal hard decision tree given data and target and then computes
    the soft_tree loss (over X) wrt target values computed from the hard tree. Note that phi
    is applied to the data X in train_irm before it is passed to this function."""
    tree_classifier = DecisionTreeClassifier(max_depth=soft_tree.args.max_depth,random_state=0) #important to fix random state so in the case where features tie, we always get the same tree structure.
    if type(X) == torch.Tensor:
        X = X.detach().cpu().numpy()
    if type(y) == torch.Tensor:
        y  = y.detach().cpu().numpy()
    
    tree_classifier.fit(X,y)
    #generate additional data points?
    max_features = np.max(X,axis=0)
    min_features = np.min(X,axis=0)
    X_aug = (max_features-min_features)*np.random.rand(aug_multiplier*X.shape[0],X.shape[1]) + min_features
    X = np.concatenate([X,X_aug],axis=0)

    y_pred = tree_classifier.predict_proba(X)
    try:
        assert(soft_tree.args.output_dim == tree_classifier.tree_.n_classes)
    except:
        missing_classes = set([i for i in range(soft_tree.args.output_dim)])-set(tree_classifier.classes_)
        y_pred = np.insert(y_pred,list(missing_classes),0,axis=1)
    
    X = torch.tensor(X,dtype=torch.float32).to(soft_tree.args.device)
    y_ = torch.tensor(y_pred,dtype=torch.float32).to(soft_tree.args.device)
    batch_size = y_.shape[0]
    soft_tree.define_extras(batch_size)
    
    try: loss,output,C = soft_tree.cal_loss(X,y_,apply_phi=False) #false because phi has already been applied to X
    except: import pdb;pdb.set_trace()
    #TQ = torch.bmm(y.clone().view(batch_size, 1, soft_tree.args.output_dim).to(output.dtype), torch.log(output).clone().view(batch_size, soft_tree.args.output_dim, 1)).view(-1,1)
    #max_nll_loss = torch.mean(-1.*TQ)
    return loss

def invariant_feature_selection(envs,max_depth,output_dim,t_stop=None,forward=True,random_state=None):
    """
    envs: a list of tuples (X,y) where X and y are numpy arrays.
    returns: a mask phi that selects a subset of features in X
    """
    E = len(envs)
    try:
        m = envs[0][0].shape[1]
    except:
        m = next(iter(envs[0]))[0].shape[1]
    t = 0
    if t_stop==None:
        t_stop = m
    s = 1-forward
    phi = np.array([1.*s for _ in range(m)])
    phi_best = np.array([s for _ in range(m)])
    phi_prev = np.array([-1 for _ in range(m) ])
    while t < t_stop and np.any(phi_prev!=phi_best):
        t+=1
        phi_prev = phi_best.copy()
        pen_min = np.inf
        for i in range(m):
            phi[i] = 1-s
            pen = 0
            for e in range(E-1):
                tree = DecisionTreeClassifier(max_depth=max_depth,random_state=random_state)
                data = envs[e]
                try:
                    X,y = next(iter(data))
                except:
                    X,y = data
                if type(X) == torch.Tensor:
                    X = X.detach().cpu().numpy()
                if type(y) == torch.Tensor:
                    y  = y.detach().cpu().numpy()

                tree.fit(phi*X,y)
                pen += max([cross_entropy_penalty(tree,phi*X,y,output_dim) 
                            for loader in envs[e+1:] for X,y in [next(iter(loader))]])
            if pen<pen_min:
                pen_min = pen
                phi_best = phi.copy()
            phi[i] = phi_prev[i]
        phi = phi_best.copy()
    
    return phi_best

def scale_fit(X_train,y_train,model,scaler=StandardScaler()):
    X_train_scaled = scaler.fit_transform(X_train)
    model.fit(X_train_scaled,y_train)
    
    return model,scaler

def forward_stepwise(X_train,y_train,model,n_splits=2,random_state=None):
    sfs = SFS(
    model,
    k_features='best',
    forward=True,
    floating=False,
    scoring='roc_auc', 
    cv=StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state),
    n_jobs=-1          
    )
    sfs.fit(X_train,y_train)
    features = list(sfs.k_feature_idx_)

    return features

def best_subset_selection(X_train,y_train,model,max_features=None,n_splits=2,random_state=None):
    all_features = [i for i in range(X_train.shape[1])]
    num_feats = len(all_features)
    if max_features == None or max_features > num_feats:
        max_features = num_feats
    best_score = -np.inf
    best_subset = []
    for k in range(1,max_features+1):
        for subset in itertools.combinations(all_features,k):
            subset = list(subset)
            try:
                cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
                score = np.mean(cross_val_score(model,X_train[:,subset],y_train,cv=cv,scoring='roc_auc'))

                if score > best_score:
                    best_score = score
                    best_subset = subset[:]
            except Exception as e:
                print(f"Could not fit a model for subset {subset} : {e}")
    
    return best_subset,best_score

def best_invariant_subset(envs,model,max_features=None,output_dim=2):
    all_features = [i for i in range(next(iter(envs[0]))[0].shape[1])]
    num_feats = len(all_features)
    num_envs = len(envs)
    if max_features == None or max_features > num_feats:
        max_features = num_feats
    pen_min = np.inf
    best_subset = []
    for k in range(1,max_features+1):
        for subset in itertools.combinations(all_features,k):
            subset = list(subset)
            pen = []
            for e in range(num_envs-1):
                scaler = StandardScaler()
                data = envs[e]
                X_train,y_train = next(iter(data))
                X_train,y_train = X_train.detach().cpu().numpy(),y_train.detach().cpu().numpy()
                X_train_scaled = scaler.fit_transform(X_train)
                if len(np.unique(y_train)) < 2:
                    continue
                model.fit(X_train_scaled[:,subset],y_train)
                pen += [cross_entropy_penalty(model,scaler.transform(X)[:,subset],y,output_dim) for loader in envs[e+1:] 
                        for X,y in [next(iter(loader))] if len(np.unique(y)) >= 2]
            
            pen_max = max(pen)
            if pen_max<pen_min:
                best_subset = subset[:]
                pen_min = pen_max
    
    return best_subset,pen_min

def invariant_stepwise_selection(envs,model,max_features=None,output_dim=2,forward=True):
    """
    envs: a list of tuples (X,y) where X and y are numpy arrays.
    returns: a mask phi that selects a subset of features in X
    """
    num_envs = len(envs)
    num_feats = next(iter(envs[0]))[0].shape[1]
    t = 0
    if max_features==None or max_features<num_feats:
        t_stop = num_feats
    s = 1-forward
    phi = np.array([s for _ in range(num_feats)])
    phi_best = np.array([s for _ in range(num_feats)])
    phi_prev = np.array([-1 for _ in range(num_feats) ])
    while t < t_stop and np.any(phi_prev!=phi_best):
        t+=1
        phi_prev = phi_best.copy()
        pen_min = np.inf
        for i in range(num_feats):
            phi[i] = 1-s
            subset = np.where(phi==1)[0].tolist()
            if not subset:
                continue
            pen = []
            for e in range(num_envs-1):
               scaler = StandardScaler()
               data = envs[e]
               X_train,y_train = next(iter(data))
               X_train,y_train = X_train.detach().cpu().numpy(),y_train.detach().cpu().numpy()
               X_train_scaled = scaler.fit_transform(X_train)
               if len(np.unique(y_train)) < 2:
                    continue
               model.fit(X_train_scaled[:,subset],y_train)
               pen += [cross_entropy_penalty(model,scaler.transform(X)[:,subset],y,output_dim) for loader in envs[e+1:] 
                       for X,y in [next(iter(loader))] if len(np.unique(y)) >= 2]
            
            pen_max = max(pen)
            if pen_max<pen_min:
                pen_min = pen_max
                phi_best = phi.copy()
            phi[i] = phi_prev[i]
        phi = phi_best.copy()
    
    return np.where(phi==1)[0].tolist()

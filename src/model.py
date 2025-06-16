import os
import time

import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.autograd import Variable
from utils.general import new_tree_penalty,add_dummy_nodes
from utils.featuriser import FeatureMask
from sklearn.tree import DecisionTreeClassifier

def assign_init_value(pos,init_val=None):
    if init_val!= None:
        try:
            assert init_val[pos]!=None
            return init_val[pos]
        except:
            pass
    return None

class InnerNode():

    def __init__(self, depth, args, pos):
        self.args = args
        self.pos = pos
        self.fc = assign_init_value(pos,self.args.init_values)
        if self.fc == None:
            if self.args.node_func == None:
                self.fc = nn.Linear(args.in_features, 1)
            else:
                self.fc = self.args.node_func(args.in_features)
            
        self.fc =self.fc.to(self.args.device)
        beta = assign_init_value(pos,self.args.beta)
        if beta == None:
            beta = torch.randn(1).to(self.args.device)
        self.beta = nn.Parameter(beta).to(self.args.device)
        self.leaf = False
        self.prob = None
        self.leaf_accumulator = []
        self.lmbda = self.args.lmbda * 2 ** (-depth)
        self.build_child(depth)
        self.penalties = []

    def reset(self):
        self.leaf_accumulator = []
        self.penalties = []
        self.left.reset()
        self.right.reset()

    def build_child(self, depth):
        if depth < self.args.max_depth:
            self.left = InnerNode(depth+1, self.args,2*self.pos+1)
            self.right = InnerNode(depth+1, self.args,2*self.pos+2)
        else :
            self.left = LeafNode(self.args,2*self.pos+1)
            self.right = LeafNode(self.args,2*self.pos+2)

    def forward(self, x):
        return(F.sigmoid(self.beta*self.fc(x)))
    
    def select_next(self, x):
        prob = self.forward(x)
        if prob < 0.5:
            return(self.left, prob)
        else:
            return(self.right, prob)

    def cal_prob(self, x, path_prob):
        self.prob = self.forward(x) #probability of selecting right node
        self.path_prob = path_prob
        left_leaf_accumulator = self.left.cal_prob(x, path_prob * (1-self.prob))
        right_leaf_accumulator = self.right.cal_prob(x, path_prob * self.prob)
        self.leaf_accumulator.extend(left_leaf_accumulator)
        self.leaf_accumulator.extend(right_leaf_accumulator)
        return(self.leaf_accumulator)

    def get_penalty(self):
        penalty = (torch.sum(self.prob * self.path_prob) / torch.sum(self.path_prob), self.lmbda)
        if not self.left.leaf:
            left_penalty = self.left.get_penalty()
            right_penalty = self.right.get_penalty()
            self.penalties.append(penalty)
            self.penalties.extend(left_penalty)
            self.penalties.extend(right_penalty)
        return(self.penalties)


class LeafNode():
    def __init__(self, args, pos):
        self.args = args
        param = assign_init_value(pos,self.args.leaf_dist)
        if param == None:
            param = torch.randn(self.args.output_dim)
        
        self.param = nn.Parameter(param).to(self.args.device)
        self.leaf = True
        self.softmax = nn.Softmax(dim=1)

    def forward(self):
        return(self.softmax(self.param.view(1,-1)))

    def reset(self):
        pass

    def cal_prob(self, x, path_prob):
        Q = self.forward()
        #Q = Q.expand((self.args.batch_size, self.args.output_dim))
        Q = Q.expand((path_prob.size()[0], self.args.output_dim))
        return([[path_prob, Q]])


class SoftDecisionTree(nn.Module):

    def __init__(self, args, mask=None):
        super(SoftDecisionTree, self).__init__()
        self.args = args
        self.root = InnerNode(1, self.args,0)
        self.mask = mask        
        self.collect_parameters() ##collect parameters and modules under root node
        #self.optimizer = optim.SGD(self.parameters(), lr=self.args.lr, momentum=self.args.momentum)
        self.optimiser = optim.SGD(self.param_list, lr=self.args.lr, momentum=self.args.momentum)
        self.optimiser_nodes = optim.SGD(self.node_params, lr=self.args.lr, momentum=self.args.momentum)
        self.optimiser_leaves = optim.SGD(self.leaf_params, lr=self.args.lr, momentum=self.args.momentum)
        self.optimiser_mask = optim.SGD([self.mask.weight], lr=self.args.lr, momentum=self.args.momentum)
        self.define_extras(self.args.batch_size)

    def define_extras(self, batch_size):
        ##define target_onehot and path_prob_init batch size, because these need to be defined according to batch size, which can differ
        self.target_onehot = torch.FloatTensor(batch_size, self.args.output_dim)
        self.target_onehot = Variable(self.target_onehot).to(self.args.device)
        self.path_prob_init = Variable(torch.ones(batch_size, 1)).to(self.args.device)
    '''
    def forward(self, x):
        node = self.root
        path_prob = Variable(torch.ones(self.args.batch_size, 1))
        while not node.leaf:
            node, prob = node.select_next(x)
            path_prob *= prob
        return node()
    '''    
    def cal_loss(self, x, y,mask_input=True):
        batch_size = y.size()[0]
        if mask_input: 
            x = self.mask(self.mask(x)) #mask twice so that gradient is 2z = 0 @z=0
        
        leaf_accumulator = self.root.cal_prob(x, self.path_prob_init)
        loss = 0.
        max_prob = [-1. for _ in range(batch_size)]
        max_Q = [torch.zeros(self.args.output_dim) for _ in range(batch_size)]
        for (path_prob, Q) in leaf_accumulator:
            TQ = torch.bmm(y.clone().view(batch_size, 1, self.args.output_dim).to(Q.dtype), torch.log(Q).clone().view(batch_size, self.args.output_dim, 1)).view(-1,1)
            loss += path_prob * TQ
            path_prob_numpy = path_prob.cpu().data.numpy().reshape(-1)
            for i in range(batch_size):
                if max_prob[i] < path_prob_numpy[i]:
                    max_prob[i] = path_prob_numpy[i]
                    max_Q[i] = Q[i]
        loss = loss.mean()
        penalties = self.root.get_penalty()
        C = 0.
        for (penalty, lmbda) in penalties:
            C -= lmbda * 0.5 *(torch.log(penalty) + torch.log(1-penalty))
        output = torch.stack(max_Q)
        self.root.reset() ##reset all stacked calculation
        return(-loss, output, C) ## -log(loss) will always output non, because loss is always below zero. I suspect this is the mistake of the paper?

    def collect_parameters(self):
        nodes = [self.root]
        self.module_list = nn.ModuleList()
        self.param_list = nn.ParameterList()
        self.leaf_params = nn.ParameterList()
        self.phi_params = nn.ParameterList()
        self.node_params = nn.ParameterList()
        if self.mask != None:
            #self.phi_params.extend([module.weight for module in self.mask.layers])
            #self.param_list.extend([module.weight for module in self.mask.layers])
            pass
        while nodes:
            node = nodes.pop(0)
            if node.leaf:
                param = node.param
                self.leaf_params.append(param)
                self.param_list.append(param)
            else:
                fc = node.fc
                beta = node.beta
                nodes.append(node.left) #change to append node.left first and then node.right after 
                nodes.append(node.right)
                #self.param_list.append(beta)
                self.param_list.append(fc.weight)
                self.param_list.append(fc.bias)
                self.node_params.append(fc.weight)
                self.node_params.append(fc.bias)
                self.module_list.append(fc)

        self.param_list.extend(self.leaf_params)


    def train_erm(self, train_loader, epoch, print_progress=True,return_stats=False,l1_weight_tree=0,fix_leaves=False,mask_input=False):
        self.train()
        self.define_extras(self.args.batch_size)
        num_data_points_processed = 0
        z_samples = []
        batch_loss = []
        for batch_idx, (data, target) in enumerate(train_loader):
            correct = 0
            data, target = data.to(self.args.device), target.to(self.args.device)
            #data = data.view(self.args.batch_size,-1)
            target = Variable(target)
            target_ = target.view(-1,1)
            batch_size = target_.size()[0]
            #data = data.view(batch_size,-1)
            if mask_input:
                self.mask.weight.data = self.mask.weight.data.detach()
                self.mask.sample_()
                z_samples.append(self.mask.z.clone())
                data = self.mask(data)

            ##convert int target to one-hot vector
            data = Variable(data)
            if not batch_size == self.args.batch_size: #because we have to initialize parameters for batch_size, tensor not matches with batch size cannot be trained
                self.define_extras(batch_size)
            self.target_onehot.data.zero_()        
            self.target_onehot.scatter_(1, target_, 1.)
            
            
            #computing loss
            loss, output,C = self.cal_loss(data, self.target_onehot,mask_input=False)
            loss = loss+C
            l1_loss = torch.tensor(0.).to(self.args.device)
            for fc in self.module_list:
                for w in fc.weight:
                    l1_loss += torch.norm(w,p=1)

            loss += l1_weight_tree*l1_loss

            #fixing leaves
            if fix_leaves:
                for param in self.leaf_params:
                    param.requires_grad = False
            else: 
                for param in self.leaf_params:
                    param.requires_grad = True

            #optimisation step
            self.optimiser.zero_grad()
            loss.backward()
            self.optimiser.step()
            pred = output.data.max(1)[1] # get the index of the max log-probability
            correct += pred.eq(target.data.view(-1)).cpu().sum() #added .view(-1)
            accuracy = 100. * correct / len(data)
            
            #stats
            num_data_points_processed+= len(data)
            if print_progress:
                if batch_idx % self.args.log_interval == 0:
                    print('Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}, Accuracy: {}/{} ({:.4f}%)'.format(
                        epoch, num_data_points_processed, len(train_loader.dataset),
                        100. * num_data_points_processed / len(train_loader.dataset), loss.data.item(), #changed loss.data[0] to loss.data.item()
                        correct, len(data),
                        accuracy))
                        
        if return_stats:
            return {'loss':loss, 'acc':accuracy, 'z_samples':torch.stack(z_samples)}
    
    def train_irm(self,envs,epoch,print_progress=True,return_stats=False,
                  penalty_weight=100,penalty_anneal_iters=50,l1_weight_feat=10,
                  l1_weight_tree=10,phi_clip_val=None,grad_clip_val=None,fix_leaves=False):
        """
        We expect envs to be a list of data loaders, each one corresponding to a different environment.
        One training loop involves taking the first batch from each environment (dataloader), computing losses, updating 
        our parmaeters and then moving on to the next set of batches until we exhaust the batches.

        We assume that each environment has the same number of batches.
        """
        self.train()
        self.define_extras(self.args.batch_size)
        NUM_BATCHES = min([len(e) for e in envs])
        num_envs = len(envs)
        start_time = time.time()

        batch_loss = []
        Z = []
        for batch_idx in range(1,NUM_BATCHES+1):
            self.mask.sample_()
            #Z.append(self.mask.z) 
            batch_data = []
            batch_target = []
            penalty = torch.tensor(0.).to(self.args.device)
            for e in envs:
                data,target = next(iter(e))
                batch_data.append(data)
                batch_target.append(target)
                if epoch > penalty_anneal_iters:
                    target_ = target.view(-1,1).to(self.args.device)
                    data = data.to(self.args.device)
                    batch_size = target_.size()[0]
                    target_onehot = torch.FloatTensor(batch_size, self.args.output_dim)
                    target_onehot = Variable(target_onehot).to(self.args.device)
                    target_onehot.data.zero_()
                    target_onehot.scatter_(1,target_,1.)
                    data = self.mask(self.mask(data))
                    penalty += new_tree_penalty(self,data,target)
                    

            data = torch.cat(batch_data).to(self.args.device)
            target = torch.cat(batch_target).to(self.args.device)
            target = Variable(target)
            target_ = target.view(-1,1)
            batch_size = target_.size()[0]
            data = data.view(batch_size,-1)
            data = Variable(data)
            if not batch_size == self.args.batch_size:
                self.define_extras(batch_size)
            self.target_onehot.data.zero_()            
            self.target_onehot.scatter_(1, target_, 1.)

            train_loss,output,C = self.cal_loss(data,self.target_onehot)
            avg_penalty = penalty_weight*penalty/(num_envs)
            batch_loss.append(train_loss+avg_penalty)

            train_loss+= C            
            #featuriser regularisation
            l1_loss_feat = torch.tensor(0.).to(self.args.device)
            for module in self.mask.layers:
                try: 
                    module.weight
                except: 
                    continue
                for w in module.weight:
                    l1_loss_feat += torch.norm(w,p=1)

            #regularisation for soft tree weights
            l1_loss_tree = torch.tensor(0.).to(self.args.device)
            for fc in self.module_list:
                node_weight_norm = torch.tensor(0.).to(self.args.device)
                for w in fc.weight:
                    node_weight_norm += torch.norm(w,p=1)

                l1_loss_tree += node_weight_norm**2

            

            loss = train_loss + avg_penalty + l1_weight_feat*l1_loss_feat + l1_weight_tree*l1_loss_tree
            
            #fixing leaves
            if fix_leaves:
                for param in self.leaf_params:
                    param.requires_grad = False
            else: 
                for param in self.leaf_params:
                    param.requires_grad = True

            #optimisation step
            self.optimizer.zero_grad()
            try:
                loss.backward()
            except:
                import pdb;pdb.set_trace()
            if grad_clip_val is not None:
                nn.utils.clip_grad_norm_(self.param_list,grad_clip_val)
            self.optimizer.step()
            grad_norm = 0.
            with torch.no_grad():
                grad_norm += nn.utils.clip_grad_norm_(self.param_list,float('inf'),norm_type=2)
                if phi_clip_val!=None:
                    self.mask.weight.data.clamp_(0,phi_clip_val)

            pred = output.data.max(1)[1].to(self.args.device) # get the index of the max log-probability
            correct = (pred==target.data.view(-1)).cpu().sum()
            accuracy = 100. * correct / batch_size
            
            
            if print_progress:
                if batch_idx % self.args.log_interval == 0:
                    end_time = time.time()
                    num_data_processed = batch_idx*batch_size #batch_idx*num_envs*batch_size
                    total_data = batch_size*NUM_BATCHES #num_envs*batch_size*NUM_BATCHES
                    #formatted_accuracy = "%, ".join(list(map(lambda acc: f"{acc.item():.2f}",accuracy)))
                    print(f"""Train Epoch: {epoch} [{num_data_processed}/{total_data} ({100.*batch_idx/NUM_BATCHES:.0f}%)]\t Train Loss: {train_loss.data.item():.4f}, Avg Penalty: {avg_penalty.data.item():.4f}, L1 Feat Loss: {(l1_weight_feat*l1_loss_feat).data.item():.2f}, L1 Tree Loss: {(l1_weight_tree*l1_loss_tree).data.item():.2f}, Accuracy: {correct.sum().item()}/{batch_size} ({100.*correct.sum().item()/(batch_size):.2f})% Time Elapsed:{end_time-start_time:.2f}s, Grad Norm: {grad_norm:.2f}""")
                    start_time = time.time()
        
        #updating phi
        """Z = torch.stack(Z)
        batch_loss = torch.stack(batch_loss)
        grad = []
        for ft in range(num_feats):
            one_indices = torch.where(Z[:,ft]==1)[0]
            zero_indices = torch.where(Z[:,ft]==0)[0]
            if one_indices.numel() and zero_indices.numel():
                grad.append(torch.mean(batch_loss[one_indices])-torch.mean(batch_loss[zero_indices]))
            else:
                grad.append(torch.tensor(0.))
        grad = torch.stack(grad)
        import pdb;pdb.set_trace()
        self.mask.phi.grad.data.clamp_(grad,grad)
        self.phi_optimizer.step()"""

        if return_stats:
            return {'loss':np.mean(batch_loss), 'acc':accuracy}
        end_time = time.time()

    def compute_penalty(self,envs,fix_at_one=None,fix_at_zero=None):
        penalty_list = [] #per batch
        z_samples = [] #per batch

        num_batches = [len(e) for e in envs]
        batch_count = [0 for e in envs]
        for batch_id in range(max(num_batches)):
            penalty = torch.tensor(0.).to(self.args.device)
            max_penalty = penalty.clone()
            num_envs = 0

            self.mask.sample_(fix_at_one=fix_at_one,fix_at_zero=fix_at_zero)
            z_samples.append(self.mask.z.clone())
            for idx,e in enumerate(envs):
                if batch_count[idx] >= num_batches[idx]:
                    continue
                batch_count[idx]+=1
                num_envs+=1

                data,target = next(iter(e))
                target_ = target.view(-1,1).to(self.args.device)
                data = data.to(self.args.device)
                batch_size = target_.size()[0]
                target_onehot = torch.FloatTensor(batch_size, self.args.output_dim)
                target_onehot = Variable(target_onehot).to(self.args.device)
                target_onehot.data.zero_()
                target_onehot.scatter_(1,target_,1.)
                data = self.mask(data)

                new_penalty = new_tree_penalty(self,data,target)
                penalty += new_penalty
                if new_penalty > max_penalty:
                    max_penalty = new_penalty.clone()
            print(f"Mask Sample: {[int(i) for i in z_samples[batch_id]]} \t Average Penalty: {penalty/num_envs:.4f} \t Max Penalty: {max_penalty:.4f}")
            penalty_list.append(penalty/num_envs)
        return torch.stack(z_samples),torch.stack(penalty_list)
    
    def train_new(self,train_loader,envs,epoch,l1_weight_tree,penalty_scheduler=50,penalty_weight=10,penalty_stop=100,mask_lr=1.,fix_leaves=False):
        m = self.args.in_features #may cause issues when working with images
        idx = int(np.floor((epoch-1)/(2*penalty_scheduler)))%m
        if epoch > penalty_stop:
            self.mask.best_sample_()
            self.train_erm(train_loader=train_loader,epoch=epoch,l1_weight_tree=l1_weight_tree,mask_input=True,fix_leaves=fix_leaves)
        else:        
            if epoch%(2*m*penalty_scheduler) == 1:
                self.penalty_fixed_ones = []
                self.penalty_fixed_zeros = []

            if epoch%(2*penalty_scheduler) < penalty_scheduler and epoch%(2*penalty_scheduler) > 0:
                self.mask.best_sample_(fix_at_one=idx)
                self.train_erm(train_loader=train_loader,epoch=epoch,l1_weight_tree=l1_weight_tree,mask_input=True,fix_leaves=fix_leaves)

            elif epoch%(2*penalty_scheduler) == penalty_scheduler:
                z_samples,penalty_list = self.compute_penalty(envs,fix_at_one=idx)
                self.penalty_fixed_ones.append(torch.min(penalty_list).detach()) #mean or min? over batch averages

            elif epoch%(2*penalty_scheduler) > penalty_scheduler:
                self.mask.best_sample_(fix_at_zero=idx)
                self.train_erm(train_loader=train_loader,epoch=epoch,l1_weight_tree=l1_weight_tree,mask_input=True,fix_leaves=fix_leaves)

            if epoch%(2*penalty_scheduler) == 0 and epoch > 1:
                z_sample,penalty_list = self.compute_penalty(envs,fix_at_zero=idx)
                self.penalty_fixed_zeros.append(torch.min(penalty_list).detach()) #mean or min? over batch averages
            
            if epoch%(2*m*penalty_scheduler) == 0 and epoch >= 2*m:
                penalty_fixed_ones = torch.stack(self.penalty_fixed_ones)
                penalty_fixed_zeros = torch.stack(self.penalty_fixed_zeros)
                self.mask.weight.requires_grad_()
                _ = self.mask.sample_()
                aux_loss = torch.dot(self.mask.phi,penalty_fixed_ones) + torch.dot(1-self.mask.phi,penalty_fixed_zeros)
                aux_loss *= penalty_weight
                self.optimiser_mask.zero_grad()
                aux_loss.backward()
                self.optimiser_mask.step()
                grad = self.mask.weight.grad
                _ = self.mask.sample_()
                self.mask.best_sample_()
                print(f"Phi: {[i.item() for i in self.mask.phi]} \t Best Sample: {[int(i) for i in self.mask.z]} \t Gradient: {[g.item() for g in grad]}")
    

        ##########################################
        """if epoch < penalty_anneal_iters:
            self.train_erm(train_loader=train_loader,epoch=epoch,l1_weight_tree=l1_weight_tree)
            else:
                self.train_erm(train_loader=train_loader,epoch=epoch,l1_weight_tree=l1_weight_tree,mask_input=True)
                #self.train_irm(envs=envs,epoch=epoch,penalty_weight=penalty_weight,l1_weight_tree=l1_weight_tree)
                self.mask.weight.data = self.mask.weight.data.detach()
                print(f"=========== MASK UPDATE ===========")
                
                grad_list = [] #per batch
                penalty_list = [] #per batch
                z_samples = [] #per batch

                num_batches = [len(e) for e in envs]
                batch_count = [0 for e in envs]
                for batch_id in range(max(num_batches)):
                    penalty = torch.tensor(0.).to(self.args.device)
                    max_penalty = penalty.clone()
                    num_envs = 0
                    self.mask.sample_()
                    z_samples.append(self.mask.z.clone())
                    for idx,e in enumerate(envs):
                        if batch_count[idx] >= num_batches[idx]:
                            continue
                        batch_count[idx]+=1
                        num_envs+=1

                        data,target = next(iter(e))
                        target_ = target.view(-1,1).to(self.args.device)
                        data = data.to(self.args.device)
                        batch_size = target_.size()[0]
                        target_onehot = torch.FloatTensor(batch_size, self.args.output_dim)
                        target_onehot = Variable(target_onehot).to(self.args.device)
                        target_onehot.data.zero_()
                        target_onehot.scatter_(1,target_,1.)
                        data = self.mask(data)

                        new_penalty = new_tree_penalty(self,data,target)
                        penalty += new_penalty
                        if new_penalty > max_penalty:
                            max_penalty = new_penalty.clone()
                    print(f"Mask Sample: {[int(i) for i in z_samples[batch_id]]} \t Average Penalty: {penalty/num_envs:.4f} \t Max Penalty: {max_penalty:.4f}")
                    penalty_list.append(penalty/num_envs)
                    #penalty_list.append(max_penalty)

                penalty_ = torch.stack(penalty_list)
                z_samples = torch.stack(z_samples)
                for ft in range(self.args.in_features):
                    one_indices = torch.where(z_samples[:,ft]==1)[0]
                    zero_indices = torch.where(z_samples[:,ft]==0)[0]
                    if one_indices.numel() and zero_indices.numel():
                        grad_list.append(torch.min(penalty_[one_indices])-torch.min(penalty_[zero_indices]))
                    else:
                        grad_list.append(torch.tensor(0.).to(self.args.device))
                grad = torch.stack(grad_list).to(self.args.device)
                self.mask.best_sample_()
                print(f"Best Sample: {[int(i) for i in self.mask.z]} \t Gradient: {[g.item() for g in grad]}")
                self.mask.weight -= (mask_lr*grad)"""
    

    def test_(self, test_loader,print_result=True,return_stats=False,mask_input=True):
        self.eval()
        self.define_extras(self.args.batch_size)
        test_loss = 0.
        correct = 0
        for data, target in test_loader:
            data, target = data.to(self.args.device), target.to(self.args.device)
            target = Variable(target)
            target_ = target.view(-1,1)
            batch_size = target_.size()[0]
            data = data.view(batch_size,-1)
            ##convert int target to one-hot vector
            data = Variable(data)
            if not batch_size == self.args.batch_size: #because we have to initialize parameters for batch_size, tensor not matches with batch size cannot be trained
                self.define_extras(batch_size)
            self.target_onehot.data.zero_()            
            self.target_onehot.scatter_(1, target_, 1.)
            loss, output,C = self.cal_loss(data, self.target_onehot,mask_input)
            test_loss+= loss
            pred = output.data.max(1)[1] # get the index of the max log-probability
            correct += pred.eq(target.data.view(-1)).cpu().sum()
        accuracy = 100. * correct / len(test_loader.dataset)
        if print_result:
            print('\nTest set: Accuracy: {}/{} ({:.4f}%)\n'.format(
            correct, len(test_loader.dataset),
            accuracy))

        if return_stats:
            return {'loss':test_loss/len(test_loader),'acc':accuracy}

    def save_best(self, path):
        try:
            os.makedirs('./result')
        except:
            print('directory ./result already exists')

        with open(os.path.join(path, 'best_model.pkl'), 'wb') as output_file:
            pickle.dump(self, output_file)

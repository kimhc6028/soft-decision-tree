import torch.nn as nn
import torch

class MinMaxNormalisation(nn.Module):
    def __init__(self, feature_range=(0, 1)):
        super(MinMaxNormalisation, self).__init__()
        self.min_val = None
        self.max_val = None
        self.is_active = False
        self.feature_range = feature_range
    
    def set_vals(self,min_val,max_val):
        self.min_val = min_val
        self.max_val = max_val
        if min_val != None and max_val != None:
            self.is_active = True

    def deactivate(self):
        self.is_active = False

    def forward(self, x):
        if not self.is_active:
            return x
        
        degenerate = (self.min_val==self.max_val).float() #1 iff min_val=max_val else 0
        normalised_x = (x - self.min_val) / ((self.max_val - self.min_val)+degenerate) #no division by 0
        normalised_x = normalised_x * (self.feature_range[1] - self.feature_range[0]) + self.feature_range[0]
        return normalised_x

class BernoulliSampleStraightThrough(torch.autograd.Function):
    @staticmethod
    def forward(ctx,phi):
        z = torch.bernoulli(phi)
        ctx.save_for_backward(z)
        return z.float()
    @staticmethod
    def backward(ctx,grad_output):
        grad_phi = grad_output.clone()
        return grad_phi


class FeatureMask(nn.Module):
    """
    selects the features of an input vector x according to Bernoulli
    distributions with parameters given by phi (x and phi have the 
    same length). phi is computed as a sigmoid funciton of some
    weights w, to ensure that its entries are all within [0,1]
    """
    def __init__(self,input_dim,init_weight=None,random_seed=None,temp=1.,device='cpu'):
        super(FeatureMask,self).__init__()
        self.device = device
        if random_seed!=None:
            torch.manual_seed(random_seed)
        self.input_dim = input_dim
        if init_weight==None:
            #self.weight = nn.Parameter(2*torch.rand(input_dim)-1.).to(device) #U[-1,1]
            self.weight = torch.full((input_dim,),0.01).to(device)
        else:
            try:
                assert init_weight.shape[0]==input_dim
                self.weight = nn.Parameter(init_weight)
            except:
                raise Exception(f"Expected init_weight to be None or else a 1D tensor of size ({input_dim,}) since input_dim={input_dim}")
        self.layers = [self]
        self.temp = temp
        self.best_sample_()

    def forward(self,x):        
        return self.z*x #previously nn.ReLU()(self.weight*x). Do we now need ReLU? It's effect is to discount out of distribution samples i.e. features with  negative values

    def sample_(self,fix_at_one=None,fix_at_zero=None):
        self.phi = torch.sigmoid(self.temp*self.weight)
        self.z = BernoulliSampleStraightThrough.apply(self.phi).to(self.device)
        if fix_at_zero != None:
            self.z[fix_at_zero] = 0.
        if fix_at_one != None:
            self.z[fix_at_one] = 1.
        
    
    def best_sample_(self,fix_at_zero=None,fix_at_one=None):
        self.z = (self.weight>=0.).float().to(self.device)
        if fix_at_zero != None:
            self.z[fix_at_zero] = 0.
        if fix_at_one != None:
            self.z[fix_at_one] = 1.
    
class MLPFeaturiser(nn.Module):
    def __init__(self,input_dim,output_dim,hidden_dims,init_layers=None):
        super(MLPFeaturiser,self).__init__()
        self.input_dim = input_dim
        if init_layers!=None:
            self.layers = init_layers
        else:
            self.layers = nn.ModuleList()
            self.layers.append(nn.Linear(input_dim,hidden_dims[0]))
            self.layers.append(nn.ReLU())
            try:
                assert len(hidden_dims)==len(hidden_dims)
                for i in range(1,len(hidden_dims)-1):
                    self.layers.append(nn.Linear(hidden_dims[i],hidden_dims[i+1]))
                    self.layers.append(nn.ReLU())
                self.layers.append(nn.Linear(hidden_dims[-1],output_dim))
                self.layers.append(nn.ReLU()) #latent representation is non-negative
            except:
                try: 
                    assert type(hidden_dims)==int
                    self.layers.append(nn.Linear(hidden_dims,output_dim))
                except:
                    raise Exception(f"Expected hidden_dims to be a list of integer dimensions or else a single integer. Instead got type {type(hidden_dims)}")
            
        self.minmax_norm =MinMaxNormalisation()

    def forward(self,x,minmax_norm=True):
        x = x.view(-1,self.input_dim)
        for layer in self.layers:
            x = layer(x)
        if minmax_norm:
            x = self.minmax_norm(x)
        
        return x
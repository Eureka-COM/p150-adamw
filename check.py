"""AdamW with fixed external gradients, CPU torch.optim vs TT-XLA and restart."""
import os
import torch
import torch_xla
import torch_xla.runtime as xr

assert os.environ.get('TT_METAL_SIMULATOR')
xr.set_device_type('TT')
device = torch_xla.device()
assert xr.device_type() == 'TT'
torch.manual_seed(150)
initial = torch.randn(32,64)
grads = list(torch.randn(4,32,64))
lr, decay, eps = 0.01, 0.05, 1e-6
b1,b2 = 0.9,0.99


class Step(torch.nn.Module):
    def forward(self, w, m, v, g, c1, c2):
        m = b1*m + (1-b1)*g
        v = b2*v + (1-b2)*g*g
        w = (1-lr*decay)*w - lr*(m/c1)/(torch.sqrt(v/c2)+eps)
        return w,m,v


step = Step().to(device)
step.compile(backend='tt',fullgraph=True)
param = torch.nn.Parameter(initial.clone())
opt = torch.optim.AdamW([param],lr=lr,betas=(b1,b2),eps=eps,weight_decay=decay,foreach=False)
state = [t.to(device) for t in (initial,torch.zeros_like(initial),torch.zeros_like(initial))]


def update(state, i):
    return step(*state,grads[i-1].to(device),torch.tensor([1-b1**i],device=device),
                torch.tensor([1-b2**i],device=device))


for i,g in enumerate(grads,1):
    param.grad = g
    opt.step()
    state = update(state,i)
    ref = opt.state[param]
    for name, got, gold in zip(('w','m','v'),state,(param.detach(),ref['exp_avg'],ref['exp_avg_sq'])):
        err = ((got.cpu()-gold).norm()/gold.norm()).item()
        print(i,name,err)
        assert err <= 0.02
    if i == 2:
        checkpoint = i,[t.cpu().clone() for t in state]
i, tensors = checkpoint
resumed = [t.to(device) for t in tensors]
for j in range(i+1,len(grads)+1):
    resumed = update(resumed,j)
for a,b in zip(resumed,state):
    torch.testing.assert_close(a.cpu(),b.cpu(),rtol=0,atol=0)
print('PASS 12 + 3 restart')

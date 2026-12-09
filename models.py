import torch
from torch import nn
from torch.nn import functional as F

def block(a,b):
    return nn.Sequential(nn.Conv2d(a,b,3,padding=1,bias=False),nn.BatchNorm2d(b),nn.ReLU(),nn.Conv2d(b,b,3,padding=1,bias=False),nn.BatchNorm2d(b),nn.ReLU())
    
class UNet(nn.Module):
    def __init__(self):
        super().__init__(); widths=[32,64,128,256]
        self.enc=nn.ModuleList([block(a,b) for a,b in zip([1]+widths[:-1],widths)])
        self.mid=block(256,512)
        self.up=nn.ModuleList([nn.ConvTranspose2d(a,b,2,2) for a,b in zip([512,256,128,64],widths[::-1])])
        self.dec=nn.ModuleList([block(2*b,b) for b in widths[::-1]])
        self.head=nn.Conv2d(32,1,1)
    def forward(self,x):
        skips=[]
        for layer in self.enc:
            x=layer(x); skips.append(x); x=F.max_pool2d(x,2)
        x=self.mid(x)
        for up,dec,s in zip(self.up,self.dec,skips[::-1]): x=dec(torch.cat([up(x),s],1))
        return self.head(x)

"""Joint wave field action policy and action-conditioned latent dynamics."""
import torch
from torch import nn
import torch.nn.functional as F
from axiom.model import Grounding,FieldBlock,ResidualVision
from axiom.kinematics import CUP_DROP
from axiom.workspace import CAMERA_X,CAMERA_Z,TABLE_Z,APERTURE_TO_FOCAL
from .data import H


def unproject(g):
    top=TABLE_Z+.038+.010*g[:,2]
    span=(CAMERA_Z-top)*APERTURE_TO_FOCAL*.5
    return torch.stack((CAMERA_X+g[:,0]*span,-g[:,1]*span,top+CUP_DROP),1)


def geometry(target,pose,home,previous,suction,t):
    d=(target-pose[:,:3])*1000
    length=d[:,:2].norm(dim=1,keepdim=True)
    travel=(home[:,:3]-target-target.new_tensor([0.,0.,.0615])).norm(dim=1)
    phase=((t-torch.ceil(travel/.009))/10).clamp(-2,3)
    return torch.cat((torch.asinh(d/10),d[:,:2]/length.clamp_min(3),length.log1p(),
                      suction[:,None],torch.asinh(previous[:,:3]*200),phase[:,None]),1)


class WAM(nn.Module):
    def __init__(self,vocab):
        super().__init__()
        w=256
        self.ground=Grounding(vocab)
        self.words=nn.Embedding(vocab,64,padding_idx=0)
        self.text=nn.GRU(64,128,batch_first=True)
        self.condition=nn.Linear(128,w)
        self.vision=nn.Sequential(nn.Conv2d(4,48,5,2,2),nn.SiLU(),nn.Conv2d(48,96,3,2,1),
                                  ResidualVision(96),nn.Conv2d(96,w,3,2,1))
        self.blocks=nn.ModuleList(FieldBlock(w,8,3,"wave") for _ in range(7))
        self.norm=nn.GroupNorm(8,w)
        self.spatial=nn.Conv2d(w,1,1)
        self.height=nn.Sequential(nn.Linear(w+1,128),nn.SiLU(),nn.Linear(128,1))
        self.context=nn.Linear(w,12)
        self.proprio=nn.Sequential(nn.Linear(11,64),nn.SiLU(),nn.Linear(64,12))
        self.actor=nn.Sequential(nn.Linear(11+12+12,192),nn.SiLU(),nn.Linear(192,192),
                                 nn.SiLU(),nn.Linear(192,192),nn.SiLU(),nn.Linear(192,H*5))
        self.observer=nn.Sequential(nn.Linear(192+11+w,384),nn.SiLU(),nn.Linear(384,256),nn.LayerNorm(256))
        self.transition=nn.GRU(5,256,batch_first=True)
        self.project=nn.Sequential(nn.Linear(256,384),nn.SiLU(),nn.Linear(384,256))
        self.gain=nn.Parameter(torch.full((4,),.5))
        self.decode=nn.Linear(256,192+4+2)
        self.recover=nn.Sequential(nn.Linear(256,96),nn.SiLU(),nn.Linear(96,5))
        yy,xx=torch.meshgrid(*([torch.arange(96)/47.5-1]*2),indexing="ij")
        self.register_buffer("grid",torch.stack((xx,yy))[None])
        self.register_buffer("units",torch.tensor([.01,.01,.01,.05,1.]))
        self.local=False

    def perceive(self,image,text):
        rgb=image.float()/255
        seq,_=self.text(self.words(text))
        lang=self.condition(seq[torch.arange(len(text),device=text.device),text.ne(0).sum(1)-1])
        logits=self.ground(rgb,text)
        mask=logits.float().sigmoid().square()
        field=self.vision(torch.cat((rgb,mask),1))
        for block in self.blocks:
            field=block(field,lang)
        field=self.norm(field)
        # Learn spatial weighting within the text-conditioned foreground.
        weight=F.interpolate(self.spatial(field).float(),size=(96,96),mode="bilinear",align_corners=False)
        mass=weight.clamp(-3,3).exp()*mask.square()
        if self.local:
            # Center the estimate on the strongest contiguous text match. A small
            # distant patch can otherwise shift the global centroid off the cup.
            peak=F.avg_pool2d(mask,7,1,3).flatten(1).argmax(1)
            center=self.grid[0].flatten(1).T[peak]
            keep=(self.grid-center[:,:,None,None]).square().sum(1,keepdim=True)<.245**2
            mass=mass*keep
            mask=mask*keep
            logits=logits.masked_fill(~keep,-20.)
        density=mass/mass.sum((2,3),keepdim=True).clamp_min(1e-7)
        xy=(density*self.grid).sum((2,3))
        pooled=(field*F.avg_pool2d(density,8)*64).sum((2,3))
        extent=mask.sum((2,3)).clamp_min(1).sqrt()/10
        z=self.height(torch.cat((pooled,extent),1)).float().tanh()*1.2
        if hasattr(self,"height_reference"):
            z=self.height_reference.perceive(image,text)[0][:,2:]
        return torch.cat((xy,z),1),pooled,logits

    def act(self,feature,geometry,state):
        inputs=torch.cat((geometry,self.context(feature).tanh(),self.proprio(state)),1)
        return self.actor(inputs).float().view(-1,H,5)

    def imagine(self,feature,state,visual,actions):
        latent=self.observer(torch.cat((feature,state,visual),1)).float()
        seq,_=self.transition(actions.float(),latent[None].contiguous())
        raw=self.decode(seq).float()
        motion=(actions[:,:,:4]*self.gain+raw[:,:,:4]).cumsum(1)
        return torch.cat((motion,raw[:,:,4:]),2),self.recover(latent).float(),self.project(seq).float()

    def forward(self,b,teacher=0.):
        g,feat,mask=self.perceive(b["initial"],b["text"])
        o=b["owner"]
        ref=torch.where(b["real"][:,None],g,b["goal"])
        target=unproject(g.lerp(ref,teacher))[o]
        state=b["states"][:,0]
        geom=geometry(target,b["poses"][:,0],b["home"][o],b["previous"][:,0],state[:,10],b["t"])
        a=self.act(feat[o],geom,state)
        w,r,pred=self.imagine(feat[o],state,b["visual"][:,0],b["actions"][:,:H]/self.units)
        truth=self.observer(torch.cat((feat[o,None].expand(-1,H,-1),b["states"][:,1:],b["visual"][:,1:]),2))
        return g,mask,a,w,r,pred,truth.float()

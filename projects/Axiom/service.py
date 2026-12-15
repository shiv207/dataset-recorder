"""Observation-only WAM policy worker. No hardware or Isaac imports."""
import argparse,base64,json,sys,time
import cv2
import numpy as np
import torch
from axiom.data import encode,state_vector
from axiom.kinematics import CUP_DROP
from .model import WAM,geometry,unproject


class Policy:
    def __init__(self,path,device="cuda"):
        self.device=device
        state=torch.load(path,map_location="cpu",weights_only=True)
        self.vocab=state["vocab"]
        self.seeds=state["seen_simulation_seeds"]
        self.baseline=state["config"]["baseline"]
        self.net=WAM(len(self.vocab)+2)
        self.net.local=state.get("local",False)
        self.net.load_state_dict(state["model"])
        if "original_readout" in state:
            import copy
            reference=copy.deepcopy(self.net)
            reference.load_state_dict(state["original_readout"],strict=False)
            self.net.height_reference=reference
        self.net.to(device).eval()

    @torch.inference_mode()
    def step(self,rgb,pose,joints,instruction,suction,previous=None):
        def tensor(x):
            return torch.as_tensor(np.asarray(x),device=self.device).float()[None]
        m=self.net
        frame=cv2.resize(rgb,(96,96),interpolation=cv2.INTER_AREA)
        if previous is None:
            self.home=tensor(pose)
            self.tick=0
            self.retry=0
            self.retreat=0
            self.on_ticks=0
            self.expected=None
            self.stalls=0
            self.start_gap=0.
            text=torch.tensor(encode(instruction,self.vocab),device=self.device)[None]
            g,self.feature,_=m.perceive(tensor(frame.transpose(2,0,1)),text)
            self.target=unproject(g)
        previous=previous if previous is not None else [0.]*5
        state=tensor(state_vector(pose,joints,suction,previous)[:11])
        geom=geometry(self.target,tensor(pose),self.home,tensor(previous),state[:,10],tensor(self.tick))
        act=m.act(self.feature,geom,state)
        tool=act[0,:,4].sigmoid()
        motion=act[0,:,:4]*m.units[:4]
        # Same position servo for WAM and imitation-only comparison. The network
        # estimates the target from RGB and provides the feed-forward action.
        error=self.target[0]-tensor(pose[:3])[0]
        lateral=error[:2]
        distance=lateral.norm()
        blend=torch.clamp((.065-distance)/.05,0.,1.)
        scaled=lateral*(.012/distance.clamp_min(.012))
        motion[0,:2]=motion[0,:2].lerp(scaled,blend)
        if not suction:
            # Do not descend into an object while still translating over the table.
            floor=error[2]+.002+torch.clamp((distance-.005)*1.7,0.,.04)
            motion[0,2]=torch.maximum(motion[0,2],floor.clamp(max=.008))
            if distance>.005:
                tool[0]=0
        self.on_ticks=self.on_ticks+1 if suction else 0
        if self.on_ticks:
            motion[0,2].clamp_(max=.009)
            if self.on_ticks<=2:
                motion[0,2]=(error[2]+.003).clamp(-.004,.004)
            if m.local:
                # Keep the cup from pressing down after closure. Ramp upward
                # steps gradually to avoid a jump from contact into free motion.
                if self.on_ticks<=2:
                    motion[0,2]=(error[2]+.004).clamp(.003,.005)
                else:
                    motion[0,2].clamp_(max=min(.008,.005+.00025*(self.on_ticks-3)))
        act[0,0,:4]=motion[0]/m.units[:4]
        outcome={}
        if not self.baseline:
            visual=tensor(frame.reshape(8,12,8,12,3).mean((1,3)).reshape(-1)/255)
            candidate=torch.cat((act[:,:,:4],(tool>.5).float()[None,:,None]),2)
            w,r,_=m.imagine(self.feature,state,visual,candidate)
            outcome=dict(feasibility=w[0,:,196].sigmoid().tolist(),
                         attachment=w[0,:,197].sigmoid().tolist(),
                         future_delta=(w[0,:,:4]*m.units[:4]).tolist())
            # Compare measured progress against the preceding world forecast.
            gap=-float(error[2])
            stalled=(self.expected is not None and pose[2]-self.expected>.0015
                     and .010<gap<.025 and float(distance)<.006)
            self.stalls=self.stalls+1 if stalled else 0
            self.expected=pose[2]+outcome["future_delta"][0][2]
            if self.on_ticks==1:
                self.start_gap=gap
            too_high=m.local and self.start_gap>.009 and gap>.009
            if self.retreat:
                motion[0]=r[0,:4]*m.units[:4]
                tool[0]=0
                self.retreat-=1
                if not self.retreat:
                    self.home=tensor(pose)
                    self.tick=-1
            elif not self.retry and ((self.on_ticks==2 and (too_high or (gap>.011 and self.stalls>=1)))
                                     or (self.tick>=68 and gap<.020)):
                self.retry=1
                self.retreat=9
        self.tick+=1
        target=self.target[0].tolist()
        target[2]-=CUP_DROP
        return dict(remembered_target=target,adaptation=None,motion=motion.tolist(),
                    suction=tool.tolist(),retry=self.retry,**outcome)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--checkpoint",required=True)
    parser.add_argument("--device",default="cuda")
    args=parser.parse_args()
    torch.set_num_threads(2)
    policy=Policy(args.checkpoint,args.device)
    print(json.dumps(dict(ready=True,remember_target=True,seen_simulation_seeds=policy.seeds)),flush=True)
    for line in sys.stdin:
        req=json.loads(line)
        image=np.frombuffer(base64.b64decode(req.pop("rgb")),np.uint8).reshape(req.pop("shape"))
        start=time.perf_counter()
        result=policy.step(image,**req)
        result["inference_ms"]=(time.perf_counter()-start)*1000
        result["peak_mib"]=torch.cuda.max_memory_allocated()//2**20
        print(json.dumps(result,allow_nan=False),flush=True)

"""Collect three-object perceptual supervision without moving the arm."""
from axiom.isaac import ROOT,launch
from axiom.mesh_run import ASSET
from axiom.domains import sample,camera_effects
from axiom.generate import sample_home
from axiom.calibration import rectify
import numpy as np
import traceback

def collect(app):
    from axiom.simulation import Tabletop,SceneSpec
    sim=Tabletop(app,ASSET,256,camera_markers=True,object_count=3)
    for i,(domain,n) in enumerate([("train",120),("validation",30),("dim",40),("test",40),("workshop",40)]):
        folder=ROOT/"projects/Axiom/episodes/shift"/domain
        folder.mkdir(parents=True,exist_ok=True)
        for seed in range(8300000+i*1000,8300000+i*1000+n):
            path=folder/f"{seed}.npz"
            if path.exists():
                continue
            spec,sim.environment=sample(SceneSpec.sample(seed,3),seed,domain)
            sim.reset(spec,home=sample_home(seed))
            raw=camera_effects(sim.rgb(),sim.environment,seed)
            try:
                rgb=rectify(raw,faint=True)
            except ValueError:
                rgb=np.empty(0)
            blocks=[spec,*spec.distractors]
            np.savez_compressed(path,raw=raw,rgb=rgb,colors=[b.color for b in blocks],
                targets=[[*body.get_world_poses()[0].numpy()[0,:2],b.size] for body,b in zip(sim.block_bodies,blocks)])
            if seed%10==0:
                print(domain,seed,flush=True)

if __name__=="__main__":
    app=launch(256,render=True)
    try:
        collect(app)
    except Exception:
        traceback.print_exc()
        app.close(exit_code=1)
        raise
    app.close()

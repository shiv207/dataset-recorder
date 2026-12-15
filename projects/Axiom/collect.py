"""Collect Isaac corrective demonstrations with a failed seal and one retry."""
import argparse,traceback
from axiom.isaac import launch,ROOT
from axiom.mesh_run import ASSET
from axiom.generate import record_episode,sample_home

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--no-ros-env",action="store_true")
    parser.add_argument("--round",type=int,default=0)
    parser.add_argument("--count",type=int,default=12)
    args=parser.parse_args()
    root=ROOT/"projects"/"Axiom"/"episodes"/f"retry-{args.round}"
    root.mkdir(parents=True,exist_ok=True)
    app=launch(256,render=True)
    try:
        from axiom.simulation import Tabletop,SceneSpec
        sim=Tabletop(app,ASSET,256,object_count=2)
        for i in range(args.count):
            seed=6500000+args.round*10000+i
            if (root/f"sim-{seed}").exists():
                continue
            record_episode(sim,SceneSpec.sample(seed,2),root,seed,256,sample_home(seed),
                           retry_demo="offset" if args.round else True)
    except BaseException:
        traceback.print_exc()
        app.close(exit_code=1)
        raise
    app.close()

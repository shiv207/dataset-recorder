"""Isaac-only paired stacking tests. Policy receives RGB, text and robot state."""
import argparse,json,math,subprocess,os,traceback
from axiom.isaac import ROOT,CACHE,launch
from axiom.mesh_run import ASSET
from axiom.evaluate import predict,bounded_target
from axiom.generate import sample_home
from axiom.calibration import rectify
from axiom.kinematics import CUP_DROP
from axiom.workspace import TABLE_Z


def execute(sim,goals,film=None):
    if len(goals)!=2 or math.dist(goals[0][:2],goals[1][:2])<.045:
        return "ambiguous"
    a,b=goals
    grasp=a[2]+CUP_DROP+.0045
    place=b[2]+(a[2]-TABLE_Z)+CUP_DROP+.006
    high=max(grasp+.073,place+.035)
    prev=sim.observation()[0]
    for phase,goal,z,on,speed,hold in [
        ("above",a,high,False,.009,3),("descend",a,grasp,False,.006,5),
        ("seal",a,grasp,True,.004,5),("lift",a,high,True,.004,5),
        ("carry",b,high,True,.005,4),("lower",b,place,True,.003,5),
        ("release",b,place,False,.003,9),("clear",b,high,False,.005,12)]:
        target=(*goal[:2],z,0.)
        n=max(1,math.ceil(math.dist(prev[:3],target[:3])/speed))
        for i in range(1,n+hold):
            cmd=tuple(x+(y-x)*min(i/n,1.) for x,y in zip(prev,target))
            pose=sim.observation()[0]
            delta=[x-y for x,y in zip(cmd,pose)]
            try:
                guarded=bounded_target(pose,delta,TABLE_Z+CUP_DROP+.006)
            except ValueError:
                return "rejected"
            sim.command(guarded,on)
            sim.history.append(xyz(sim))
            if film is not None:
                from PIL import Image
                Image.fromarray(sim.rgb()).save(film/f"{len(sim.history):03d}.jpg",quality=94)
        prev=target
    return "finished"


def xyz(sim):
    return [body.get_world_poses()[0].numpy()[0].tolist() for body in sim.block_bodies]


def run(app,args):
    from axiom.simulation import Tabletop,SceneSpec
    out=ROOT/"projects/Axiom/runs"/(f"stack-{args.seed}-{args.layouts}"+("-three" if args.three else ""))
    if args.domain or args.shift:
        out=out.with_name(out.name+f"-{args.domain or 'plain'}-{'shift' if args.shift else 'original'}")
    out.mkdir(exist_ok=True)
    env=os.environ.copy()
    env.pop("PYTHONPATH",None)
    count=3 if args.three else 2
    sim=Tabletop(app,ASSET,256,camera_markers=True,object_count=count)
    worker=subprocess.Popen([CACHE/"train/Scripts/python.exe","-u","-m","projects.Axiom.stack","--serve"]+(["--shift"] if args.shift else []),
        cwd=ROOT,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
    try:
        ready=json.loads(worker.stdout.readline())
        results=[]
        for k in range(args.layouts):
            seed=args.seed+k
            assert seed not in ready["seeds"]
            spec=SceneSpec.sample(seed,count)
            if args.domain:
                from axiom.domains import sample,camera_effects
                spec,sim.environment=sample(spec,seed,args.domain)
            blocks=[spec,*spec.distractors]
            path=out/f"{seed}.json"
            if path.exists():
                saved=json.loads(path.read_bytes())
                assert saved["sha256"]==ready["sha256"]
                results+=saved["rows"]
                continue
            pair=[]
            orders=[(0,1),(1,0)]
            if args.three:
                orders.extend([(0,2),(2,0),(1,2),(2,1)])
            for j,(index,support) in enumerate(orders):
                sim.reset(spec,home=sample_home(seed))
                if j==0:
                    raw=sim.rgb()
                    try:
                        rgb=rectify(camera_effects(raw,sim.environment,seed) if args.domain else raw,faint=True)
                    except ValueError:
                        rgb=None
                    pose,joints=sim.observation()
                src,dst=blocks[index],blocks[support]
                instruction=("Stack the {0} block on the {1} cube","Use the {1} block as the base for the {0} cube",
                             "On top of the {1} cube put the {0} block","Place the {0} cube on top of the {1} block")[k%4].format(src.color,dst.color)
                if rgb is None:
                    pair.append(dict(seed=seed,instruction=instruction,correct=False,lifted=False,success=False,phase="calibration"))
                    continue
                pred=predict(worker,rgb,instruction=instruction,pose=pose,joints=joints)
                start=xyz(sim)
                sim.history=[]
                film=out/f"clip{j}" if args.film and k==0 and j<2 else None
                if film:
                    film.mkdir(exist_ok=True)
                phase=execute(sim,pred["goals"],film)
                end=xyz(sim)
                top,base=end[index],end[support]
                xy=math.dist(top[:2],base[:2])
                drift=max(math.dist(end[i],start[i]) for i in range(count) if i!=index)
                dz=abs(top[2]-base[2]-(src.size+dst.size)/2)
                held=sum(1 for h in sim.history if h[index][2]-start[index][2]>.049)
                stable=bool(sim.history) and all(math.dist(h[index],top)<.0015 for h in sim.history[-6:])
                success=phase=="finished" and stable and held>=3 and xy<.012 and drift<.008 and dz<.004 and not sim.gripper.get_gripped_objects()[0]
                row=dict(seed=seed,instruction=instruction,roles=pred["roles"],correct=pred["roles"]==[src.color,dst.color],
                         success=bool(success),phase=phase,lifted=held>=3,xy_mm=xy*1000,drift_mm=drift*1000,dz_mm=dz*1000,stable=stable)
                print(json.dumps(row),flush=True)
                pair.append(row)
            path.write_text(json.dumps(dict(sha256=ready["sha256"],rows=pair)))
            results+=pair
        summary={key:sum(r[key] for r in results) for key in ("correct","lifted","success")}
        summary.update(trials=len(results),both=sum(a["success"] and b["success"] for a,b in zip(results[::2],results[1::2])))
        print(summary,flush=True)
        (out/"summary.json").write_text(json.dumps(summary,indent=2))
    finally:
        worker.stdin.close()
        worker.wait(timeout=20)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--no-ros-env",action="store_true")
    parser.add_argument("--seed",type=int,default=8100000)
    parser.add_argument("--layouts",type=int,default=10)
    parser.add_argument("--three",action="store_true")
    parser.add_argument("--domain",choices=["dim","test","workshop"])
    parser.add_argument("--shift",action="store_true")
    parser.add_argument("--film",action="store_true")
    args=parser.parse_args()
    app=launch(256,render=True)
    try:
        run(app,args)
    except BaseException:
        traceback.print_exc()
        app.close(exit_code=1)
        raise
    app.close()

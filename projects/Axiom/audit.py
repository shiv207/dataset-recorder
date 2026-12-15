"""Check raw episodes, then cache aligned RGB and actions in SI units."""
import hashlib, json, os
from pathlib import Path
from collections import Counter
import numpy as np
import cv2
from axiom.data import read_episodes, validate, image_path, state_vector,physical_pose,relative_action,limit_cartesian_step
from axiom.workspace import goal_training_label
from axiom.isaac import CACHE, ROOT

P=Path(__file__).resolve().parent
for name in ('cache','models','runs','episodes'):
    (P/name).mkdir(exist_ok=True)


def prepare(ep, real):
    rows,meta=ep.rows,ep.metadata
    name=('aligned3-' if real else '')+ep.fingerprint+'.npz'
    path=P/'cache'/name
    raw=[json.loads(x) for x in (ep.folder/'data.jsonl').read_bytes().splitlines()] if real else []
    if real:
        assert meta['cartesian_order']==['x_mm','y_mm','z_mm','r_deg']
        assert meta['action_type']=='absolute_cartesian_target'
    times=np.array([r['timestamp_s'] for r in rows])
    sync=np.array([abs(r['camera_t_s']-r['robot_t_s']) if r.get('camera_t_s')!=None and r.get('robot_t_s')!=None else np.inf for r in raw]) if real else np.zeros(len(rows))
    ok=(sync<=.05)&np.array([bool(r['image']) for r in rows])
    good=ok[:-1]&ok[1:]&(np.abs(np.diff(times)-.1)<.04)
    actions=np.asarray([r['action'] for r in rows],np.float32)
    fresh=np.ones(len(rows),bool)
    if real:
        # An unchanged queue entry is not a newly issued Cartesian command.
        actions[:,:4]=0
        fresh[:]=False
        for i,(r,nxt) in enumerate(zip(raw,raw[1:])):
            t0,t1=r.get('robot_t_s'),nxt.get('robot_t_s')
            if t0 is None or t1 is None or not .06<=t1-t0<=.14:
                good[i]=False
                continue
            for sample in (r,nxt):
                a=sample['action']
                accepted=a.get('motion_t_s')
                if accepted is not None and t0<accepted<=t1 and a.get('target_pose') is not None:
                    delta=relative_action(rows[i]['pose'],physical_pose(a['target_pose']),actions[i,4])
                    actions[i]=limit_cartesian_step(delta,(.022,.13))
                    fresh[i]=True
    good &= np.isfinite(actions[:-1]).all(1)
    if not real:
        assert np.isfinite(actions).all()
        assert all(a[4]==r['suction'] for a,r in zip(actions,rows[1:]))
    if not path.exists():
        poses=np.asarray([r['pose'] for r in rows],np.float32)
        states=np.asarray([state_vector(r['pose'],r['joints'],r['suction'],np.zeros(5))[:11] for r in rows])
        assert np.isfinite(states).all()
        images=[]
        for r in rows:
            if not r['image']:
                images.append(np.zeros((96,96,3),np.uint8))
                continue
            im=cv2.imdecode(np.frombuffer(image_path(ep,r).read_bytes(),np.uint8),cv2.IMREAD_COLOR)
            images.append(cv2.resize(im,(96,96),interpolation=cv2.INTER_AREA)[:,:,::-1])
        tmp=path.with_suffix('.tmp.npz')
        np.savez(tmp,rgb=np.stack(images),states=states,poses=poses,actions=np.nan_to_num(actions),
                 good=good,fresh=fresh,attached=np.array([-1 if r.get('attached') is None else int(r['attached']) for r in rows]),
                 mistake=np.array([r.get('phase') in ('SHORT_APPROACH','MISSED_SEAL') for r in rows]),
                 recovery=np.array([r.get('phase')=='RECOVER' for r in rows]))
        tmp.replace(path)
    return dict(file=name,real=real,split=ep.split,success=meta['success'],text=rows[0]['instruction'],
                path=str(ep.folder.relative_to(ROOT)),seed=meta.get('seed'),layout=meta.get('layout_seed',meta.get('seed')),
                goal=None if real else goal_training_label(meta['scene']),steps=len(rows),
                valid=int(good.sum()),skew=int((sync>.05).sum()))


def main():
    cv2.setNumThreads(1)
    bank=CACHE/'datasets'
    roots=[bank/k for k in ('pick-v2','prototype-two','mesh-v1','paired-v1')]+[ROOT/'dataset']
    roots+=sorted(p for p in (P/'episodes').iterdir() if p.is_dir())
    entries=[]
    seen=set()
    for root in roots:
        eps=read_episodes([root])
        print(root.name,len(eps),flush=True)
        report=validate(eps) if not all((P/'cache'/(e.fingerprint+'.npz')).exists() for e in eps) else {'cached':len(eps)}
        print(report,flush=True)
        for ep in eps:
            entry=prepare(ep,root==ROOT/'dataset')
            key=entry['seed'] if not entry['real'] else entry['file']
            if key in seen:
                raise ValueError('duplicate episode')
            seen.add(key)
            entries.append(entry)
    layouts={}
    for e in entries:
        if not e['real']:
            assert layouts.setdefault(e['layout'],e['split'])==e['split']
    for real in [False,True]:
        group=[e for e in entries if e['real']==real]
        print('real',real,Counter((e['split'],e['success']) for e in group),
              {k:sum(e[k] for e in group) for k in ['steps','valid','skew']})
    tmp=P/'manifest.tmp'
    tmp.write_text(json.dumps(entries,indent=1))
    tmp.replace(P/'manifest.json')


if __name__=='__main__':
    main()

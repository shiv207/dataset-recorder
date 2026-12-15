"""Build an inference-only checkpoint and verify parity on a recorded observation."""
import argparse,hashlib,json
import numpy as np
import torch
from PIL import Image
from axiom.train import save_atomic
from axiom.data import read_episodes,image_path
from .service import Policy
from .audit import P,ROOT
from .data import manifest


def main():
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('--dry-run',action='store_true',required=True)
    name=p.parse_args().name
    folder=P/"models"/name
    src=folder/"best.pt"
    state=torch.load(src,map_location='cpu',weights_only=True)
    payload={k:state[k] for k in ('model','vocab','seen_simulation_seeds','config','version','epoch')}
    payload.update(schema="axiom-wam-1",source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
                   physical_execution=False,units="m, rad, binary suction",local=state.get("local",False))
    dest=folder/"wam.pt"
    save_atomic(dest,payload)
    e=next(e for e in manifest()[0] if e['real'] and e['split']=='test')
    path=ROOT/e['path']
    episode=next(ep for ep in read_episodes([path.parent]) if ep.folder==path)
    row=episode.rows[0]
    with Image.open(image_path(episode,row)) as im:
        frame=np.array(im.convert('RGB'))
    def predict(model):
        return Policy(model).step(frame,row['pose'],row['joints'],row['instruction'],row['suction'])
    original=predict(src)
    exported=predict(dest)
    for key in ('motion','suction','future_delta','feasibility','attachment'):
        np.testing.assert_allclose(original[key],exported[key],atol=1e-5)
    report=dict(sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),bytes=dest.stat().st_size,
                source=e['path'],serial_opened=False,armed=False,command_sent=False,prediction=exported)
    (folder/"dry-run.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print(dest,report['sha256'])


if __name__=='__main__':
    main()

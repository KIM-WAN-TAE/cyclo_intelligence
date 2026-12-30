"""Training-manifest audit. The reconstruction process does not read late actors."""
from pathlib import Path
import os
import argparse
from .storage import read,sha,write


def workspace():
    """Isolate independent cold runs while leaving shared resource locks in place."""
    from .settings import HOME
    name=os.environ.get('K1_BC_REPLAY_RUN','bc_reproduction')
    if not name.startswith('bc_reproduction') or not name.replace('_','').isalnum():
        raise ValueError('Invalid BC reproduction run name')
    return HOME/'runs'/name


def updates():
    # Fixed training interventions, not a search over evaluation reports.
    for step in range(1,111):
        yield f'axis_study_v1/relative/run_{step:05d}'
    for task,index in [('align3',3),('pour1',2),('depth3',3),('depth7',2),
                       ('depth15',3),('grip4',2),('joint2',3),('depth22',5),
                       ('joint5',3),('lift_phase1',3)]:
        yield f'focus_20261223/{task}/candidate_{index}'


def trace(source, target, bc):
    """Follow the training recipe forward without enumerating later checkpoint files."""
    lineage=[]
    for folder in updates():
        file=source/folder/'result.json'
        m=read(file)
        n=m.get("rollouts",m.get("training_rollouts",0))
        if (not m.get("logp_verified") or m.get("weight_updates")!=1 or not n or n%2
                or not m.get("parent") or not m.get("training_only")
                or (lineage and m['parent']!=lineage[-1]['sha'])):
            raise ValueError(f"Missing training evidence at {file.parent}")
        lineage.append(dict(folder=folder,sha=m['sha'],parent=m["parent"],
                            method=m["algorithm"],episodes=n,training_only=True,
                            outcome_sha=sha(file)))
    folder=f"focus_20261223/goal90_v1/opening_timing/{lineage[-1]['sha']}/candidate_dapg"
    file=source/folder/'result.json'
    m=read(file)
    if not (m['training_only'] and m['logp_verified'] and m['weight_updates']==1
            and m['parent']==lineage[-1]['sha'] and m['training_rollouts']==48):
        raise ValueError('Invalid final training update')
    lineage.append(dict(folder=folder,sha=m['sha'],parent=m['parent'],method=m['algorithm'],
                        episodes=m['training_rollouts'],training_only=True,outcome_sha=sha(file)))
    if target and target!=m['sha']:
        raise ValueError('Training schedule changed')
    target=m['sha']
    current=lineage[0]['parent']
    first=read(source/lineage[0]["folder"]/"plan.json")
    if current!=first["parent"] or first["source_step"]!=0 or first["restart_bc"]!=sha(bc):
        raise ValueError("Training record is disconnected from original BC")
    info=read(bc.parent/"summary.json")
    if (not info["training_only"] or info["steps"]!=50000 or info["episodes"]!=48
            or info["sha"]!=first["restart_bc"]):
        raise ValueError("Original BC provenance mismatch")
    return dict(bc=info["sha"],sensor_init=current,goal=target,updates=len(lineage),
                train_episodes=sum(x["episodes"] for x in lineage),steps=lineage)


if __name__=="__main__":
    from .settings import SINGLE,BC,HOME
    ap=argparse.ArgumentParser()
    ap.add_argument("--target")
    args=ap.parse_args()
    chain=trace(SINGLE,args.target,BC)
    write(workspace()/"lineage.json",chain,immutable=True)
    print(chain["bc"],chain["sensor_init"],chain["updates"],chain["train_episodes"],chain["goal"])

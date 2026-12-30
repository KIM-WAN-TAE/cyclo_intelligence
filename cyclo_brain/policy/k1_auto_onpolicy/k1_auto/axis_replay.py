"""Re-fit archived *train* batches from the initial BC, stopping on the first mismatch.

No actor is deserialized from the archive except the original BC. The archive's
training-only behavior references are checked against the preceding replay.
"""
import argparse
import contextlib
import fcntl
import os
from pathlib import Path
import tempfile

from .settings import HOME,SINGLE,BC,ResourceGuard
from .lineage import workspace
from .storage import read,sha,write


def check_batch(source,record,parent,scene):
    """Verify the frozen trajectory catalog before any gradient computation."""
    plan=read(source/"plan.json")
    batch=read(source/"rollouts.json")
    if (not plan["training_only"] or not plan["fresh_batch"] or not record["training_only"]
            or not record["fresh_batch"] or not batch["training_only"] or not record["logp_verified"]
            or record["weight_updates"]!=1 or record["scene"]!=plan["scene"] or plan["scene"]!=scene
            or not parent==plan["parent"]==batch["parent"]==record["parent"]
            or not record["behavior_plan"]==batch["plan"]==sha(source/"plan.json")
            or record["rollouts"]!=batch["n"] or len(plan["names"])*2!=batch["n"]):
        raise ValueError("Parent, plan or training provenance mismatch")
    files=record["training_evidence"]
    if len(files)!=batch["n"]:
        raise ValueError("Incomplete on-policy evidence")
    for name,digest in files.items():
        file=Path(name)
        if (file.parent.resolve()!=source.resolve() or sha(file)!=digest or
                file.suffix!=".json" or file.stem.split("_")[-1] not in ("1","-1")):
            raise ValueError("Unexpected training record")
        row=read(file)
        if (not row["split"]==row["scene"]["split"]=="train" or row.get("assisted")
                or row["parent"]!=parent or row["trajectory_sha256"]!=sha(file.with_suffix(".npz"))):
            raise ValueError("Invalid or assisted DAPG trace")
    return plan


def legacy_digest(local,expected,save_pt):
    """Compare a separately serialized archive-format view of the replayed tensors.

    Keep the actual checkpoint and current source digest intact. No tensor,
    action, scalar loss, gradient or optimization parameter comes from this view.
    """
    import torch
    data=torch.load(local/"model.pt",map_location="cpu",weights_only=True)
    run=data["single_dapg"]
    observed=read(local/"result.json")
    if sha(local/"model.pt")!=observed["sha"] or any(run[k]!=observed[k] for k in run):
        raise ValueError("Replayed artifact changed")
    tags={"loss_sha","adapt_code","supervision_sha"}
    extra={"return_samples","restored_samples","grip_advantage_delta","return_advantage_delta","measured_return_pairs"}
    # Verify every metric before changing path strings or version annotations.
    for k,v in run.items():
        if k in extra and k not in expected:continue
        if k in tags:continue
        if k=="training_evidence":
            if {Path(a).name:b for a,b in v.items()}!={Path(a).name:b for a,b in expected[k].items()}:
                raise ValueError("Different behavior data")
        elif v!=expected.get(k):
            raise ValueError("First changed optimization statistic: "+k)
    if set(expected)-set(run)-{"sha"}:
        raise ValueError("Missing recorded optimization fields")
    for k in list(run):
        if k in extra and k not in expected:del run[k]
        elif k in tags or k=="training_evidence":run[k]=expected[k]
    with tempfile.TemporaryDirectory(dir=local) as sandbox:
        view=Path(sandbox)/"model.pt"
        save_pt(view,data)
        digest=sha(view)
        if digest==expected["sha"]:
            # Only a verified serialization of the locally recomputed model may
            # seed the next train batch. Never copy from the previous experiment.
            folder=local/"behavior"
            folder.mkdir(exist_ok=True)
            view.replace(folder/"model.pt")
            write(folder/"proof.json",dict(local_actor=observed["sha"],historical_sha=digest,
                  historical_metadata_only=True,code_id_fields=sorted(tags&set(run))),immutable=True)
        return digest


def initialize(out,archive):
    import torch
    from policy.direct_bc.gpu import guide_axis_batch as batch
    from policy.direct_bc.gpu.guide_bc import SinglePolicy,cpu_state,save_pt
    initial=out/"initial.pt"
    spec=read(BC.parent/"summary.json")
    plan=read(archive/"run_00001/plan.json")
    assert spec["training_only"] and spec["steps"]==50000 and spec["episodes"]==48
    assert spec["sha"]==plan["restart_bc"]==sha(BC)
    if not initial.exists():
        m=SinglePolicy().eval()
        m.load_state_dict(torch.load(BC,map_location="cpu",weights_only=True)["model"])
        with torch.no_grad():
            x=torch.zeros((12,685))
            baseline=m.targets(x)
            m.enable_touch_history(batch.th.RELATIVE_WIDTH)
            m.x_std[-15:-12]=3.
            torch.testing.assert_close(baseline,m.targets(torch.cat([x,torch.ones((len(x),15))],1)),atol=0,rtol=0)
        save_pt(initial,dict(model=cpu_state(m),policy_hz=100,reward_version="dense_v2",source=spec["sha"]))
    if sha(initial)!=plan["parent"]:
        raise ValueError("BC to neutral contact adapter diverged")
    return initial


def fit_batch(index,path,target,parent,plan,cfg,fit):
    """Use the original loss with only replay-generated parents and isolated writes."""
    import torch
    import shutil
    from unittest.mock import patch
    for name in ("rollouts.json","plan.json"):
        local=target/name
        if not local.exists():shutil.copyfile(path/name,local)
        if sha(local)!=sha(path/name):raise ValueError("Replay manifest changed")
    for name in read(path/"result.json")["training_evidence"]:
        for item in [Path(name),Path(name).with_suffix(".npz")]:
            dst=target/item.name
            if not dst.exists():dst.symlink_to(item.resolve())
            if dst.resolve()!=item.resolve():raise ValueError("Bad training link")
    own={parent.resolve(),(target/"model.pt").resolve()}
    load=torch.load
    def checked_load(file,*args,**kw):
        if Path(file).resolve() not in own:raise ValueError(f"Unauthorized model input: {file}")
        return load(file,*args,**kw)
    def folder_for_replay(arm,step):
        if arm!="relative" or not 0<step<index:
            raise ValueError("Foreign or future recovery parent")
        generated=target.parent/f"run_{step:05d}"
        proof=read(generated/"verified.json")
        mirror=generated/"behavior"
        if sha(mirror/"model.pt")!=proof["historical_sha"]:
            raise ValueError("Invalid reconstructed recovery parent")
        prior=path.parent/generated.name
        if read(prior/"result.json")["sha"]!=proof["historical_sha"]:
            raise ValueError("Recovery identity changed")
        for file in ("result.json","recovery"):
            link=mirror/file
            origin=prior/file
            if not link.exists() and origin.exists():link.symlink_to(origin.resolve(),target_is_directory=origin.is_dir())
            if origin.exists() and link.resolve()!=origin.resolve():raise ValueError("Changed recovery evidence")
        return mirror
    with contextlib.ExitStack() as stack:
        stack.enter_context(patch.object(torch,"load",checked_load))
        if index>=5:
            from policy.direct_bc.gpu import guide_axis_adapt as adapt,guide_axis_verified as verified
            for module in (adapt,verified):
                stack.enter_context(patch.object(module,"folder",folder_for_replay))
        fit.fit("relative",index,prepared=(cfg,parent,target,plan))


def run(limit):
    if not __debug__:raise RuntimeError("Replay requires training assertions")
    if not 1<=limit<=110:raise ValueError("Expected axis step 1..110")
    out=workspace()
    out.mkdir(exist_ok=True)
    archive=SINGLE/"axis_study_v1/relative"
    guard=ResourceGuard(1,adaptive=True)
    with (out/"replay.lock").open("a") as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        guard.wait(out)
        import torch
        torch.set_num_threads(1)
        from policy.direct_bc.gpu import guide_axis_fit as fit
        from policy.direct_bc.gpu.guide_bc import save_pt
        from . import simulator
        cfg=simulator.setup()
        initial=initialize(out,archive)
        parent=initial
        behavior=sha(parent)
        for index in range(1,limit+1):
            if (out/"STOP").exists():return
            path=archive/f"run_{index:05d}"
            target=out/path.name
            target.mkdir(exist_ok=True)
            expected=read(path/"result.json")
            proof=target/"verified.json"
            if proof.exists():
                latest=read(proof)
                if (latest["preceding_actor"]!=sha(parent) or latest["behavior_parent"]!=behavior
                        or latest["replay_sha"]!=sha(target/"model.pt") or latest["historical_sha"]!=expected["sha"]):
                    raise ValueError("Resume chain mismatch")
            else:
                guard.wait(out)
                plan=check_batch(path,expected,behavior,cfg["sha"])
                if plan["source_step"]!=index-1:raise ValueError("Nonsequential update")
                if not (target/"result.json").is_file():
                    fit_batch(index,path,target,parent,plan,cfg,fit)
                digest=legacy_digest(target,expected,save_pt)
                if digest!=expected["sha"]:
                    raise ValueError(f"Archive representation diverged at {index}: {digest}")
                latest=dict(training_only=True,step=index,replay_sha=sha(target/"model.pt"),
                     historical_sha=digest,preceding_actor=sha(parent),behavior_parent=behavior,
                     bc=sha(BC),plan=sha(path/"plan.json"),logp_verified=True)
                write(proof,latest,immutable=True)
                write(out/"progress.json",latest)
                print("VERIFIED AXIS",index,digest[:12],flush=True)
            behavior=latest["historical_sha"]
            parent=target/"behavior/model.pt"
            if sha(parent)!=behavior:raise ValueError("Unverified next parent")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--through",type=int,default=1)
    run(parser.parse_args().through)

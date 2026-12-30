"""Fresh paired checks and rollback for rule-based BC learning."""
from pathlib import Path

from . import rules, scenes, simulator
from .storage import read, sha, write

STAGES=("opened", "pour_in_range", "seated", "coupled", "completed")
MAX_NEUTRAL_STEPS=2
MAX_STAGE_STEPS=3
WARMUP_CHECK_INTERVAL=10


def milestones(row):
    # Cumulative physical milestones: a late signal cannot compensate for
    # failure of an earlier prerequisite.
    opened=row["opened"] and row["separated"]
    poured=opened and rules.valid_dose(row)
    seated=poured and row["seat"] is not None
    coupled=seated and row["coupled"]
    return opened,poured,seated,coupled,row["completion"]


def matched_outcome(before, after, parent, candidate):
    if len(before)!=len(after) or not before or parent==candidate:
        raise ValueError("Invalid matched comparison")
    differences={"normal":[0]*len(STAGES),"stress":[0]*len(STAGES)}
    wins=losses=0
    placements=set()
    for a,b in zip(before,after,strict=True):
        if (a["parent"]!=parent or b["parent"]!=candidate or
                any(a[k]!=b[k] for k in ("source","seed","scene","stress")) or
                any(not r["training_only"] or r["scene"]["split"]!="train"
                    or r["assisted"] or not r["full_reset"] or r["sign"]!=0 for r in (a,b))):
            raise ValueError("Comparison must use the same unassisted training reset")
        key=tuple(a["scene"]["placement"])
        if key in placements or a["stress"]!=("disturbance" in a["scene"]):
            raise ValueError("Repeated placement or incorrect disturbance stratum")
        placements.add(key)
        changes=[int(y)-int(x) for x,y in zip(milestones(a),milestones(b),strict=True)]
        group=differences["stress" if a["stress"] else "normal"]
        for index,delta in enumerate(changes):
            group[index]+=delta
        wins+=any(x>0 for x in changes) and not any(x<0 for x in changes)
        losses+=any(x<0 for x in changes)
    preserved=all(x>=0 for group in differences.values() for x in group)
    gains=sum(group[-1] for group in differences.values())
    if not preserved:
        decision="regression"
    elif gains>0:
        decision="completion"
    elif wins>=2 and wins>losses:
        decision="stage"
    else:
        decision="neutral"
    return dict(decision=decision,scenes=len(before),wins=wins,losses=losses,
                completion_gain=gains,stages=list(STAGES),differences=differences,
                parent=parent,candidate=candidate,training_only=True)


def compare(root, directory, manifest, parent, candidate, seed, config, guard):
    a,b=sha(parent),sha(candidate)
    folder=directory/"training_check"
    folder.mkdir(exist_ok=True)
    src={"training":manifest["training_checks"]}
    names=scenes.probes(src,config.probe_cases,seed)
    # Training check placements are reserved independently of the gradient
    # sampler, probe calibration and recovery teacher.
    protected={x for pair in manifest["training"] for x in pair}
    if set(names)&protected:
        raise ValueError("Comparison contaminated by the gradient catalog")
    plan=dict(parent=a,candidate=b,names=names,seed=seed,training_only=True)
    write(folder/"plan.json",plan,immutable=True)
    report=folder/"report.json"
    if report.exists():
        s=read(report)
        if s["parent"]!=a or s["candidate"]!=b:
            raise ValueError("Saved matched report belongs to a different update")
        return s
    outcomes=[]
    for role,actor in (("parent",parent),("candidate",candidate)):
        dest=folder/role
        dest.mkdir(exist_ok=True)
        jobs=simulator.train_jobs(actor,names,dest,seed,"entry")
        outcomes.append(simulator.run_trials(actor,jobs,config.workers,guard,root))
    s=matched_outcome(*outcomes,a,b)
    write(report,s,immutable=True)
    return s


def advance(state, candidate, comparison, *, action_warmup=False):
    """Keep a provisional path separate from the best independently evaluated actor."""
    branch=state.get("rule_branch",{})
    anchor=branch.get("anchor",state["best"])
    pending=branch.get("neutral_steps",0)
    steps=branch.get("stage_steps",0)
    direction=comparison["decision"]
    if direction=="completion":
        return "evaluate",str(candidate),dict(anchor=str(candidate),neutral_steps=0,stage_steps=0)
    if direction=="regression":
        return "rollback",anchor,dict(anchor=anchor,neutral_steps=0,stage_steps=steps)
    if direction=="stage":
        steps+=1
        if steps>=MAX_STAGE_STEPS:
            return "evaluate",str(candidate),dict(anchor=str(candidate),neutral_steps=0,stage_steps=0)
        return "advance",str(candidate),dict(anchor=str(candidate),neutral_steps=0,stage_steps=steps)
    if pending<MAX_NEUTRAL_STEPS:
        return "provisional",str(candidate),dict(anchor=anchor,neutral_steps=pending+1,stage_steps=steps)
    if action_warmup:
        # Small DAPG steps can accumulate before any of the discrete stage
        # counts move. Check the accumulated actor before discarding it.
        return "evaluate",str(candidate),dict(anchor=str(candidate),neutral_steps=0,stage_steps=0)
    return "rollback",anchor,dict(anchor=anchor,neutral_steps=0,stage_steps=steps)


def no_regression(before, candidate):
    return (before["count"]==candidate["count"] and
            all(candidate[k]>=before[k] for k in ("completed","normal","stress")))


def review(root, directory, manifest, state, record, parent, candidate, seed, config, guard, development):
    """Match the fresh comparison first, then enforce both independent release gates."""
    warmup=record.get("kind")=="action_dapg"
    best=state["best_dev"]
    anchor=parent
    if warmup:
        pending=state.get("warmup_check",{})
        anchor=Path(pending.get("anchor",parent))
        updates=pending.get("updates",0)+1
        # Check at the end of each group or at the final warmup update.
        if updates<WARMUP_CHECK_INTERVAL and record["round"]<config.warmup_max:
            state["warmup_check"]=dict(anchor=str(anchor),updates=updates)
            record.update(candidate=str(candidate),rule_decision="warmup_accumulate",
                          warmup_updates=updates)
            return False,str(candidate),best
        state.pop("warmup_check",None)
        record.update(check_parent=sha(anchor),warmup_updates=updates)
    check=compare(root,directory,manifest,anchor,candidate,seed,config,guard)
    decision,working,branch=advance(state,candidate,check,action_warmup=warmup)
    record.update(candidate=str(candidate),training_check=check,rule_decision=decision)
    if decision!="evaluate":
        state["rule_branch"]=branch
        return False,working,best

    dev=development(candidate,root,manifest,config,guard)
    record.update(development=dev,**rules.changes(best,dev))
    assert dev["checkpoint_sha256"]==sha(candidate) and dev["count"]==24
    release_candidate=rules.promote(best,dev)
    first_target=dev["completed"]>=config.goal_dev and "rule_target" not in state
    if release_candidate or first_target:
        champion=Path(state["best"])
        prior=state.get("best_extended")
        if prior is None:
            prior=simulator.evaluate(champion,manifest["extended"],"extended",root,config.workers,guard)
        if prior["checkpoint_sha256"]!=sha(champion) or prior["count"]!=48:
            raise ValueError("Extended gate requires the incumbent's own report")
        ext=simulator.evaluate(candidate,manifest["extended"],"extended",root,config.workers,guard)
        record["extended"]=ext
        if ext["checkpoint_sha256"]!=sha(candidate) or ext["count"]!=48:
            raise ValueError("Extended gate requires the candidate's own report")
        if first_target:
            state["rule_target"]=dict(model=str(candidate),development=dev,extended=ext)
        if release_candidate and no_regression(prior,ext):
            state.update(best=str(candidate),best_dev=dev,best_extended=ext,broad_model=str(candidate),
                         branch_age=0,rule_branch=branch,dev_target_met=dev["completed"]>=config.goal_dev)
            record["rule_decision"]="promote"
            return True,str(candidate),dev
        state["best_extended"]=prior
        record["extended_rollback"]=not no_regression(prior,ext)
    if not no_regression(best,dev) or record.get("extended_rollback"):
        state["rule_branch"]=dict(anchor=state["best"],neutral_steps=0,stage_steps=0)
        record["rule_decision"]="rollback"
        return False,state["best"],best
    state["rule_branch"]=branch
    record["rule_decision"]="advance_without_promotion"
    return False,working,dev


def historical_focus(experiment, probes, history):
    """Prefer the recovered ordering when its next failure exists on this fresh policy."""
    observed={
        (record["phase"],record["action"]) for record in history
        if record["kind"] in ("phase","contact")
    }
    order=(("entry","center"),("pour","pitch"),("entry","depth"),("opening","grip"),
           ("turn","rotation"),("seal","grip"),("opening","lift"),("opening","timing"))
    if experiment.get("matched_round") or experiment["kind"]=="contact":
        return experiment
    unresolved={}
    for row in probes:
        phase=rules.focused_failure(row)
        unresolved.setdefault(phase,set()).add(tuple(row["scene"]["placement"]))
    for phase,action in order:
        if (phase,action) in observed or len(unresolved.get(phase,()))<2:
            continue
        return dict(experiment,kind="phase",phase=phase,action=action,
                    historical_preference=True,supported_placements=len(unresolved[phase]),
                    reason="historical phase order supported by this actor's fresh training failures")
    return experiment

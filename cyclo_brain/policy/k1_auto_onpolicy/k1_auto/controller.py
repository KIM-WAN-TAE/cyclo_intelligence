"""BC-to-goal orchestration. No late-policy checkpoint or basis is a starting input."""
import fcntl
import os
import copy
import errno
import time
from concurrent.futures.process import BrokenProcessPool
from itertools import count
from pathlib import Path
import json
import torch

from .settings import BC, Config, ResourceGuard, WINDOWS
from .storage import read, write, sha
from . import scenes, policy, rules, simulator, learner


def save_state(root, state, phase, **details):
    if phase!="error":state.pop("error",None)
    state.update(phase=phase, **details)
    write(root/"state.json",state)
    print("STATE",phase,"round",state["rounds"],"updates",state["updates"],
          "best",state["best_dev"]["completed"],"/",state["best_dev"]["count"],flush=True)


def retry_transient(operation,root,guard):
    """Retry transient worker or system failures from the persisted manifests."""
    for attempt in range(3):
        try:
            return operation()
        except (BrokenProcessPool,TimeoutError,OSError) as exc:
            transient=isinstance(exc,(BrokenProcessPool,TimeoutError)) or exc.errno in (
                errno.EAGAIN,errno.EBUSY,errno.ETIMEDOUT,errno.EINTR)
            if not transient or attempt==2:raise
            print("Transient problem; resuming saved work in 20 seconds:",type(exc).__name__,str(exc),flush=True)
            time.sleep(20)
            guard.wait(root)


def init(root, config):
    """Freeze the independent run config, scene sets, teacher demonstrations and original BC."""
    root.mkdir(parents=True,exist_ok=True)
    cfg=simulator.setup()
    config.check()
    spec={"config":config.manifest(),"initial_bc":str(BC),"bc_sha":sha(BC),"scene":cfg["sha"],
          "evaluation":simulator.evaluation.protocol_signature()}
    write(root/"session.json",spec,immutable=True)
    manifest=scenes.build(root,config.seed,generated_training=config.rule_based)
    source=policy.init_bc(BC,root/"initial",cfg,root)
    parent=source/"model.pt"
    assert read(source/"result.json")["parent"]==sha(BC)
    return cfg,manifest,parent


def _dev(parent,root,manifest,config,guard,*,baseline_source=None):
    # Interleave both conditions even in the diagnostic smoke profile.
    normal=[j for j in manifest["development"] if "disturbance" not in j["scene"]]
    stress=[j for j in manifest["development"] if "disturbance" in j["scene"]]
    jobs=[j for a,b in zip(normal,stress,strict=True) for j in (a,b)]
    return simulator.evaluate(parent,jobs,"development",root,config.workers,guard,count=config.dev_cases,
                              baseline_source=baseline_source)


def _recovery(root,index,parent,probes,paired,jobs,plan,guard,config,*,warmup_rows=None,warmup_dir=None):
    """Use successful on-policy contrasts first; physical teacher only on train failures."""
    if config.recovery_limit==0:return []
    directory=root/"recovery"/f"round_{index:06d}"
    directory.mkdir(parents=True,exist_ok=True)
    existing=directory/"summary.json"
    if existing.exists():return read(existing)["accepted"]
    accepted=[]
    proofs={}
    attempts=0
    if warmup_rows is not None:
        from .recovery_rules import action_proof
        action_plan=read(warmup_dir/"plan.json")
        for i,(a,b) in enumerate(zip(warmup_rows[::2],warmup_rows[1::2],strict=True)):
            if attempts>=config.recovery_limit:break
            if a["success"]==b["success"] or min(a.get("steps",0),b.get("steps",0))<1600:continue
            winner,loser=(a,b) if a["success"] else (b,a)
            if config.rule_based and not (loser["opened"] and loser.get("cap_separated_held_300ms")):
                continue
            name=action_plan["names"][i]
            active=WINDOWS["entry"]
            j=dict(path=str(directory/f"action_pair_{i:02d}.json"),source=name,scene=read(name)["scene"],
                   model=str(parent),parent=sha(parent),seed=winner["seed"],phase="entry",sign=0,
                   teacher="action_pair",start=1564,window=list(active),
                   loser=str(warmup_dir/f"{i:02d}_{loser['sign']}.npz"),winner=str(warmup_dir/f"{i:02d}_{winner['sign']}.npz"))
            if config.rule_based:
                j["strict_prefix"]=True
            r=simulator.run_trials(parent,[j],1,guard,root)[0]
            attempts+=1
            if r["completion"] and r["recovery_frames"]>0:
                if config.rule_based:
                    proof=action_proof(j,r)
                    if proof is None:
                        continue
                    proofs[j["path"]]=proof
                accepted.append(j["path"])
    if plan and paired:
        from .recovery_rules import candidates, pair_proof
        for i,j in candidates(paired,jobs,plan,require_dose=config.rule_based):
            if attempts>=config.recovery_limit:
                break
            location=directory/f"pair_{i:02d}.json"
            j["path"]=str(location)
            r=simulator.run_trials(parent,[j],1,guard,root)[0]
            attempts+=1
            if r["completion"] and r["recovery_frames"]>0:
                proof=pair_proof(j,r,location)
                if proof is not None:
                    accepted.append(j["path"])
                    proofs[j["path"]]=proof
                else:
                    print("Skipped nonmatching recovery prefix",location.name,flush=True)
    if attempts<config.recovery_limit and (not config.rule_based or plan is None or plan["phase"]=="entry"):
        from policy.direct_bc.gpu.guide_focus_goal90_recovery_search import PROFILES
        identify=rules.focused_failure if config.rule_based else rules.failure
        failures=[r for r in probes if identify(r)=="entry" and r["opened"] and r["separated"]]
        for row in failures[:config.recovery_limit-attempts]:
            j=dict(path=str(directory/f"physical_{attempts:02d}.json"),source=row["source"],scene=row["scene"],
                   model=str(parent),parent=sha(parent),seed=row["seed"],phase="entry",sign=0,teacher="physical",
                   profile=PROFILES[(index+attempts)%len(PROFILES)])
            r=simulator.run_trials(parent,[j],1,guard,root)[0]
            attempts+=1
            if r["completion"] and r["recovery_frames"]>0:accepted.append(j["path"])
    write(existing,{"training_only":True,"attempts":attempts,"accepted":accepted,"paired_proofs":proofs},immutable=True)
    return accepted


def review_interventions(root,state,manifest,cfg,config,guard):
    """Recheck locally learned pilot gains under the standard unassisted promotion gates."""
    from .seating_feedback import ready_models
    if (not config.feedback or state.get("reference_start") or state["working"]!=state["best"]
            or config.dev_cases!=24 or config.extended_cases!=48):
        return
    identity=sha(state["working"])
    for actor,strategy,contrast in ready_models(root,identity,cfg["sha"]):
        key=sha(actor)
        if key in state.get("reviewed_interventions",{}):
            continue
        dev=_dev(actor,root,manifest,config,guard)
        if dev["checkpoint_sha256"]!=key or dev["count"]!=24:
            raise ValueError("Incomplete or unmatched intervention assessment")
        decision=dict(parent=identity,strategy=strategy,contrast=contrast,development=dev,
                      round_boundary=state["rounds"],promoted=False)
        if rules.promote(state["best_dev"],dev):
            ext=simulator.evaluate(actor,manifest["extended"],"extended",root,config.workers,guard,count=48)
            if ext["checkpoint_sha256"]!=key or ext["count"]!=48:
                raise ValueError("Unmatched extended intervention report")
            decision["extended"]=ext
            previous=state.get("best_extended")
            if previous is None or ext["completed"]>=previous["completed"]:
                decision["promoted"]=True
                state.update(best=str(actor),best_dev=dev,working=str(actor),working_dev=dev,
                             branch_age=0,dev_target_met=dev["completed"]>=config.goal_dev)
                if previous is None or rules.promote(previous,ext):
                    state.update(best_extended=ext,broad_model=str(actor))
        state.setdefault("reviewed_interventions",{})[key]=decision
        save_state(root,state,"intervention_review")
        print("LOCAL INTERVENTION",strategy,key,dev["completed"],"promoted",decision["promoted"],flush=True)
        if decision["promoted"]:
            break


def explore_plateau(root,state,cfg,config):
    """Give one verified child of the current BC champion its own fresh rollout batch."""
    if not config.feedback or state.get("reference_start") or state["working"]!=state["best"]:
        return
    actual=sha(state["best"])
    previous=rules.stalled_alternative(state["history"],actual,state["best_dev"],state.get("best_extended"))
    if not previous:return
    train=root/"rounds"/f"round_{previous['round']:06d}"/"train"
    actor=train/"candidate/model.pt"
    result=read(actor.parent/"result.json")
    plan=read(train/"plan.json")
    if (actor.resolve()!=Path(previous["candidate"]).resolve() or not actor.resolve().is_relative_to(root.resolve())
            or not result["training_only"] or not result["logp_verified"] or result["scene"]!=cfg["sha"]
            or not plan["training_only"] or sha(train/"plan.json")!=result["plan"]
            or actual!=result["parent"] or actual!=plan["parent"]
            or sha(actor)!=result["sha"] or result["sha"]!=previous["development"]["checkpoint_sha256"]):
        raise ValueError("Unverified BC branch")
    state.update(working=str(actor),working_dev=previous["development"],branch_age=2,
                 exploratory_parent=dict(origin=previous["round"],parent=result["sha"],
                                         round=state["rounds"]+1))
    print("BC BRANCH",previous["round"],result["sha"],"one on-policy update, champion preserved",flush=True)


def skip_round(root,state,directory,index,parent,kind,phase,action,status):
    record=dict(round=index,kind=kind,phase=phase,action=action,parent=sha(parent),
                status=status,recovery=[],promoted=False,next_model=str(parent))
    write(directory/"result.json",record,immutable=True)
    state["rounds"]=index
    state["history"].append(record)
    save_state(root,state,"round_complete")
    return state


def run_round(root,state,manifest,cfg,config,guard,schedule=None):
    # Commit champion and working-policy changes only after the round and its
    # candidate evaluations are complete. A failed evaluation can be resumed.
    state=copy.deepcopy(state)
    index=state["rounds"]+1
    if config.rule_based and index>config.warmup_max and "warmup_check" in state:
        pending=state.pop("warmup_check")
        # A final batch may have no usable update. Carry earlier progress into
        # the focused stage provisionally, with its last checked rollback point.
        state["rule_branch"]=dict(anchor=pending["anchor"],neutral_steps=0,stage_steps=0)
    scheduled=schedule is not None and index>=schedule["start_round"]
    max_steps=schedule["optimization_steps"] if scheduled else 1
    selected_steps=1 if config.rule_based else max_steps
    directory=root/"rounds"/f"round_{index:06d}"
    # A replay must keep its original parent, including partially stored probes.
    if not directory.exists() and not config.rule_based:
        review_interventions(root,state,manifest,cfg,config,guard)
        explore_plateau(root,state,cfg,config)
    directory.mkdir(parents=True,exist_ok=True)
    parent=Path(state["working"])
    seed=config.seed+1000*index
    action_warmup=config.rule_based and index<=config.warmup_max
    frontier=scenes.previous_frontier(root,index)
    probe_names,probe_jobs,probes=[],[],[]
    if not action_warmup:
        probe_names=scenes.probes(manifest,config.probe_cases,seed)
        probe_dir=directory/"probe"
        probe_dir.mkdir(exist_ok=True)
        probe_jobs=simulator.train_jobs(parent,probe_names,probe_dir,seed,"entry")
        probes=simulator.run_trials(parent,probe_jobs,config.workers,guard,root)
        if config.rule_based:
            probes=[dict(row,failure=rules.focused_failure(row)) for row in probes]
    probe_files=[j["path"] for j in probe_jobs]
    if not action_warmup and not any(r["steps"]>0 for r in probes):
        # No policy observation exists when the detector rejects every reset.
        # Advance to fresh scenes without manufacturing a gradient.
        return skip_round(root,state,directory,index,parent,"perception_retry","perception","resample",
                          "all_probes_failed_before_policy")
    # Freeze the diagnostic and recipe decision; resume cannot select a different parent.
    decision=directory/"decision.json"
    if decision.exists():
        d=read(decision);assert d["parent"]==sha(parent)
        experiment=d["experiment"]
    else:
        if action_warmup:
            warmup=True
            experiment=rules.choose_action_warmup(frontier)
        else:
            adapted=hasattr(policy.load(parent),"focus_inputs")
            warmup=rules.use_warmup(state["history"],index,config,adapted)
            experiment=rules.choose_experiment(probes,state["history"],index,warmup=warmup,feedback=config.feedback,
                                               focused=config.rule_based)
        if config.feedback and not warmup:
            if config.rule_based:
                from .progression import historical_focus
                experiment=historical_focus(experiment,probes,state["history"])
            else:
                from .contact_search import select
                experiment=select(root,parent,probes,state["history"],experiment,index)
            if not state.get("reference_start"):
                from .recipes import suggest
                if not config.rule_based:
                    experiment=suggest(root,experiment,state["history"],parent)
                if state["working"]!=state["best"] and not config.rule_based:
                    experiment=rules.follow_stage_gain(experiment,state,probes,sha(parent))
                elif (experiment["phase"]=="entry" and experiment["kind"]=="phase"
                      and not experiment.get("historical_preference")):
                    from . import pair_evidence
                    experiment=pair_evidence.suggest(root,state,manifest,experiment,probes,sha(parent),config)
        write(decision,{"parent":sha(parent),"experiment":experiment,"probe_sources":probe_names,
                        "probe_predicates":rules.classify(probes,focused=config.rule_based)},immutable=True)
    print("EXPERIMENT",index,experiment,flush=True)
    warmup=experiment["kind"]=="action_dapg"
    count=config.warmup_pairs if warmup else config.pair_cases
    batch=directory/"batch.json"
    if batch.exists():
        selection=read(batch);assert selection["parent"]==sha(parent)
        names=selection["names"]
    else:
        if experiment.get("matched_round"):
            previous=root/"rounds"/f"round_{experiment['matched_round']:06d}"/"batch.json"
            comparison=read(previous)
            assert comparison["parent"]==sha(parent) and len(comparison["names"])==count
            names=comparison["names"]
            catalog={v for pair in manifest["training"] for v in pair}
            assert set(names)<=catalog and all(read(n)["scene"]["split"]=="train" for n in names)
        else:
            names=scenes.choose(manifest,frontier+probes,
                                experiment["phase"],count,seed+111,twins=warmup)
        write(batch,{"parent":sha(parent),"names":names,"seed":seed+111},immutable=True)
    rollout_dir=directory/"train"
    rollout_dir.mkdir(exist_ok=True)
    save_state(root,state,"training",active_round=index,experiment=experiment)
    # For warmup, use the exact historical correlated action-space sampler.
    if warmup:
        if (rollout_dir/"candidate/result.json").exists():
            candidate=rollout_dir/"candidate/model.pt";meta=read(candidate.parent/"result.json")
            recovery=read(root/"recovery"/f"round_{index:06d}"/"summary.json")["accepted"] if config.recovery_limit else []
        else:
            def recover_action(rows):
                return _recovery(root,index,parent,probes,None,None,None,guard,config,
                                 warmup_rows=rows,warmup_dir=rollout_dir)
            candidate,meta=learner.warmup(root,parent,names,rollout_dir,experiment,seed+111,index,cfg,config,guard,
                                          recover_action,max_steps=selected_steps)
            summary=root/"recovery"/f"round_{index:06d}"/"summary.json"
            recovery=read(summary)["accepted"] if summary.exists() else []
    else:
        active=rules.window(experiment,index)
        if config.rule_based and experiment["kind"]=="phase" and not policy.phase_observed(probe_files,active):
            return skip_round(root,state,directory,index,parent,"phase_unobserved",experiment["phase"],
                              experiment["action"],"no_observations_inside_action_window")
        if active!=WINDOWS[experiment["phase"]] and experiment["kind"]=="phase":
            # Use an existing phase when the observation codec is already full.
            adapter_model=policy.load(parent)
            contact=getattr(adapter_model,"focus_inputs",None)
            if contact is not None and policy.sensor_end(contact)<contact.weight.shape[1] and (
                    len(contact.envelopes)>=policy.sensor_end(contact) or contact.weight[:,policy.sensor_end(contact)-1].count_nonzero()):
                active=WINDOWS[experiment["phase"]]
        source=parent
        if experiment["kind"]=="phase":
            adapter=directory/"prepared"
            if (adapter/"result.json").exists():source=adapter/"model.pt"
            else:source,_=policy.attach_or_expand(parent,adapter,probe_files,active,cfg)
        if experiment["kind"]=="contact":
            from .contact_search import ACTIVE, calibrated_plan, Unavailable
            active=ACTIVE
            if (rollout_dir/"plan.json").exists():
                plan=read(rollout_dir/"plan.json")
                source=directory/"prepared/model.pt" if plan["kind"]=="contact" else parent
                if plan["kind"]=="phase" and (directory/"zero/result.json").exists():
                    source=directory/"zero/model.pt"
                    assert read(source.parent/"result.json")["parent"]==sha(parent)
                assert plan["parent"]==sha(source) and plan["names"]==names
                if plan["kind"]=="contact":
                    assert sha(source.parent/"result.json")==plan["calibration_sha"]
                    if "procedure_sha" in plan:
                        recipe_file=directory/"contact_procedure.json"
                        assert sha(recipe_file)==plan["procedure_sha"]
                        assert read(recipe_file)["parent"]==sha(parent)
            else:
                try:
                    source,plan=calibrated_plan(root,parent,directory,names,probes,index,seed+111,cfg,config,
                                                depth=experiment["action"]=="approach_depth")
                except Unavailable as exc:
                    # Preserve the frozen batch, with independent fresh on-policy signs.
                    print("CONTACT FALLBACK",str(exc),flush=True)
                    active=WINDOWS["entry"]
                    if (directory/"zero/result.json").exists():
                        source=directory/"zero/model.pt"
                        zero_meta=read(source.parent/"result.json")
                        assert zero_meta["parent"]==sha(parent) and zero_meta["sha"]==sha(source)
                    elif not hasattr(policy.load(parent),"focus_inputs"):
                        source,_=policy.attach_or_expand(parent,directory/"zero",probe_files,active,cfg)
                    plan=learner.phase_plan(root,source,probe_files,"entry","timing",active,index,
                                            rollout_dir,seed+111,names,probes,config,"phase")
            active=plan["window"]
            experiment=dict(experiment,kind=plan["kind"],action=plan["action"])
            if "seat_strategy" in plan:
                experiment["seat_strategy"]=plan["seat_strategy"]
        elif (rollout_dir/"plan.json").exists():
            plan=read(rollout_dir/"plan.json")
            assert plan["parent"]==sha(source) and plan["names"]==names
        else:plan=learner.phase_plan(root,source,probe_files,experiment["phase"],experiment["action"],active,index,
                                     rollout_dir,seed+111,names,probes,config,experiment["kind"])
        assert sha(rollout_dir/"design.npz")==plan["basis_sha"]
        jobs=simulator.train_jobs(source,names,rollout_dir,plan["seed"],plan["phase"],
                                  basis=rollout_dir/"design.npz",key=plan["key"],sd=plan["sd"],
                                  window=plan["window"],paired=True)
        rows=simulator.run_trials(source,jobs,config.workers,guard,root)
        recovery=_recovery(root,index,source,probes,rows,jobs,plan,guard,config)
        guard.wait(root)
        if (rollout_dir/"candidate/result.json").exists():
            candidate=rollout_dir/"candidate/model.pt";meta=read(candidate.parent/"result.json")
        else:candidate,meta=learner.phase_update(root,source,rollout_dir,rows,plan,cfg,max_steps=selected_steps,
                                                 check_resources=lambda:guard.wait(root))
    record=dict(round=index,phase=experiment["phase"],action=experiment["action"],kind=experiment["kind"],
                parent=sha(parent),experiment=experiment,recovery=recovery,**{k:meta[k] for k in (
                    "changed_pairs","aligned","training_completions","rollouts","logp_verified","kl","raw_kl",
                    "step_scale","status","demo_frames","recovery_labels","weight_updates","optimization_step_limit",
                    "optimization_stop","effective_sample_fraction","policy_gain","historical_objective",
                    "local_reference_count") if k in meta})
    if experiment["kind"]=="contact" or experiment.get("matched_round"):
        from .contact_search import pair_report
        reference=None
        if experiment.get("matched_round"):
            reference=read(root/"rounds"/f"round_{experiment['matched_round']:06d}"/"result.json")["train_comparison"]
        record["train_comparison"]=pair_report(rows,reference)
        write(directory/"comparison.json",record["train_comparison"],immutable=True)
        print("TRAIN COMPARISON",record["train_comparison"]["totals"],flush=True)
    if state.get("reference_start") and candidate and meta.get("logp_verified"):
        # Only a phase and action can cross runs. No evaluation reports or weights.
        from .recipes import publish
        recipe=publish(root,experiment,rows)
        if recipe:
            record["portable_recipe"]=recipe
            print("TRAIN RECIPE",recipe,flush=True)
    promoted=False;onward=state["best"];onward_report=state["best_dev"]
    if candidate and config.rule_based:
        from . import progression
        save_state(root,state,"training_check",candidate=sha(candidate))
        promoted,onward,onward_report=progression.review(
            root,directory,manifest,state,record,parent,candidate,seed+293,config,guard,_dev)
        print("RULE CHECK",index,record["rule_decision"],record.get("training_check"),flush=True)
    elif candidate:
        save_state(root,state,"candidate_evaluation",candidate=sha(candidate))
        report=_dev(candidate,root,manifest,config,guard)
        delta=rules.changes(state["best_dev"],report)
        record.update(candidate=str(candidate),development=report,**delta)
        working_report=state.get("working_dev",state["best_dev"])
        record["stage_gain"]=any(c>p for p,c in zip(working_report["stage_progress"],report["stage_progress"]))
        promoted=rules.promote(state["best_dev"],report)
        if promoted or (report["completed"]>=config.goal_dev and config.dev_cases==24):
            # Independent broad development is checked on promising candidates,
            # even when a small-set validation tie could conceal different cases.
            ext=simulator.evaluate(candidate,manifest["extended"],"extended",root,config.workers,guard,
                                   count=config.extended_cases)
            record["extended"]=ext
            prev=state.get("best_extended")
            if state.get("reference_start"):
                from .reference import eligible
                promoted=eligible(report,ext,state["best_dev"],prev)
                if not promoted:
                    record["reference_gate_rejected"]=True
            if config.feedback and prev is not None and ext["completed"] < prev["completed"]:
                promoted=False
                record["extended_rollback"]=True
            if state.get("reference_start"):
                broad_gain=promoted
            else:
                broad_gain=prev is None or rules.promote(prev,ext)
            if broad_gain:
                state["best_extended"]=ext
                state["broad_model"]=str(candidate)
        if promoted:
            state["best"]=str(candidate);state["best_dev"]=report
            state["branch_age"]=0
            onward=str(candidate);onward_report=report
        else:
            # A small, physically meaningful side-branch can get at most
            # two additional trials. The strongest complete model is preserved.
            if record.get("extended_rollback"):
                state["branch_age"]=0
            elif warmup and rules.continue_warmup(state["best_dev"],working_report,report):
                onward=str(candidate);onward_report=report
                state["branch_age"]=0
            elif (rules.keep_branch(state["best_dev"],report) or (
                    report["completed"]==state["best_dev"]["completed"] and
                    meta.get("aligned",0)==count and meta.get("changed_pairs",0)>0)) and state["branch_age"]<2:
                state["branch_age"]+=1
                onward=str(candidate);onward_report=report
            else:
                state["branch_age"]=0
        state["dev_target_met"]=bool(state["best_dev"]["count"]==24 and state["best_dev"]["completed"]>=config.goal_dev)
    if not candidate and state.get("exploratory_parent",{}).get("round")!=index:
        onward=state["working"]
        onward_report=state.get("working_dev",state["best_dev"])
    if scheduled and record.get("rollouts",0)>0:
        prior=state.get("batch_progress",{})
        completed=prior.get("completed_batches",0) if prior.get("start_round")==schedule["start_round"] else 0
        completed+=1
        block,offset=divmod(completed-1,schedule["batches_per_block"])
        progress=dict(start_round=schedule["start_round"],completed_batches=completed,
                      block=block+1,batch_in_block=offset+1,batches_per_block=schedule["batches_per_block"],
                      optimization_steps=record.get("weight_updates",0),optimization_step_limit=max_steps)
        record["batch_progress"]=progress
        state["batch_progress"]=progress
    if state.get("exploratory_parent",{}).get("round")==index:
        record["exploratory_parent"]=state.pop("exploratory_parent")
        state["branch_age"]=0
        onward=state["best"]
        onward_report=state["best_dev"]
    record.update(promoted=promoted,next_model=onward)
    write(directory/"result.json",record,immutable=True)
    state["working"]=onward
    state["working_dev"]=onward_report
    state["rounds"]=index
    state["history"].append(record)
    state["updates"]=sum("candidate" in r for r in state["history"])
    save_state(root,state,"round_complete")
    if "batch_progress" in record:
        print("BATCH",record["batch_progress"],flush=True)
    return state


def final_check(root,state,manifest,config,guard):
    # Explicit opt-in final benchmark. Independent fresh evaluation is never
    # used for choosing training cases, reward or step sizes.
    candidate=Path(state.get("broad_model",state["best"]))
    fixed=simulator.evaluate(candidate,manifest["fixed"],"fixed",root,config.workers,guard)
    state["fixed"]=fixed
    if fixed["completed"]>=108:
        fresh=simulator.evaluate(candidate,manifest["fresh"],"fresh",root,config.workers,guard)
        state["fresh"]=fresh
        state["target_met"]=bool(fresh["checkpoint_sha256"]==fixed["checkpoint_sha256"] and fresh["completed"]>=108)
    save_state(root,state,"final_checked")


def run(root,config,rounds,*,verify=False,schedule=None,continuous=False,reference_22=False):
    root.mkdir(parents=True,exist_ok=True)
    adaptive = os.environ.get("K1_AUTO_ADAPTIVE") == "1"
    limit=1 if reference_22 else (4 if adaptive else config.workers)
    baseline_source=None
    if config.rule_based:
        limit=int(os.environ.get("K1_RULE_WORKERS","1"))
        if not 1<=limit<=8 or (not adaptive and limit!=1):
            raise ValueError("K1_RULE_WORKERS may select 1–8 workers in adaptive mode")
        baseline_source=os.environ.get("K1_BASELINE_RUN")
    guard=ResourceGuard(limit,adaptive=adaptive)
    with (root/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (root/"STOP").exists() or not (baseline_source and (root/"initial/result.json").exists()):
            guard.wait(root)
        cfg,manifest,parent=init(root,config)
        if config.rule_based:
            from .axis_training import for_schedule
            config=for_schedule(root,config,os.environ.get("K1_RULE_WARMUP_ROUNDS"))
            print("ACTION WARMUP",config.warmup_max,"FOCUSED TRAINING FROM",config.warmup_max+1,flush=True)
            print("RULE-BASED SIMULATOR WORKER LIMIT",limit,flush=True)
        reference_reports=None
        if reference_22:
            from .reference import bootstrap
            parent,reference_reports=bootstrap(root,cfg,manifest)
        if (root/"state.json").exists():
            state=read(root/"state.json")
            if bool(state.get("reference_start"))!=reference_22:
                raise ValueError("Use a separate directory for the reference actor")
        else:
            report=reference_reports["development"] if reference_22 else retry_transient(
                lambda:_dev(parent,root,manifest,config,guard,baseline_source=baseline_source),root,guard)
            state=dict(rounds=0,updates=0,working=str(parent),best=str(parent),best_dev=report,
                       baseline_dev=report,working_dev=report,best_extended=None,broad_model=str(parent),branch_age=0,
                       history=[],dev_target_met=False,target_met=False)
            if reference_22:
                state.update(reference_start=sha(parent),best_extended=reference_reports["extended"],
                             dev_target_met=report["completed"]>=config.goal_dev)
            save_state(root,state,"initialized")
        schedule_file=root/"batch_schedule.json"
        active_schedule=read(schedule_file) if schedule_file.exists() else None
        if schedule is not None:
            size,steps=schedule
            if active_schedule is None or (active_schedule["batches_per_block"],active_schedule["optimization_steps"])!=schedule:
                start=state["rounds"]+1
                # A committed candidate belongs to its original optimization schedule.
                if (root/"rounds"/f"round_{start:06d}"/"train/candidate/result.json").exists():start+=1
                active_schedule=dict(start_round=start,batches_per_block=size,optimization_steps=steps)
                write(schedule_file,active_schedule)
            print("BATCH SCHEDULE",active_schedule,flush=True)
        round_indices=count() if rounds is None else range(rounds)
        for _ in round_indices:
            if (root/"STOP").exists():break
            if not continuous and (state["target_met"] or (state["dev_target_met"] and not config.final_goal and not verify)):break
            try:
                state=retry_transient(lambda:run_round(root,state,manifest,cfg,config,guard,active_schedule),root,guard)
            except Exception as exc:
                save_state(root,state,"error",error=f"{type(exc).__name__}: {exc}")
                raise
            if config.final_goal and state["rounds"]%config.fixed_interval==0 and state["dev_target_met"]:
                final_check(root,state,manifest,config,guard)
        return state

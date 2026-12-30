"""The upper controller's deterministic, inspectable decisions.

Failure classification is based on fresh, unperturbed training probes.
Policy gradients are calculated separately from fresh exploratory pairs.
"""
from collections import Counter
import numpy as np

from .settings import FAMILIES, WINDOWS


def valid_dose(row):
    return (55<=row["caught_ml"]<=85 and row["spilled_ml"]<=8
            and not row["tipped"] and row["overflow_ml"]<=0)


def ready_for_entry(row):
    # Water lost after approach starts belongs to a later failure. Old
    # receipts without an entry sample use their available meter summary.
    return valid_dose(row.get("dose_at_entry",row))


def failure(row, *, focused=False):
    if row.get("completion"):
        return "success"
    if row.get("early_stop") == "detector":
        return "perception"
    if not row.get("opened") or not row.get("separated"):
        if row.get("grasp_contact_fraction",1.)<.1:return "grasp"
        return "opening" if row.get("steps", 0) >= 500 else "grasp"
    if focused:
        if not ready_for_entry(row):
            return "pour"
    else:
        if row.get("early_stop") in ("spill", "overflow", "tipped") and row.get("steps", 0) < 1450:
            return "pour"
        if not 55 <= row.get("caught_ml", 0) <= 85 and row.get("steps", 0) < 1750:
            return "pour"
    if row.get("seat") is None:
        return "entry"
    if not row.get("coupled", False):
        evidence = row.get("evidence") or {}
        if evidence.get("turned_in_contact") or evidence.get("released_ticks", 0) >= 50:
            return "seal"
        return "turn"
    if not focused and (not 55<=row.get("caught_ml",0)<=85 or row.get("spilled_ml",0)>8):
        return "pour"
    return "release"


def focused_failure(row):
    """Respect the physical order when choosing a time-local correction."""
    return failure(row,focused=True)


def classify(rows, *, focused=False):
    identify=focused_failure if focused else failure
    return dict(Counter(identify(row) for row in rows))


def use_warmup(history, index, config, adapted):
    if adapted or index > config.warmup_max or any(r["kind"] in ("phase","global") for r in history):
        return False
    if index <= config.warmup_min:
        return True
    recent = history[-config.stagnation:]
    if config.feedback:
        return any(r.get("promoted") for r in recent)
    return any(r.get("promoted") or r.get("stage_gain") or r.get("changed_pairs",0) for r in recent)


def choose_action_warmup(frontier):
    """Use the signed training outcomes already available to guide the next batch."""
    counts=Counter(row["failure"] for row in frontier)
    phase=max(FAMILIES,key=lambda name:counts[name]) if counts else "entry"
    if not counts[phase]:
        phase="entry"
    return dict(kind="action_dapg",phase=phase,action=FAMILIES[phase][0],counts=dict(counts),
                reason="fresh paired training with recent signed training outcomes")


def choose_experiment(probes, history, index, *, warmup=False, feedback=False, focus_phase=None, focused=False):
    """Pick the most material failure, while retaining exploration of other hypotheses."""
    counts = classify(probes,focused=focused)
    recent = history[-12:]
    used = Counter(item.get("phase") for item in recent)
    valid = [p for p in FAMILIES if counts.get(p, 0)]
    phase = max(valid, key=lambda p: (counts[p] / (1 + .25 * used[p]), counts[p])) if valid else "entry"
    if focus_phase is not None:
        if not feedback or warmup or focus_phase not in valid:
            raise ValueError("Unobserved continuation phase")
        phase=focus_phase
    # An unsuccessful strategy is downweighted. Never infer prevalence from
    # the deliberately failure-weighted training batch.
    tries = [r for r in recent if r.get("phase") == phase]
    actions = FAMILIES[phase]
    if phase == "entry":
        identify=focused_failure if focused else failure
        scores = [r.get("axis_scores", {}) for r in probes if identify(r) == "entry"]
        if scores:
            axes = {a: float(np.median([s.get(a, 0.) for s in scores])) for a in actions}
        else:
            axes = {a: 0. for a in actions}
    else:
        axes = {a: 0. for a in actions}
    attempted = Counter(r.get("action") for r in tries)
    action = max(actions, key=lambda a: (axes[a] / (1+attempted[a]), -attempted[a], -actions.index(a)))
    if warmup:
        return {"kind": "action_dapg", "phase": phase, "action": action,
                "reason": "BC warmup using fresh correlated action exploration", "counts": counts}
    stalled = [r for r in tries[-2:] if not r.get("promoted", False)]
    if feedback:
        local = [r for r in history if r["kind"] == "phase" and r["phase"] == phase]
        if not focused and focus_phase is None and sum(r["kind"] in ("phase","global") for r in history) % 5 == 4:
            return dict(kind="global", phase=phase, action="discover", counts=counts,
                        reason="full-network search after four focused experiments")
        # Compare distinct directions before repeating a failed recipe.
        failures = {r["action"] for r in local[-2:] if not r.get("promoted")}
        if phase in ("entry","opening","return"):
            actions = (*actions, "timing")
        available = [a for a in actions if a not in failures]
        reason="training probes and recent phase outcomes"
        if available:
            action = max(available, key=lambda a: (axes.get(a,0.), -actions.index(a)))
        elif focused:
            action="discover"
            reason="both recent alternatives were rejected; sample a new phase-local direction"
        if len(local)>=2 and all(not r.get("promoted") for r in local[-2:]):
            if not any(r.get("changed_pairs") for r in local[-2:]):
                action = "timing" if "timing" in available else "discover"
            elif phase=="entry" and "tilt" in available:
                action = "tilt"
        return dict(kind="phase", phase=phase, action=action, counts=counts,
                    reason=reason, excluded=sorted(failures),
                    axis_medians=axes)
    if index % 5 == 4:
        # Periodic unrestricted parameter search avoids confining learning to
        # the known phase/action dictionary.
        return {"kind": "global", "phase": phase, "action": "discover",
                "reason": "periodic full-network parameter direction", "counts": counts}
    if len(stalled) >= 2 and all(r.get("changed_pairs", 0) == 0 for r in stalled):
        return {"kind": "phase", "phase": phase, "action": "discover",
                "reason": "no success contrast; search a new action direction/window", "counts": counts}
    return {"kind": "phase", "phase": phase, "action": action,
            "reason": "dominant first failure and evidence from physical state", "counts": counts}


def follow_stage_gain(experiment, state, probes, identity):
    """Use a bounded branch to consolidate a prerequisite on fresh train probes.

    Aggregate validation progress only qualifies a temporary branch. Training
    scenes, action choices and gradients come from that branch's own rollouts.
    """
    if (state.get("reference_start") or state.get("exploratory_parent")
            or state["working"]==state["best"] or not 1<=state.get("branch_age",0)<=2
            or not state["history"] or experiment.get("matched_round")
            or experiment["kind"] not in ("phase","global")):
        return experiment
    last=state["history"][-1]
    report=state["working_dev"]
    best=state["best_dev"]
    if (last.get("candidate")!=state["working"] or last.get("promoted")
            or last.get("extended_rollback") or not last.get("logp_verified")
            or last.get("development")!=report or report["checkpoint_sha256"]!=identity
            or report["count"]!=best["count"] or report["completed"]!=best["completed"]
            or report["normal"]!=best["normal"] or report["stress"]!=best["stress"]):
        return experiment
    before=best["stage_progress"][:3]
    after=report["stage_progress"][:3]
    if len(before)!=3 or len(after)!=3 or any(c<p for p,c in zip(before,after)):
        return experiment
    gained=[i for i,(p,c) in enumerate(zip(before,after)) if c>p]
    if not gained:
        return experiment

    # Prefer the next physical operation if there are multiple placements
    # failing there. Otherwise repeat the skill that is still fragile.
    targets=(("pour","opening","grasp"),("turn","seal","entry"),("release","seal","turn"))[max(gained)]
    support={phase:set() for phase in targets}
    for row in probes:
        if (not row["training_only"] or row["assisted"] or row["sign"]!=0
                or row["scene"]["split"]!="train" or not row["full_reset"] or row["parent"]!=identity):
            raise ValueError("Stage continuation needs this actor's unassisted training probes")
        phase=failure(row)
        if phase in support:
            support[phase].add(tuple(row["scene"]["placement"]))
    eligible=[p for p in targets if len(support[p])>=2]
    if not eligible:
        return experiment
    following=targets[:-1] if max(gained)==1 else targets[:1]
    phase=max(eligible,key=lambda p:(p in following,len(support[p])))
    if experiment["phase"]==phase and experiment["kind"]=="phase":
        chosen=experiment
    else:
        isolated=[r for r in probes if failure(r)==phase]
        chosen=choose_experiment(isolated,state["history"],last["round"]+1,feedback=True,
                                 focus_phase=phase)
    return dict(chosen,counts=classify(probes),continue_from=last["round"],
                supported_placements=len(support[phase]),original_phase=experiment["phase"],
                reason="preserve a prerequisite gain and target a repeated training failure")


def approach_credit(row, motion):
    """Small training-only tie breaker for unresolved entries after an in-range pour."""
    if (not row["training_only"] or row["assisted"] or row["scene"]["split"]!="train"):
        raise ValueError("Approach feedback needs an unassisted training trace")
    if (row["completion"] or row["seat"] is not None or row["failure"]!="entry"
            or not 55<=row["caught_ml"]<=85 or row["spilled_ml"]>8 or row["tipped"]
            or row["overflow_ml"]>0):
        return None
    samples=motion[(motion[:,0]>=1600)&(motion[:,0]<1700),1:4]
    if len(samples)<3 or not np.isfinite(samples).all():
        return None
    distance=np.linalg.norm(samples,axis=1)
    return float(np.exp(-np.median(distance)/3.))


def approach_contrast(credits):
    """A physical completion or seat always keeps its original advantage."""
    plus,minus=credits
    return 0. if plus is None or minus is None else float(plus-minus)


def pair_confidence(effects, changed):
    effects = np.asarray(effects, dtype=float)
    if effects.ndim != 2 or not len(effects):
        raise ValueError("Missing paired effects")
    total = effects.sum(axis=0)
    aligned = int(np.count_nonzero((total-effects) @ total > 0.))
    # Generalize the original 8-pair rule to a requested pair count.
    if aligned < len(effects):
        scale = .5
    elif changed >= max(1, len(effects)//4):
        scale = 1.
    else:
        scale = .75
    return aligned, scale


def changes(parent, candidate):
    old, new = set(parent["successful_ids"]), set(candidate["successful_ids"])
    return {"gained": sorted(new-old), "lost": sorted(old-new), "net": len(new)-len(old)}


def stage_progress(rows):
    """Counts for side-branch continuation. Final success still decides promotion."""
    return (sum(r.get("opened", False) for r in rows),
            sum(r.get("seat") is not None for r in rows),
            sum(r.get("coupled", False) for r in rows),
            sum(r.get("completion", False) for r in rows))


def promote(parent, candidate):
    if parent["count"] != candidate["count"]:
        raise ValueError("Evaluation sizes differ")
    return (candidate["completed"] > parent["completed"]
            and candidate["normal"] >= parent["normal"]
            and candidate["stress"] >= parent["stress"])


def stalled_alternative(history,champion,development,extended):
    """One extra on-policy try for a narrow gain rejected on wider coverage.

    No held-out scene samples or individual labels are selected. The ordinary
    promotion threshold still applies to any descendant of the side branch.
    """
    if len(history)<8 or not extended or any(r.get("promoted") for r in history[-8:]):
        return None
    tried={r.get("parent") for r in history}
    for record in reversed(history):
        if not (record.get("extended_rollback") and record.get("parent")==champion
                and record.get("kind")=="phase" and record.get("phase")=="entry"
                and record.get("logp_verified") and record.get("rollouts",0)>=8
                and record.get("aligned")==record["rollouts"]//2 and record.get("changed_pairs",0)>=2):
            continue
        small=record["development"]
        broad=record["extended"]
        if (small["checkpoint_sha256"]==broad["checkpoint_sha256"]
                and small["checkpoint_sha256"] not in tried
                and small["count"]==24 and broad["count"]==extended["count"]==48
                and promote(development,small) and 0<extended["completed"]-broad["completed"]<=2):
            return record
    return None


def keep_branch(parent, candidate):
    if candidate["completed"] < parent["completed"]-1:
        return False
    # A transient decline in completion can be explored for a bounded cycle
    # when a prerequisite has measurably improved (historical grip4 case).
    return any(c > p for p, c in zip(parent["stage_progress"][:3], candidate["stage_progress"][:3]))


def continue_warmup(champion,working,candidate):
    """Permit cumulative BC warmup, with a rollback on a material regression."""
    if candidate["completed"]<champion["completed"]-1:return False
    if candidate["completed"]<working["completed"]-1:return False
    # The opening prerequisite is the broadest indicator during initial BC.
    if candidate["stage_progress"][0]<working["stage_progress"][0]-2:return False
    return True


APPROACH = (1536, 1552, 1576, 1592)


def window(experiment, index):
    a,b,c,d = WINDOWS[experiment["phase"]]
    if (experiment.get("matched_round") or experiment.get("approach_only")) and experiment["phase"]=="entry" and experiment["action"]=="timing":
        # Test the approach while the wrist is still descending. A short
        # envelope avoids mixing in the subsequent thread rotation.
        return APPROACH
    if experiment["action"] == "discover" and experiment["kind"] == "phase":
        # Reversible, bounded shift of an existing phase. The generated
        # envelope is added with zero weights, preserving the parent exactly.
        shift = (-24, 24, -40, 40)[index % 4]
        shift=max(-a,min(2780-d,shift))
        return tuple(v+shift for v in (a,b,c,d))
    return a,b,c,d

"""Learn which interventions expose a repeatable contrast on this BC actor's train data."""
from collections import defaultdict, Counter
from .storage import read, sha
from .rules import failure

DIRECTIONS=("center","depth","tilt")


def contrast(a,b):
    """A response is useful for exploration, not evidence of a better checkpoint."""
    scene=a["scene"]
    if (a["sign"]!=1 or b["sign"]!=-1 or a["parent"]!=b["parent"]
            or a["source"]!=b["source"] or scene!=b["scene"] or a["seed"]!=b["seed"]
            or scene["split"]!="train" or not scene["placement"]
            or any(not r["training_only"] or r["assisted"] or not r["full_reset"]
                   or r["stress"]!=("disturbance" in scene) for r in (a,b))
            or not a["parameter"] or a["parameter"]!=[-x for x in b["parameter"]]
            or not any(a["parameter"])):
        raise ValueError("Not a matched training intervention")
    changed=(a["seat"] is None)!=(b["seat"] is None)
    contrast=a["completion"]!=b["completion"]
    # Ignore upstream failures for purposes of positive credit, but retain
    # them in the denominator. Never learn a direction or sign from this count.
    relevant=changed and any(failure(r)=="entry" for r in (a,b))
    return dict(placement=tuple(scene["placement"]),stress=a["stress"],
                seat_change=changed,completion_change=contrast,
                entry_response=relevant,entry_finish=relevant and contrast)


def collect(root, history, identity, manifest):
    """Read only paired trial files and plans. No validation row enters the estimator."""
    allowed={s for pair in manifest['training'] for s in pair}
    for h in history:
        if (h.get("parent")!=identity or h.get("kind")!="phase" or h.get("phase")!="entry"
                or h.get("action") not in DIRECTIONS):
            continue
        directory=root/"rounds"/f"round_{h['round']:06d}"
        data=directory/"train"
        plan=read(data/"plan.json")
        decision=read(directory/"decision.json")
        if (decision["parent"]!=identity or not plan["training_only"] or plan["phase"]!="entry"
                or plan["action"]!=h["action"] or plan["kind"]!="phase"
                or not set(plan["names"])<=allowed or sha(data/'design.npz')!=plan["basis_sha"]):
            raise ValueError("Training recipe identity changed")
        if plan["parent"]!=identity:
            adapter=directory/'prepared'
            info=read(adapter/'result.json')
            if (info["parent"]!=identity or info["weight_updates"]!=0 or not info["training_only"]
                    or info["sha"]!=plan["parent"] or sha(adapter/'model.pt')!=plan["parent"]):
                raise ValueError("Unverified adapter")
        for i,name in enumerate(plan["names"]):
            pair=[]
            for sign in (1,-1):
                file=data/f"{i:02d}_{sign}.json"
                row=read(file)
                if (row['source']!=name or row['seed']!=plan['seed']+i or row['parent']!=plan['parent']
                        or row['scene']!=read(name)['scene'] or row['data']!=sha(file.with_suffix('.npz'))):
                    raise ValueError(f"Invalid paired evidence {file}")
                pair.append(row)
            yield dict(contrast(*pair),action=plan["action"],batch=h['round'])


def summarize(pairs):
    """Balance repeated placements within each disturbance condition and recipe."""
    groups=defaultdict(lambda: defaultdict(list))
    for item in pairs:
        groups[(item['action'],item['stress'])][item['placement']].append(item)
    result={}
    for (action,stress),layouts in groups.items():
        trials=[r for rows in layouts.values() for r in rows]
        rounds=sorted({r['batch'] for r in trials})
        metrics={key:sum(bool(r[key]) for r in trials)
                 for key in ('seat_change','completion_change','entry_response','entry_finish')}
        # Two training epochs must exhibit the effect. Deduplicate placements
        # in each epoch so repeating one easy layout cannot raise its influence.
        rates=[]
        for subset in (rounds[:len(rounds)//2],rounds[len(rounds)//2:]):
            votes=[]
            for cases in layouts.values():
                values=[(int(row['entry_response'])+int(row['entry_finish']))/2
                        for row in cases if row['batch'] in subset]
                if values:
                    votes.append(sum(values)/len(values))
            rates.append(dict(layouts=len(votes),response=sum(votes)/len(votes) if votes else 0.))
        result.setdefault(action,{})['stress' if stress else 'normal']=dict(
            pairs=len(trials),layouts=len(layouts),rounds=rounds,epochs=rates,**metrics)
    return result


def prioritize(experiment, evidence, probes):
    """Rank train sensitivity only; the new paired batch determines the policy step."""
    counts=Counter('stress' if row['stress'] else 'normal' for row in probes if failure(row)=='entry')
    if sum(counts.values())<2:
        return experiment
    scores={}
    for action,groups in evidence.items():
        if action not in DIRECTIONS or action in experiment.get('excluded',[]):continue
        if any(group not in groups or len(groups[group]['rounds'])<4 or
               any(v['layouts']<4 or v['response']<=0 for v in groups[group]['epochs'])
               for group in counts):
            continue
        scores[action]=sum(n*min(v['response'] for v in groups[group]['epochs'])
                           for group,n in counts.items())/sum(counts.values())
    if len(scores)<2:
        return experiment
    winner=max(scores,key=scores.get)
    if sum(x==scores[winner] for x in scores.values())>1:
        return experiment
    return dict(experiment,action=winner,probe_mix=dict(counts),paired_support=evidence,
                paired_scores=scores,prior_action=experiment['action'],
                reason="retest a repeatable train contrast with fresh opposite perturbations")


def suggest(root, state, manifest, experiment, probes, identity, cfg):
    if (experiment["kind"]!="phase" or experiment["phase"]!="entry" or
            experiment["action"] not in DIRECTIONS or experiment.get("matched_round")
            or experiment.get("continue_from") or experiment.get("paired_recipe")
            or state.get("reference_start") or state["working"]!=state["best"]):
        return experiment
    recent=state["history"][-cfg.stagnation:]
    if len(recent)<cfg.stagnation or any(h.get("promoted") or
            h.get("experiment",{}).get("paired_scores") for h in recent):
        return experiment
    if any(not r["training_only"] or r["scene"]["split"]!="train" or r["assisted"]
           or r["parent"]!=identity or r["sign"] or not r["full_reset"] for r in probes):
        raise ValueError("Invalid training context")
    if len({tuple(r["scene"]["placement"]) for r in probes if failure(r)=="entry"})<2:
        return experiment
    evidence=summarize(collect(root,state["history"],identity,manifest))
    # The ordinary chooser excludes two failed directions. With three
    # directions this leaves no comparison. During a stalled retest, keep the
    # most recent same-actor attempt on cooldown and reopen the older one.
    previous=next((h['action'] for h in reversed(state['history']) if h.get('parent')==identity
                   and h.get('phase')=='entry' and h.get('kind')=='phase'),None)
    eligible=dict(experiment,excluded=[previous] if previous in DIRECTIONS else [])
    choice=prioritize(eligible,evidence,probes)
    if choice is eligible:
        return experiment
    return dict(choice,previous_exclusions=experiment.get('excluded',[]),actor_scope=identity)

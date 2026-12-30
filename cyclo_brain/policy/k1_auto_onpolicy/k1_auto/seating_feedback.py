"""Choose a contact experiment using paired training results from the same run."""
from .storage import read,sha

DEPTH="sustained_descent_v1"
COMBINED="four_window_v1"
TRIALS=(("descent_95",DEPTH),("staged_control_95",COMBINED))


def paired_effect(control,trial):
    """Count wins and losses by independent placement, never by sign alone."""
    if len(control)!=len(trial) or not control or len(control)%2:
        raise ValueError("Incomplete contact comparison")
    deltas={}
    for i in range(0,len(control),2):
        a,b=control[i:i+2],trial[i:i+2]
        for pair in (a,b):
            p,q=pair
            if (p["sign"],q["sign"])!=(1,-1) or p["parent"]!=q["parent"]:
                raise ValueError("Unmatched actor or signs")
            if any(not t["training_only"] or t["assisted"] or not t["full_reset"]
                   or t["scene"]["split"]!="train" for t in pair):
                raise ValueError("Only autonomous training pairs can guide contact search")
        key=(a[0]["source"],a[0]["seed"],a[0]["scene"])
        if any((r["source"],r["seed"],r["scene"])!=key for r in (*a,*b)):
            raise ValueError("Training conditions differ")
        placement=tuple(a[0]["scene"]["placement"])
        if placement in deltas:
            raise ValueError("Repeated layout in paired comparison")
        deltas[placement]=sum(r["completion"] for r in b)-sum(r["completion"] for r in a)
    return dict(layouts=len(deltas),extra=sum(deltas.values()),
                better=sum(v>0 for v in deltas.values()),worse=sum(v<0 for v in deltas.values()))


def choose(evidence,default):
    """A failed depth experiment triggers the combined alternative and vice versa."""
    if not evidence:
        return default
    credible={k:t for k,t in evidence.items() if t["layouts"]>=4}
    if not credible:
        return default
    winning=[k for k,t in credible.items() if t["extra"]>=2 and t["better"]>=t["worse"]+2]
    if winning:
        return max(winning,key=lambda k:(credible[k]["extra"],-credible[k]["worse"],k==default))
    if len(credible)==1:
        return COMBINED if DEPTH in credible else DEPTH
    return max(credible,key=lambda k:(credible[k]["extra"],-credible[k]["worse"],k==default))


def local_evidence(root,identity):
    """Read a complete local pilot only after its immutable paired report is committed."""
    base=root/"interventions"
    control=base/"early_control_95"
    if not any((base/name/"comparison.json").is_file() for name in ("descent_95","staged_control_95")):
        return {}
    layouts={name for pair in read(root/"scenes.json")["training"] for name in pair}
    def collect(directory):
        train=directory/"train"
        plan=read(train/"plan.json")
        if not plan["training_only"] or not set(plan["names"])<=layouts:
            raise ValueError("Foreign training catalog")
        actor=directory/"prepared/model.pt"
        if sha(actor)!=plan["parent"] or sha(train/"design.npz")!=plan["basis_sha"]:
            raise ValueError("Pilot identity mismatch")
        rows=[]
        for i,name in enumerate(plan["names"]):
            for sign in (1,-1):
                file=train/f"{i:02d}_{sign}.json"
                row=read(file)
                if (row["parent"]!=plan["parent"] or row["source"]!=name or row["sign"]!=sign
                        or row["seed"]!=plan["seed"]+i or row["scene"]!=read(name)["scene"]
                        or row["data"]!=sha(file.with_suffix(".npz"))):
                    raise ValueError("Pilot rollout mismatch")
                rows.append(row)
        return rows
    evidence={}
    for name,strategy in TRIALS:
        folder=base/name
        if not (folder/"comparison.json").is_file():
            continue
        adapter=read(folder/"prepared/result.json")
        if adapter["parent"]!=identity:
            continue
        if adapter["weight_updates"] or not adapter.get("training_only",False):
            raise ValueError("Pilot must begin at the same unmodified training policy")
        # The velocity control had a neutral observer followed by a neutral window.
        control_meta=read(control/"prepared/result.json")
        origin=root/"rounds/round_000095/prepared"
        if (control_meta["parent"]!=sha(origin/"model.pt") or read(origin/"result.json")["parent"]!=identity
                or control_meta["weight_updates"] or read(origin/"result.json")["weight_updates"]):
            raise ValueError("Control is not a neutral extension of this actor")
        plan=read(folder/"train/plan.json")
        if plan.get("intervention",COMBINED)!=strategy:
            raise ValueError("Seat procedure mismatch")
        evidence[strategy]=paired_effect(collect(control),collect(folder))
    return evidence

def select_strategy(root,parent_sha,history,has_windows):
    """Start from train-only contrasts or alternate when a search cannot separate the signs."""
    default=COMBINED if has_windows else DEPTH
    evidence=local_evidence(root,parent_sha)
    if evidence:
        return choose(evidence,default),evidence
    last=next((h for h in reversed(history) if h.get("parent")==parent_sha
               and h.get("action")=="staged_seating" and h.get("kind")=="contact"),None)
    if not last:
        return default,{}
    last_mode=last.get("experiment",{}).get("seat_strategy")
    if last_mode not in (DEPTH,COMBINED):
        return default,{}
    if last.get("changed_pairs",0)>=2:
        return last_mode,{}
    return (COMBINED if last_mode==DEPTH else DEPTH),{}

def ready_models(root,identity,scene_sha):
    """Only same-lineage train updates with completed pilot trials can enter the normal gate."""
    evidence=local_evidence(root,identity)
    for name,strategy in TRIALS:
        delta=evidence.get(strategy)
        if not delta or delta["extra"]<2 or delta["better"]<delta["worse"]+2:
            continue
        directory=root/"interventions"/name
        train=directory/"train"
        actor=train/"candidate/model.pt"
        if not (directory/"validation.json").is_file() or not (actor.parent/"result.json").is_file():
            continue
        meta=read(actor.parent/"result.json")
        plan=read(train/"plan.json")
        if (not actor.resolve().is_relative_to(root.resolve()) or meta["sha"]!=sha(actor)
                or meta["plan"]!=sha(train/"plan.json") or meta["parent"]!=plan["parent"]
                or not meta["training_only"] or not meta["logp_verified"] or not meta["weight_updates"]
                or meta["scene"]!=scene_sha or meta["rollouts"]!=2*len(plan["names"])
                or meta["action"]!="staged_seating" or meta["kl"]>plan["max_kl"]+1e-6):
            raise ValueError("Pilot training provenance or update bound failed")
        yield actor,strategy,delta

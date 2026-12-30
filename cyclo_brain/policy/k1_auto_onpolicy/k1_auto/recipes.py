"""Transfer a direction recipe, never a model, sample, placement or validation record."""
from .storage import read, write
from .settings import FAMILIES


def suggest(root, experiment, history, parent=None):
    """A recipe may change the next direction, never the probe-selected phase."""
    if experiment["kind"]!="phase" or experiment.get("matched_round") or history and history[-1]["kind"]=="contact":
        return experiment
    phase=experiment["phase"]
    path=root.parent/"feedback_recipes"/(phase+".json")
    if not path.is_file():
        return experiment
    recipe=read(path)
    if set(recipe)!={"phase","action","procedure","training_only"} or recipe["phase"]!=phase:
        return experiment
    action=recipe["action"]
    if recipe["training_only"] is not True:
        return experiment
    if recipe["procedure"]=="paired_seating_v1" and (phase,action)==("entry","staged_seating"):
        if (parent is None or len(history)<6 or experiment.get("counts",{}).get("entry",0)<2
                or any(h.get("promoted") or h["kind"]=="contact" for h in history[-4:])):
            return experiment
        from .seating import usable
        from .policy import load
        from .storage import sha
        identity=sha(parent)
        if any(h.get("parent")==identity and h.get("action")==action for h in history[-24:]):
            return experiment
        actor=load(parent)
        if hasattr(actor,"focus_inputs") and not usable(actor):
            return experiment
        return dict(experiment,kind="contact",action=action,paired_recipe=True,
                    reason="rebuild staged seating directions from this actor's own training probes")
    if (recipe["procedure"]!="paired_phase_v1"
            or action not in FAMILIES[phase] and not (action=="timing" and phase in ("entry","opening","return"))):
        return experiment
    if (action in experiment.get("excluded",[]) or not experiment.get("counts",{}).get(phase)
            or any(h.get("experiment",{}).get("paired_recipe") for h in history[-12:] if h["phase"]==phase)):
        return experiment
    return dict(experiment,action=action,paired_recipe=True,approach_only=phase=="entry" and action=="timing",
                reason="retest a train-supported phase recipe on this actor's own on-policy batch")


def publish(root,recipe,rows):
    """Require several layout-level task contrasts on *train* before sharing a search direction."""
    phase=recipe["phase"]
    action=recipe["action"]
    if (recipe["kind"],phase,action)==("contact","entry","staged_seating"):
        procedure="paired_seating_v1"
    elif recipe["kind"]=="phase" and (action in FAMILIES[phase] or
            action=="timing" and phase in ("entry","opening","return")):
        procedure="paired_phase_v1"
    else:
        return
    cases=set()
    for plus,minus in zip(rows[::2],rows[1::2],strict=True):
        if any(not t["training_only"] or t["assisted"] or t["scene"]["split"]!="train" for t in (plus,minus)):
            raise ValueError("Ineligible transfer data")
        if ((plus["sign"],minus["sign"])!=(1,-1) or plus["parent"]!=minus["parent"]
                or plus["seed"]!=minus["seed"] or plus["scene"]!=minus["scene"]):
            raise ValueError("Unmatched train pair")
        if plus["completion"]!=minus["completion"]:
            cases.add(tuple(plus["scene"]["placement"]))
    if len(cases)<2:
        return
    # A hint only. Every policy computes a new Jacobian, gradient and promotion decision.
    item=dict(phase=phase,action=action,procedure=procedure,training_only=True)
    write(root.parent/"feedback_recipes"/(phase+".json"),item)
    return item

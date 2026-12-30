"""CLI for an isolated, resumable BC-to-on-policy experiment."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

from .settings import Config, HOME
from .storage import read


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=["init","train","verify","status"])
    parser.add_argument("--run",default="bc_auto")
    parser.add_argument("--reference-22",action="store_true",
                        help="Opt in to the verified 22/24 actor in a separate warm-start run")
    duration=parser.add_mutually_exclusive_group()
    duration.add_argument("--rounds",type=int,help="Maximum additional rounds in this invocation")
    duration.add_argument("--until-goal",action="store_true",
                          help="Train until the configured goal is met, without a round limit")
    parser.add_argument("--batches-per-block",type=int,help="Fresh collection batches per reporting block")
    parser.add_argument("--optimization-steps",type=int,help="Maximum policy updates per collected batch, up to 80")
    parser.add_argument("--workers",type=int)
    parser.add_argument("--final-goal",action="store_true",
                        help="Continue toward both full 120-case final certifications")
    parser.add_argument("--feedback", action="store_true",
                        help="Bound BC warmup and adapt phase experiments to recent outcomes")
    parser.add_argument("--rule-based",action="store_true",
                        help="Generate new training scenes and verify each learned proposal against its actual parent")
    duration.add_argument("--continuous",action="store_true",
                          help="Preserve the champion and keep training after reaching the goal until STOP")
    args=parser.parse_args()
    if args.continuous and args.command!="train":
        parser.error("--continuous is available only for train")
    if Path(args.run).name!=args.run or args.run in (".",".."):
        parser.error("--run must be a single directory name")
    if args.until_goal and args.command!="train":
        parser.error("--until-goal is only available for train")
    if args.rounds is not None and args.rounds<1:
        parser.error("--rounds must be positive")
    schedule_requested=args.batches_per_block is not None or args.optimization_steps is not None
    if schedule_requested and (args.command!="train" or (args.batches_per_block or 0)<1 or
                               not 1<=(args.optimization_steps or 0)<=80):
        parser.error("Training schedules require both a positive --batches-per-block and --optimization-steps from 1 to 80")
    root=HOME/"runs"/args.run
    if args.reference_22 and (args.command!="train" or not args.feedback or args.run in {"bc_auto","bc_feedback"}):
        parser.error("--reference-22 requires train --feedback in an isolated run")
    if args.command!="status" and (root/"reference/model.pt").exists() and not args.reference_22:
        parser.error("This run requires --reference-22")
    if args.reference_22 and (root/"session.json").exists() and not (root/"reference/model.pt").exists():
        parser.error("Cannot change an existing BC run into a reference run")
    if args.rule_based and (args.reference_22 or args.command not in ("train","init")):
        parser.error("--rule-based requires a BC init or training run")
    if args.command=="status":
        if not (root/"state.json").exists():
            if not (root/"session.json").exists():
                print("No run state:",root);return
            session=read(root/"session.json")
            result=dict(phase="initial_bc_evaluation",expected=session["config"]["dev_cases"],
                        initial_bc=session["initial_bc"],evaluated=0,completed=0)
            if (root/"initial/result.json").exists():
                digest=read(root/"initial/result.json")["sha"]
                directory=root/"evaluation"/digest/"development"
                rows=[read(p) for p in directory.glob("*.json") if p.name.startswith(("dev_","stress_")) and
                      p.name.count(".")==1]
                result.update(evaluated=len(rows),completed=sum(r["completion"] for r in rows))
            print(json.dumps(result,ensure_ascii=False,indent=2));return
        state=read(root/"state.json")
        result={k:state.get(k) for k in ("phase","rounds","updates","best","working","dev_target_met","target_met","error","active_round","experiment","rule_branch")}
        if "rule_target" in state:
            result["rule_target"]=state["rule_target"]
        if "warmup_check" in state:
            result["warmup_check"]=state["warmup_check"]
        if (root/"batch_schedule.json").exists():
            result["batch_schedule"]=read(root/"batch_schedule.json")
            result["batch_progress"]=state.get("batch_progress")
        if (root/"warmup_schedule.json").exists():
            result["warmup_schedule"]=read(root/"warmup_schedule.json")
        result["baseline_dev"]={k:state["baseline_dev"][k] for k in ("count","completed")}
        result["best_dev"]={k:state["best_dev"][k] for k in ("count","completed","normal","stress")}
        result["last_round"]=state["history"][-1] if state["history"] else None
        print(json.dumps(result,ensure_ascii=False,indent=2));return
    import torch
    from .controller import init,run
    torch.set_num_threads(2)
    if (root/"session.json").exists():
        cfg=Config(**read(root/"session.json")["config"])
        if args.rule_based and not cfg.rule_based:
            parser.error("Start a separate run for rule-based BC")
        if args.feedback and not cfg.feedback:
            parser.error("Feedback requires a new run")
        if args.workers is not None and cfg.workers!=args.workers:
            parser.error("Resume with the run's original worker setting")
    elif args.command=="verify":
        cfg=Config(workers=args.workers or 2,probe_cases=2,pair_cases=2,warmup_pairs=2,warmup_min=1,
                   warmup_max=1,recovery_limit=1,dev_cases=2,extended_cases=2,goal_dev=2)
    else:cfg=Config(workers=args.workers or 2,final_goal=args.final_goal)
    if (args.feedback or args.rule_based) and not (root/"session.json").exists():
        if args.command not in ("train","init"):
            parser.error("Feedback requires init or train")
        cfg=replace(cfg,feedback=True,warmup_min=3,warmup_max=6,stagnation=3)
        if args.rule_based:
            cfg=replace(cfg,rule_based=True,warmup_min=8,warmup_max=8,stagnation=4)
    cfg.check()
    if args.command=="init":
        _,_,parent=init(root,cfg);print("Initial BC:",parent);return
    rounds=args.rounds
    if rounds is None and not (args.until_goal or args.continuous):
        rounds=2 if args.command=="verify" else 10
    schedule=(args.batches_per_block,args.optimization_steps) if schedule_requested else None
    state=run(root,cfg,rounds,verify=args.command=="verify",schedule=schedule,continuous=args.continuous,
              reference_22=args.reference_22)
    from .audit import verification
    verification(root,state)
    print(json.dumps({k:state[k] for k in ("rounds","updates","phase","best_dev","dev_target_met","target_met")},ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()

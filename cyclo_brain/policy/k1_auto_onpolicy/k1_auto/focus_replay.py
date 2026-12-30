"""Replay contact, pour, grip and lift updates from the regenerated axis actor."""
import contextlib
import fcntl
from pathlib import Path
import re
import tempfile
from unittest.mock import patch

from .settings import HOME, SINGLE, BC, ResourceGuard
from .lineage import workspace
from .storage import read, sha, write


def link_batch(source, dest, parent):
    plan = read(source/'plan.json')
    if not plan['training_only'] or plan['parent'] != parent:
        raise ValueError('Invalid training batch')
    dest.mkdir(parents=True, exist_ok=True)
    for file in source.iterdir():
        if file.name in ('plan.json', 'rollouts.json', 'design.npz', 'gradient_sources.json') or re.fullmatch(
                r'(?:signed)?\d+(?:_-?[01])?\.(?:npz|json)', file.name):
            link = dest/file.name
            if not link.exists():
                link.symlink_to(file.resolve())
            if link.resolve() != file.resolve():
                raise ValueError('Changed batch path')
    return plan


def update(index, source, work, parent, original_parent, expected_code):
    import torch
    from policy.direct_bc.gpu import guide_focus_align as align, guide_axis_verified as verified
    from policy.direct_bc.gpu import guide_focus_update as update_module
    from policy.direct_bc.gpu import guide_focus_pourfit, guide_focus_depthfit, guide_focus_jointfit
    from policy.direct_bc.gpu import guide_focus_gripfit, guide_focus_liftgripfit
    # Execute the original trainer when an exact, content-addressed source
    # snapshot exists. Verification still recomputes all training statistics.
    import importlib.util
    def trainer(module, digest_to_match=expected_code):
        if sha(module.__file__)==digest_to_match:
            return module
        for saved in sorted((SINGLE/'focus_20261223').glob('*.py')):
            if sha(saved)!=digest_to_match:
                continue
            spec=importlib.util.spec_from_file_location(module.__package__+'.'+saved.stem,saved)
            original=importlib.util.module_from_spec(spec)
            spec.loader.exec_module(original)
            return original
        return module

    digest = sha(parent)
    load = torch.load
    def local_load(file, *args, **kwargs):
        path = Path(file).resolve()
        if path == original_parent.resolve():
            path = parent
        if path != parent.resolve() and not path.is_relative_to(work.resolve()):
            raise ValueError(f'External actor: {path}')
        return load(path, *args, **kwargs)

    def recovery(arm, step):
        if arm != 'relative' or not 1 <= step <= 110:
            raise ValueError('Invalid recovery')
        folder = parent.parents[2]/f'run_{step:05d}'/'behavior'
        proof = read(folder.parent/'verified.json')
        if sha(folder/'model.pt') != proof['historical_sha']:
            raise ValueError('Unverified axis parent')
        for name in ('result.json','recovery'):
            origin = SINGLE/'axis_study_v1/relative'/folder.parent.name/name
            link = folder/name
            if origin.exists() and not link.exists():
                link.symlink_to(origin.resolve())
            if origin.exists() and link.resolve()!=origin.resolve():
                raise ValueError('Invalid recovery path')
        return folder

    with contextlib.ExitStack() as stack:
        stack.enter_context(patch.object(torch, 'load', local_load))
        if index>=117:
            # Cohort validation needs the original training roster only. Rebuilding
            # that roster via the old collection script loads a DAgger checkpoint.
            from policy.direct_bc.dagger import pose_position_train as study
            roster=read(study.ROOT/'plan.json')
            if not roster['training_only'] or not roster['sources'] or len(set(roster['sources']))!=len(roster['sources']):
                raise ValueError('Corrupt demonstration roster')
            stack.enter_context(patch.object(study,'plan',return_value={'sources':roster['sources']}))
        stack.enter_context(patch.object(verified,'folder',recovery))
        if index == 111:
            batches = [work/name for name in ('run_00001','broad_00001')]
            for batch in batches:
                link_batch(source.parent/batch.name,batch,digest)
            # The CLI supplied a separate string object from the loss dictionary key.
            trainer(align).fit(parent,batches,work,bytes(b'seat').decode())
            return
        plan = link_batch(source,work,digest)
        if 'path' in plan:
            if Path(plan['path']).resolve() != original_parent.resolve():
                raise ValueError('Different behavior path')
            # Keep the manifest bytes intact while resolving its path to our actor.
            read_json = update_module.s.read
            def local_read(file,*args,**kwargs):
                obj = read_json(file,*args,**kwargs)
                if Path(file).resolve() == (work/'plan.json').resolve():
                    obj['path'] = str(parent)
                return obj
            stack.enter_context(patch.object(update_module.s,'read',local_read))
        if index == 112:
            trainer(guide_focus_pourfit).fit(parent.parent,work)
        elif index in (113,114,115,118):
            trainer(guide_focus_depthfit).fit(work,{113:None,114:'rescue2',115:'rescue4',118:'latest'}[index])
        elif index == 116:
            grip=trainer(guide_focus_gripfit)
            simulator=trainer(grip.original,plan['code'])
            with patch.object(grip,'original',simulator):
                grip.fit(work)
        elif index == 117:
            trainer(guide_focus_jointfit).fit(work,'balanced')
        elif index == 119:
            trainer(guide_focus_jointfit).fit(work,'latest','stability')
        elif index == 120:
            trainer(guide_focus_liftgripfit).fit(work)
        elif index == 121:
            from policy.direct_bc.gpu import guide_focus_goal90_opening_dapg as opening
            stack.enter_context(patch.object(opening.collection,'ROOT',work.parent))
            if work.name!=digest:
                raise ValueError('Opening actor mismatch')
            opening.collection.fit(work)
            opening.fit(parent.parent)
        else:
            raise ValueError('Unknown update')


def verify(local, expected):
    import torch
    from policy.direct_bc.train import save_pt
    actual = read(local/'result.json')
    data = torch.load(local/'model.pt',map_location='cpu',weights_only=True)
    if actual['sha']!=sha(local/'model.pt') or not actual['logp_verified'] or not actual['training_only']:
        raise ValueError('Incomplete update')
    record = data['single_dapg']
    if record != {k:v for k,v in actual.items() if k!='sha'}:
        raise ValueError('Checkpoint metadata mismatch')
    if set(record)!=set(expected)-{'sha'}:
        raise ValueError(f'Unexpected fields: {set(record)^set(expected)}')
    for k,v in record.items():
        if v!=expected[k] and k!='code':
            raise ValueError(f'Changed training statistic: {k}')
    if actual['sha']==expected['sha']:
        view=local/'behavior'
        view.mkdir(exist_ok=True)
        (view/'model.pt').hardlink_to(local/'model.pt')
        write(view/'result.json',actual,immutable=True)
        return actual['sha']
    record['code']=expected['code']
    view=local/'behavior'
    view.mkdir(exist_ok=True)
    save_pt(view/'model.pt',data)
    if sha(view/'model.pt')!=expected['sha']:
        debug=local.parents[2]/'mismatch'
        debug.mkdir(exist_ok=True)
        (view/'model.pt').replace(debug/'model.pt')
        write(debug/'result.json',actual)
        raise ValueError(f"Recomputed actor differs: {actual['sha']} vs {expected['sha']}")
    write(view/'result.json',dict(record,sha=expected['sha']),immutable=True)
    return actual['sha']


def run():
    if not __debug__:raise RuntimeError('Training assertions required')
    out=workspace()
    guard=ResourceGuard(1,adaptive=True)
    with (out/'replay.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        chain=read(out/'lineage.json')
        parent=out/'run_00110/behavior/model.pt'
        prior=read(parent.parent.parent/'verified.json')
        if prior['bc']!=sha(BC) or prior['step']!=110 or prior['historical_sha']!=sha(parent):
            raise ValueError('Unverified BC lineage')
        guard.wait(out)
        import torch
        torch.set_num_threads(1)
        from . import simulator
        simulator.setup()
        for index,node in enumerate(chain['steps'][110:],111):
            if (out/'STOP').exists():return
            original=SINGLE/node['folder']
            result=original/'result.json'
            if sha(result)!=node['outcome_sha'] or node['parent']!=sha(parent):
                raise ValueError('Lineage mismatch')
            target=out/f'run_{index:05d}'
            target.mkdir(exist_ok=True)
            if not (target/'verified.json').exists():
                guard.wait(out)
                with tempfile.TemporaryDirectory(dir=target) as tmp:
                    work=Path(tmp)/node['parent']
                    work.mkdir()
                    update(index,original.parent,work,parent,SINGLE/chain['steps'][index-2]['folder']/'model.pt',
                           read(result)['code'])
                    local=work/original.name
                    actual=verify(local,read(result))
                    for name in ('model.pt','result.json','behavior'):
                        (local/name).replace(target/name)
                proof=dict(training_only=True,step=index,replay_sha=actual,historical_sha=node['sha'],
                           behavior_parent=node['parent'],bc=chain['bc'],logp_verified=True)
                write(target/'verified.json',proof,immutable=True)
                write(out/'progress.json',proof)
                print('VERIFIED FOCUS',index,node['sha'][:12],flush=True)
            parent=target/'behavior/model.pt'
            if sha(parent)!=node['sha'] or sha(target/'model.pt')!=read(target/'verified.json')['replay_sha']:
                raise ValueError('Broken replay chain')


def verify_chain(root, count=121):
    """Check every BC parent and locally regenerated actor before opening any test data."""
    chain=read(root/'lineage.json')
    bc=sha(BC)
    summary=read(BC.parent/'summary.json')
    history=chain['steps']
    if not (summary['training_only'] and summary['steps']==50000 and summary['sha']==bc==chain['bc']
            and len(history)==chain['updates']==121 and 1<=count<=len(history)):
        raise ValueError('Unexpected original BC or training schedule')
    prior=sha(root/'initial.pt')
    if prior!=chain['sensor_init']:
        raise ValueError('Changed BC adapter')
    episodes=0
    for step,entry in enumerate(history[:count],1):
        batch=root/f'run_{step:05d}'
        proof=read(batch/'verified.json')
        model=batch/'behavior/model.pt'
        local=read(batch/'result.json')
        if not (proof['bc']==bc and proof['training_only'] and proof['logp_verified']
                and entry['training_only'] and proof['step']==step and local['training_only']
                and proof['behavior_parent']==entry['parent']==prior==local['parent']
                and local['sha']==proof['replay_sha']==sha(batch/'model.pt')
                and sha(model)==proof['historical_sha']==entry['sha']
                and local.get('rollouts',local.get('training_rollouts'))==entry['episodes']
                and local['weight_updates']==1):
            raise ValueError(f'Invalid BC training chain at {step}')
        prior=entry['sha']
        episodes+=entry['episodes']
    if count==121 and (prior!=chain['goal'] or episodes!=chain['train_episodes']):
        raise ValueError('Incomplete training history')
    return dict(bc=bc,updates=count,episodes=episodes,actor=prior,training_only=True)


def measure(*, fixed_only=False):
    """Only a complete replay may open the independent simulator evaluation."""
    from . import simulator, scenes
    root=workspace()
    actor=root/'run_00121/behavior/model.pt'
    proof=read(actor.parent.parent/'verified.json')
    goal=read(root/'lineage.json')['goal']
    if sha(actor)!=goal or proof['historical_sha']!=goal or proof['bc']!=sha(BC):
        raise ValueError('Validation requires the fully reconstructed actor')
    guard=ResourceGuard(3,adaptive=True)
    write(root/'chain_audit.json',verify_chain(root),immutable=True)
    manifest=scenes.build(root,20261224)
    jobs=manifest['development']
    regular=[j for j in jobs if 'disturbance' not in j['scene']]
    disturbed=[j for j in jobs if 'disturbance' in j['scene']]
    ordered=[j for pair in zip(regular,disturbed,strict=True) for j in pair]
    if len(ordered)!=24 or len(manifest['extended'])!=48:
        raise ValueError('Unexpected evaluation size')
    batches=[('development',ordered),('extended',manifest['extended'])]
    if fixed_only:
        fixed=manifest['fixed']
        if len(fixed)!=120 or len({j['id'] for j in fixed})!=120:
            raise ValueError('Expected 120 unique benchmark trials')
        batches=[('fixed',fixed)]
    # The fourth simulator slot belongs to the continuous BC controller.
    seats=('bc_feedback/interventions/seat_v1/pilot.lock',
           'bc_feedback/interventions/descent_95/slot.lock','ref22_feedback/worker.lock')
    with contextlib.ExitStack() as stack:
        for name in seats:
            path=HOME/'runs'/name
            path.parent.mkdir(parents=True,exist_ok=True)
            lease=stack.enter_context(path.open('a'))
            fcntl.flock(lease,fcntl.LOCK_EX)
        # The concurrent BC run may still have jobs submitted before these
        # locks were acquired. Drain those jobs before reusing their slots.
        import time
        stream=HOME/'runs/bc_feedback'
        while (stream/'launcher.pid').exists():
            pid=int((stream/'launcher.pid').read_text())
            children=Path(f'/proc/{pid}/task/{pid}/children')
            if not children.exists():break
            active=0
            for child in children.read_text().split():
                proc=Path('/proc')/child
                try:
                    if b'spawn_main' in (proc/'cmdline').read_bytes() and not (proc/'wchan').read_text().startswith('anon_pipe'):
                        active+=1
                except FileNotFoundError:
                    continue
            if active<=1:break
            if (root/'STOP').exists():return
            time.sleep(3)
        for split,tests in batches:
            report=simulator.evaluate(actor,tests,split,root,guard.workers,guard)
            print('REPLAY VALIDATION',split,report['completed'],report['count'],flush=True)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--training-only',action='store_true')
    mode.add_argument('--fixed-only',action='store_true')
    args=parser.parse_args()
    if not args.fixed_only:
        run()
    if not (workspace()/'STOP').exists():
        if args.training_only:
            write(workspace()/'chain_audit.json',verify_chain(workspace()),immutable=True)
            print('BC REPLAY AUDITED',flush=True)
        else:
            measure(fixed_only=args.fixed_only)

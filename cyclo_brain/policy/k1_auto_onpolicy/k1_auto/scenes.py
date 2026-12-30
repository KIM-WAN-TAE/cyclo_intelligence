"""Train-only scene catalog and fixed, disjoint evaluation manifests."""
from pathlib import Path
import numpy as np

from .storage import read, write, sha


def _key(scene):
    return tuple(scene["placement"])


def build(root, seed, *, generated_training=False):
    """Register disjoint scene lists without consuming historical outcomes."""
    from policy.direct_bc.dagger import confirm
    from policy.direct_bc.dagger.collect import layouts
    from policy.direct_bc.dagger.stress import scenes as stress_scenes
    from policy.direct_bc import target120
    from policy.direct_bc.gpu import guide_focus_goal90_extended as extended
    from policy.common.paths import DATASET

    file = root / "scenes.json"
    if file.exists():
        return read(file)
    dev = [dict(id=("stress_" if stress else "dev_") + f"{i:02d}",
                scene=sc, seed=i, split="development")
           for stress, items in ((False, layouts()[1]), (True, stress_scenes()))
           for i, sc in enumerate(items)]
    ext_file = extended.RESERVED / "manifest.json"
    if generated_training and not ext_file.exists():
        ext,_ = extended.manifest()
    else:
        ext = read(ext_file)["jobs"]
    fixed = target120.scenes()
    fixed_jobs = [
        {k: v for k, v in target120.job(i, sc, {}, "", root, volume_min=55).items()
         if k in ("id", "scene", "seed", "split")}
        for i, sc in enumerate(fixed)
    ]
    ext_jobs = [dict(id=f"extended_{i:03d}", scene=j["scene"],
                     seed=j["policy_seed"], split="development")
                for i,j in enumerate(ext)]
    blocked = confirm.reserved() | {_key(j["scene"]) for j in dev+ext_jobs+fixed_jobs}
    blocked.update(tuple(r["placement"]) for r in read(DATASET/"manifest.json")["files"])
    if generated_training:
        blocked.update(confirm.forbidden())
        data=[]
        for i in range(6):
            new=confirm.generate(seed+20000+i,blocked)
            for entry in new:
                scene=entry["scene"]
                blocked.add(_key(scene))
                data.append(dict(scene,split="train",id=f"rule_{i}_{scene['id']}"))
        training_checks=confirm.generate(seed+30000,blocked)
        for entry in training_checks:
            blocked.add(_key(entry["scene"]))
        # Sampling below excludes only pre-existing evaluation or training
        # placements. Generated training scenes have already been reserved.
        blocked.difference_update(map(_key,data))
        origin={"training_generator_sha":sha(confirm.__file__),"training_generator_seed":seed+20000}
    else:
        archive=Path("outputs/dagger_20261221/expanded/plan_0000.json")
        data=read(archive)["scenes"]
        origin={"archive_sha":sha(archive)}
    catalog, spots = [], set()
    for a,b in zip(data[::2], data[1::2], strict=True):
        if a.get("split") != "train" or b.get("split") != "train":
            continue
        if a.get("hand") != "left" or b.get("hand") != "left":
            continue
        if _key(a) != _key(b) or "disturbance" in a or "disturbance" not in b:
            continue
        if _key(a) in blocked or _key(a) in spots:
            continue
        spots.add(_key(a))
        number = len(catalog)
        paths = []
        for flag, sc in enumerate((a, b)):
            path = root / "scenes" / f"{number:05d}_{flag}.json"
            write(path, {"scene": sc, "training_only": True}, immutable=True)
            paths.append(str(path))
        catalog.append(paths)
    if len(catalog) < 16:
        raise RuntimeError("Insufficient distinct, disjoint archived training placements")
    # A fixed independent final set, registered locally before any learning.
    blocked.update(spots)
    blocked.update(confirm.forbidden())
    fresh = confirm.generate(seed+9000, blocked)
    fresh_jobs = [dict(id=f"fresh_{i:03d}", scene=j["scene"], seed=j["policy_seed"],
                       split="fresh120") for i,j in enumerate(fresh)]
    manifest=dict(seed=seed,training=catalog,development=dev,extended=ext_jobs,fixed=fixed_jobs,fresh=fresh_jobs,**origin)
    if generated_training:
        checks=[]
        for i,job in enumerate(training_checks):
            flags=i%2
            name=root/"training_checks"/f"{i//2:05d}_{flags}.json"
            scene=dict(job["scene"],split="train",id=f"check_{i//2}")
            write(name,dict(scene=scene,training_only=True),immutable=True)
            if flags==0:
                checks.append([])
            checks[-1].append(str(name))
        manifest["training_checks"]=checks
    assert len(dev)==24 and len(ext_jobs)==48 and len(fixed_jobs)==len(fresh_jobs)==120
    write(file, manifest, immutable=True)
    return manifest


def probes(manifest, count, seed):
    rng = np.random.default_rng(seed)
    ids = rng.choice(len(manifest["training"]), count, replace=False)
    return [manifest["training"][int(n)][i % 2] for i,n in enumerate(ids)]


def previous_frontier(root, index):
    """Recent fresh exploratory outcomes are used only to sample future scenes."""
    from .rules import failure
    rows={}
    for i in range(max(1,index-4),index):
        directory=root/"rounds"/f"round_{i:06d}"/"train"
        if not (directory/"plan.json").exists():continue
        plan=read(directory/"plan.json")
        for j,name in enumerate(plan["names"]):
            paths=[directory/f"{j:02d}_{sign}.json" for sign in (1,-1)]
            if not all(p.exists() for p in paths):continue
            a,b=[read(p) for p in paths]
            success=[bool(r.get("completion",r.get("success"))) for r in (a,b)]
            row=dict(a if not success[0] else b)
            if "completion" not in row:
                row.update(completion=bool(row.get("success")),separated=bool(row.get("cap_separated_held_300ms")),
                           coupled=bool(row.get("closed")))
            rows[name]=dict(source=name,contrast=success[0]!=success[1],completion=all(success),
                            failure=failure(row))
    return list(rows.values())


def choose(manifest, rows, phase, count, seed, *, twins=False):
    rng = np.random.default_rng(seed)
    pairs = manifest["training"]
    indices = list(rng.permutation(len(pairs)))
    by_path={}
    for row in rows:
        name=row["source"]
        by_path[name]=dict(by_path.get(name,{}),**row)
    known = {name for row in rows if (name := row.get("source"))}
    candidates = []
    used = set()

    def append(name):
        sc = read(name)["scene"]
        k = _key(sc)
        if k in used:
            return False
        used.add(k)
        candidates.append(name)
        return True

    if twins:
        # Historical initial DAPG used normal/disturbed twins for each layout.
        keys = {_key(read(name)["scene"]) for name,r in by_path.items() if r.get("failure")==phase}
        favored = [i for i in indices if _key(read(pairs[i][0])["scene"]) in keys]
        order = list(dict.fromkeys(favored[:max(1,count//4)] + indices))
        return [path for i in order[:count//2] for path in pairs[i]]

    # Explicit quota per condition: failure, contrasting frontier, successful
    # control, new scene. Preserve the diverse controls when replacements occur.
    for stress in (0,1):
        pool = [pairs[i][stress] for i in indices]
        quota = count//2
        buckets = [
            [n for n in pool if by_path.get(n,{}).get("failure")==phase],
            [n for n in pool if by_path.get(n,{}).get("contrast")],
            [n for n in pool if by_path.get(n,{}).get("completion")],
            [n for n in pool if n not in known],
        ]
        for j in range(quota):
            options = buckets[j%len(buckets)]
            if not any(append(name) for name in options):
                if not any(append(name) for name in pool):
                    raise RuntimeError("Training catalog exhausted")
    assert len(candidates)==count
    return candidates

"""Combine private-domain checks and compare all final trajectories directly."""
import hashlib
import json
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parent
reports = []
for shard in range(3):
    part = json.loads((root/f'validation_part_{shard}.json').read_text())
    assert part['passed']
    reports.extend(part['reports'])
assert len(reports) == len({r['file'] for r in reports}) == 11
reference = None
requested = [-1.2794359, -0.8685207, 2.1111890, -1.7975019, -1.1206449, -0.6826334, 0.1299559, 0.90]
for report in sorted(reports, key=lambda r:r['file']):
    path = root.parent/report['file']
    assert hashlib.sha256(path.read_bytes()).hexdigest() == report['output_sha256']
    data = json.loads(path.read_text())
    ws = data['waypoints']
    assert ws[240]['joint_positions_rad'] == ws[252]['joint_positions_rad'] == requested
    saved = np.array([w['position_m'] for w in ws])
    assert np.array_equal(saved[219:275,:2], np.tile(saved[240,:2], (56,1)))
    assert abs(saved[246,2]-saved[240,2]+.02)<1e-12
    plan = np.load(root/(path.stem+'_plan.npz'))
    t,q,tt = plan['t'],plan['q'],plan['target_times']
    mask = (t>=tt[220]-1e-8)&(t<=tt[273]+1e-8)
    state = (ws[219:275], q[mask], t[mask]-tt[220])
    if reference is None:
        reference=state
    else:
        assert state[0] == reference[0]
        assert np.array_equal(state[1], reference[1])
        assert np.allclose(state[2], reference[2],atol=1e-8,rtol=0)
result=dict(passed=True, cross_shard_common_trajectory_verified=True,
    requested_pregrasp_joint_positions_rad=requested, reports=reports)
(root/'validation.json').write_text(json.dumps(result,indent=2)+'\n')
print('PASS: all 11 files, exact requested pregrasp, fixed XY, 20 mm insertion, common planned trajectory.')

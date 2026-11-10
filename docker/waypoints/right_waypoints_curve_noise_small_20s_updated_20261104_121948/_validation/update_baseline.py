import copy
import hashlib
import json
import math
import sys
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import PyKDL as K

sys.path.insert(0, '/root/ros2_ws/src/ai_worker/waypoint_telep/scripts')
from waypoint_curve_generator import Kinematics, NativePreview, slerp

root = Path(__file__).resolve().parent
source = json.loads((root / 'old_source.json').read_text())
data = copy.deepcopy(source)
ws = data['waypoints']
assert len(ws) == 493
model = json.loads((root / 'model.json').read_text())
xml = (root / 'robot.urdf').read_text()
joints = {j.get('name'): j for j in ET.fromstring(xml).findall('joint')}
limits = [[float(joints[n].find('limit').get(k)) for k in ('lower', 'upper')]
          for n in model['movable_joint_names'] + ['gripper_r_joint1']]
kin = Kinematics(model, limits)

def pose(q):
    f = kin.fk(q)
    return np.array([f.p[k] for k in range(3)]), np.array(f.M.GetQuaternion())

reference = np.array([-1.2905812, -0.8840403, 2.1118601, -1.8008096,
                      -1.1329167, -0.6823938, 0.1588844, 0.90])
kin.check(reference)
refp, refr = pose(reference)
oldq = np.array([w['joint_positions_rad'] for w in ws])
for w in ws:
    p, r = pose(w['joint_positions_rad'])
    assert np.linalg.norm(p - w['position_m']) < 2e-6
    assert K.diff(kin.fk(w['joint_positions_rad']).M,
                  K.Rotation.Quaternion(*w['orientation_xyzw'])).Norm() < 2e-6

anchor_indices = [89, 185, 240, 246, 252, 310, 406]
anchors = {i: oldq[i].copy() for i in anchor_indices}
desired = {i: pose(q) for i, q in anchors.items()}
for i, dz in [(185, .08), (240, 0.), (246, -.02), (252, 0.), (310, .08)]:
    p = refp + [0., 0., dz]
    desired[i] = p, refr.copy()
    anchors[i] = reference.copy() if dz == 0 else kin.solve(p, refr, reference, .9)
anchors[310] = anchors[185].copy()
segments = list(zip(anchor_indices[:-1], anchor_indices[1:]))
for a, b in segments:
    for i in range(a, b + 1):
        if i in (89, 406):
            continue
        t = (i - a) / (b - a)
        u = t**3 * (10 + t * (-15 + 6*t))
        p0, r0 = desired[a]
        p1, r1 = desired[b]
        p, r = (1-u)*p0 + u*p1, slerp(r0, r1, u)
        if 185 <= i <= 310:
            p[:2] = refp[:2]
            r = refr.copy()
        if i in anchors:
            p, r = desired[i]
        q = anchors[i] if i in anchors else kin.solve(
            p, r, (1-u)*anchors[a] + u*anchors[b], oldq[i, 7])
        kin.check(q)
        assert np.linalg.norm(pose(q)[0] - p) < 1e-7
        ws[i].update(joint_positions_rad=q.tolist(), gripper_rad=float(q[7]),
                     position_m=p.tolist(), orientation_xyzw=r.tolist())
# The withdrawal retraces the insertion, including the exact supplied pose.
for i in range(247, 253):
    for key in ('joint_positions_rad', 'gripper_rad', 'position_m', 'orientation_xyzw'):
        ws[i][key] = copy.deepcopy(ws[492-i][key])
assert ws[7]['dwell_s'] == 1.0
for i in (185, 310):
    assert ws[i]['dwell_s'] == .5
    ws[i]['dwell_s'] = .5
assert ws[6]['gripper_rad'] < .02 and ws[7]['gripper_rad'] == .9
assert ws[240]['joint_positions_rad'] == reference.tolist()
assert ws[252]['joint_positions_rad'] == reference.tolist()
assert ws[246]['dwell_s'] == 1.5
for i in range(len(ws)):
    if i == 7 or 90 <= i <= 405:
        continue
    assert ws[i] == source['waypoints'][i]
assert {k:v for k,v in data.items() if k != 'waypoints'} == {
    k:v for k,v in source.items() if k != 'waypoints'}
qnew = np.array([w['joint_positions_rad'] for w in ws])
positions = np.array([w['position_m'] for w in ws])
assert np.max(abs(qnew[:,7] - oldq[:,7])) == 0
assert np.max(abs(np.diff(qnew[89:407], axis=0))) < .05
assert np.max(abs(positions[185:311,:2] - refp[:2])) == 0
assert np.max(np.diff(positions[185:247,2])) < 0
assert np.min(np.diff(positions[246:311,2])) > 0
print(json.dumps(dict(reference_xyz_m=refp.tolist(), waypoints=len(ws)), indent=2), flush=True)


(root/'source.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
(root/'reference.json').write_text(json.dumps(dict(reference_joints_rad=reference.tolist(),reference_xyz_m=refp.tolist(),reference_orientation_xyzw=refr.tolist(),coordinate_frame=model['base_link'],insertion_stroke_mm=20.,upper_clearance_mm=80.,source_waypoint_count=len(ws)),indent=2)+'\n')

"""Offline geometry and private-domain native planner verification; never execute."""
import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import PyKDL as K

root = Path(__file__).resolve().parent
shard = int(sys.argv[1]) if len(sys.argv)>1 else 0
shards = int(sys.argv[2]) if len(sys.argv)>2 else 1
assert 0 <= shard < shards
scripts = Path('/root/ros2_ws/src/ai_worker/waypoint_telep/scripts')
sys.path.insert(0, str(scripts))
from waypoint_curve_generator import Kinematics, NativePreview, slerp

model = json.loads((root/'model.json').read_text())
xml = (root/'robot.urdf').read_text()
joints = {j.get('name'): j for j in ET.fromstring(xml).findall('joint')}
names = model['movable_joint_names'] + ['gripper_r_joint1']
limits = [[float(joints[n].find('limit').get(k)) for k in ('lower', 'upper')] for n in names]
vlim = np.array([float(joints[n].find('limit').get('velocity')) for n in names])
kin = Kinematics(model, limits)
requested = np.array([-1.2794359, -0.8685207, 2.1111890, -1.7975019, -1.1206449, -0.6826334, 0.1299559, 0.90])
kin.check(requested)
frame = kin.fk(requested)
new_p = np.array([frame.p[j] for j in range(3)])
new_rot = list(frame.M.GetQuaternion())
reference_name = 'right_common_insertion_01_20s.json'
reference = json.loads((root/'inputs'/reference_name).read_text())
baseline = json.loads((root/'inputs/right_baseline_straight_20s.json').read_text())
old_p = np.array(reference['waypoints'][240]['position_m'])
old_q = np.array(reference['waypoints'][240]['joint_positions_rad'])
delta = new_p - old_p
rotation_delta = frame.M * kin.fk(old_q).M.Inverse()
base_positions = np.array([w['position_m'] for w in baseline['waypoints']])

def weight(i):
    # Cartesian progress retains the baseline's straight approach/retreat lines.
    if 89 < i < 185:
        a,b = 89,185
        d = base_positions[b]-base_positions[a]
        return float(np.clip((base_positions[i]-base_positions[a])@d/(d@d),0,1))
    if 185 <= i <= 310:
        return 1.
    if 310 < i < 406:
        a,b = 310,406
        d = base_positions[b]-base_positions[a]
        return 1-float(np.clip((base_positions[i]-base_positions[a])@d/(d@d),0,1))
    return 0.

def generate(name):
    path = root/'inputs'/name
    original = json.loads(path.read_text())
    data = copy.deepcopy(original)
    ws = data['waypoints']
    for i,w in enumerate(ws):
        f = weight(i)
        if not f:
            continue
        p = np.array(w['position_m']) + f*delta
        rotation = K.Rotation.Quaternion(*slerp([0,0,0,1], list(rotation_delta.GetQuaternion()), f))
        rot = list((rotation*K.Rotation.Quaternion(*w['orientation_xyzw'])).GetQuaternion())
        if 219 <= i <= 274:
            p[:2] = new_p[:2]
            rot = new_rot
        seed = np.array(w['joint_positions_rad']) + f*(requested-old_q)
        q = kin.solve(p, rot, seed, w['gripper_rad'])
        if i in (240,252):
            p = new_p.copy()
            rot = new_rot
            q = requested.copy()
        w.update(position_m=p.tolist(), orientation_xyzw=rot, joint_positions_rad=q.tolist())
    data.pop('joint_timing', None)
    data['generator'] = dict(algorithm='pregrasp_reanchor_cartesian_vertical/v1',
        source_file=name, source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        coordinate_frame=model['base_link'], tip_link=model['tip_link'],
        new_pregrasp_joint_positions_rad=requested.tolist(), new_pregrasp_position_m=new_p.tolist(),
        new_pregrasp_orientation_xyzw=new_rot, translation_from_original_mm=(delta*1000).tolist(),
        pregrasp_and_return_waypoints_1based=[241,253], insertion_waypoint_1based=247,
        insertion_depth_mm=20., identical_vertical_range_1based=[220,275],
        modified_geometry_range_1based=[91,406], requested_total_time_s=20.,
        timing_scope='first_waypoint_to_last_including_dwells_excluding_initial_alignment',
        physical_robot_executed=False, live_ui_applied=False, collision_check_performed=False)
    return data

paths = [reference_name] + [p.name for p in sorted((root/'inputs').glob('*.json')) if p.name != reference_name]
generated = {name:generate(name) for name in paths}
common = copy.deepcopy(generated[reference_name]['waypoints'][219:275])
for name,data in generated.items():
    data['waypoints'][219:275] = copy.deepcopy(common)
    original = json.loads((root/'inputs'/name).read_text())
    ws = data['waypoints']
    assert ws[:90] == original['waypoints'][:90]
    assert ws[406:] == original['waypoints'][406:]
    assert ws[240]['joint_positions_rad'] == ws[252]['joint_positions_rad'] == requested.tolist()
    assert abs(ws[246]['position_m'][2]-new_p[2]+.02)<1e-12
    for w,old in zip(ws,original['waypoints']):
        assert w['gripper_rad']==old['gripper_rad'] and w['dwell_s']==old['dwell_s']
        q=np.array(w['joint_positions_rad']);kin.check(q)
        fk=kin.fk(q)
        assert np.linalg.norm(np.array([fk.p[j] for j in range(3)])-w['position_m'])<2e-6
        assert K.diff(fk.M,K.Rotation.Quaternion(*w['orientation_xyzw'])).Norm()<2e-6
    if shard == 0: (root/f'geometry_{name}').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(dict(new_position_m=new_p.tolist(),translation_mm=(delta*1000).tolist(),
    orientation_change_deg=K.diff(kin.fk(old_q).M,frame.M).Norm()*180/np.pi, geometry_files=len(generated))),flush=True)

original_popen = subprocess.Popen
def spawn(args,*a,**kw):
    args=list(args)
    if str(args[0]).endswith('/waypoint_telep_node'):
        args[2:2]=['--params-file',str(scripts.parent/'config/waypoint_telep.yaml')]
    return original_popen(args,*a,**kw)
subprocess.Popen=spawn
preview=NativePreview(dict(payload=dict(waypoint_file=reference,preserve_outside=True),arm='right',
    model=model,limits=limits,max_speed_scale=90.,robot_description=xml),scripts/'waypoint_telep_ui.py')
subprocess.Popen=original_popen

def plan(data):
    result=preview.bridge.import_waypoints(data)
    assert result['success'],result
    with preview.bridge.lock:
        state=preview.bridge.arm_states['right']
        state['trajectory']=None;state['waypoint_targets']=[];state['path_refinement_events']=[]
    result=preview.bridge._call_planner_action('right','preview')
    assert result['success'],result
    def ready():
        with preview.bridge.lock:
            s=preview.bridge.arm_states['right'];ev=s['path_refinement_events']
            return s['trajectory'] is not None and len(s['trajectory'].points)>1 and len(s['waypoint_targets'])==493 and ev and ev[-1]['stage']=='success'
    preview.wait(ready,30)
    with preview.bridge.lock:
        traj=preview.bridge.arm_states['right']['trajectory']
        targets=copy.deepcopy(preview.bridge.arm_states['right']['waypoint_targets'])
    t=np.array([p.time_from_start.sec+p.time_from_start.nanosec*1e-9 for p in traj.points])
    q=np.array([p.positions for p in traj.points])
    tt=np.array([p['time_s'] for p in targets])
    qt=np.array([p['positions_rad'] for p in targets])
    assert np.max(abs(qt-np.array([w['joint_positions_rad'] for w in data['waypoints']])))<1e-12
    return t,q,tt

reports=[]
reference_plan=None
try:
    preview.wait(lambda:preview.bridge.arm_states['right']['status'].startswith('MODEL_READY:'),15)
    remaining = [name for name in generated if name != reference_name]
    selected = [reference_name] + remaining[shard::shards]
    for name in selected:
        data=generated[name]
        ws=data['waypoints']
        if reference_plan is not None:
            for w,r in zip(ws,generated[reference_name]['waypoints']):w['speed_scale']=r['speed_scale']
        t,q,tt=plan(data)
        if name==reference_name and abs(t[-1]-tt[0]-20)>1e-6:
            result=preview.bridge.equalize_segment_times(dict(arm='right',total_duration_s=20.,distribution='scheduled'))
            assert result['verified'],result
            with preview.bridge.lock:scales=list(preview.bridge.arm_states['right']['waypoint_speed_scales'])
            for w,s in zip(ws,scales):w['speed_scale']=s
            t,q,tt=plan(data)
        duration=float(t[-1]-tt[0]);assert abs(duration-20)<1e-6,(name,duration)
        for row in q:kin.check(row)
        dt=np.diff(t);assert dt.min()>0
        speed=np.max(abs(np.diff(q,axis=0))/dt[:,None],axis=0)
        maxstep=float(abs(np.diff(q,axis=0)).max())
        assert np.all(speed<=vlim+1e-6),(name,speed,vlim)
        assert maxstep<.05,(name,maxstep)
        assert np.diff(t[t>=tt[0]-1e-8]).min()>=.00999999
        assert abs(np.maximum(.01,np.diff(t[t>=tt[0]-1e-8])).sum()-20)<1e-6
        frames=[kin.fk(row) for row in q]
        xyz=np.array([[f.p[j] for j in range(3)] for f in frames])
        mask=(t>=tt[219]-1e-8)&(t<=tt[274]+1e-8)
        xyerror=float(np.linalg.norm(xyz[mask,:2]-new_p[:2],axis=1).max()*1000)
        angle=max(K.diff(frames[i].M,frame.M).Norm()*180/np.pi for i in np.flatnonzero(mask))
        assert xyerror<.1 and angle<.01,(name,xyerror,angle)
        for a,b,sign in [(219,246,-1),(246,274,1)]:
            pick=(t>=tt[a]-1e-8)&(t<=tt[b]+1e-8)
            assert np.min(sign*np.diff(xyz[pick,2]))>-1e-7
        for i in [7,185,246,310]:
            hold=(t>tt[i]+1e-7)&(t<tt[i]+ws[i]['dwell_s']-1e-7)
            assert hold.any() and np.max(abs(q[hold]-np.array(ws[i]['joint_positions_rad'])))<1e-9
        # Guard points 220/275 isolate the common 221..274 interpolation
        # from different approach/retreat tangents outside this interval.
        common_mask=(t>=tt[220]-1e-8)&(t<=tt[273]+1e-8)
        if reference_plan is None:reference_plan=(q[common_mask],t[common_mask]-tt[220])
        assert np.array_equal(q[common_mask],reference_plan[0]), (name, 'common trajectory mismatch')
        assert np.allclose(t[common_mask]-tt[220],reference_plan[1],atol=1e-8,rtol=0)
        straight=[]
        if 'baseline' in name:
            for a,b in zip([89,185,240,246,252,310],[185,240,246,252,310,406]):
                p0,p1=np.array(ws[a]['position_m']),np.array(ws[b]['position_m'])
                u=(p1-p0)/np.linalg.norm(p1-p0)
                for kind,points in [('stored',np.array([w['position_m'] for w in ws[a:b+1]])),('planned',xyz[(t>=tt[a]-1e-8)&(t<=tt[b]+1e-8)])]:
                    relative=points-p0
                    err=float(np.linalg.norm(relative-np.outer(relative@u,u),axis=1).max()*1000)
                    assert err<(.0001 if kind=='stored' else .1),(a,b,kind,err)
                    straight.append(dict(start=a+1,end=b+1,kind=kind,max_error_mm=err))
        report=dict(file=name,passed=True,total_s=duration,waypoint_count=len(ws),samples=len(q),
            max_command_step_rad=maxstep,peak_velocity_radps=speed.tolist(),
            max_vertical_xy_error_mm=xyerror,max_vertical_orientation_error_deg=angle,
            stored_vertical_xy_error_mm=0.,pregrasp_exact=True,return_exact=True,
            insertion_depth_mm=20.,all_waypoint_targets_verified=True,dwell_preserved=True,
            common_vertical_joint_trajectory_and_relative_time_verified=True,
            common_planned_range_1based=[221,274],
            baseline_straight_checks=straight,isolated_ros_domain=preview.domain,
            planner_sha256=preview.planner_sha256,publish_enabled=False,direct_action_enabled=False,
            physical_robot_executed=False,collision_check_performed=False)
        if name==reference_name and shard != 0:
            continue
        data['generator']['validation']=report
        output=root.parent/name
        output.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
        report=copy.deepcopy(report);report['output_sha256']=hashlib.sha256(output.read_bytes()).hexdigest()
        reports.append(report)
        np.savez_compressed(root/(Path(name).stem+'_plan.npz'),t=t,q=q,target_times=tt,xyz=xyz)
        print(json.dumps(report),flush=True)
    (root/f'validation_part_{shard}.json').write_text(json.dumps(dict(passed=True,reports=reports),indent=2)+'\n')
finally:
    preview.close()

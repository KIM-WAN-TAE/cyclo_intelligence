import copy
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
from xml.etree import ElementTree as ET

import numpy as np
import PyKDL as K

root = Path(__file__).resolve().parent
scripts = Path('/root/ros2_ws/src/ai_worker/waypoint_telep/scripts')
sys.path.insert(0, str(scripts))
from waypoint_curve_generator import Kinematics, NativePreview

source = json.loads((root/'source.json').read_text())
model = json.loads((root/'model.json').read_text())
xml = (root/'robot.urdf').read_text()
joints = {j.get('name'):j for j in ET.fromstring(xml).findall('joint')}
limits = [[float(joints[n].find('limit').get(k)) for k in ('lower','upper')]
          for n in model['movable_joint_names'] + ['gripper_r_joint1']]
kin = Kinematics(model,limits)
old = source['waypoints']
assert len(old)==493
assert old[240]['joint_positions_rad']==[-1.2905812,-.8840403,2.1118601,-1.8008096,-1.1329167,-.6823938,.1588844,.9]
source_hash=hashlib.sha256((root/'source.json').read_bytes()).hexdigest()

def smooth(t):
    return t**3*(10+t*(-15+6*t))

def weight(i):
    # Zero displacement and two zero derivatives at every window boundary.
    if 89 <= i <= 185:
        return smooth((i-89)/96)
    if 185 < i < 220:
        return 1-smooth((i-185)/35)
    if 273 < i <= 310:
        return smooth((i-273)/37)
    if 310 < i <= 406:
        return 1-smooth((i-310)/96)
    return 0.

def generate(variant):
    data=copy.deepcopy(source)
    data.pop('joint_timing',None)
    data['start_waypoint'],data['end_waypoint']=1,493
    amplitude_mm=.4+.6*(variant-1)/9
    angle=math.radians(18+36*(variant-1))
    offset=amplitude_mm/1000*np.array([math.cos(angle),math.sin(angle),0.])
    for i,w in enumerate(data['waypoints']):
        f=weight(i)
        if f<=1e-14:
            continue
        p=np.array(old[i]['position_m'])+f*offset
        q=kin.solve(p,w['orientation_xyzw'],w['joint_positions_rad'],w['gripper_rad'])
        w['position_m']=p.tolist()
        w['joint_positions_rad']=q.tolist()
    ws=data['waypoints']
    for a,b in ((0,90),(220,274),(406,493)):
        assert ws[a:b]==old[a:b]
    q=np.array([w['joint_positions_rad'] for w in ws])
    ps=np.array([w['position_m'] for w in ws])
    original_ps=np.array([w['position_m'] for w in old])
    measured_max_mm=float(np.max(np.linalg.norm(ps-original_ps,axis=1))*1000)
    assert measured_max_mm<=1.+1e-9
    assert np.max(abs(np.diff(q[89:407],axis=0)))<.05
    for i,w in enumerate(ws):
        kin.check(q[i])
        fk=kin.fk(q[i])
        assert np.linalg.norm(np.array([fk.p[j] for j in range(3)])-w['position_m'])<2e-6
        assert w['dwell_s']==old[i]['dwell_s'] and w['gripper_rad']==old[i]['gripper_rad']
    data['generator']=dict(algorithm='quintic_corner_translation_with_fixed_alignment/v1',
        variant=variant,count=10,noise_scale_relative_to_previous=1.,source_sha256=source_hash,new_pregrasp_joint_positions_rad=old[240]['joint_positions_rad'],new_pregrasp_position_m=old[240]['position_m'],coordinate_frame=model['base_link'],
        corner_waypoints=[186,311],corner_offset_mm=(offset*1000).tolist(),
        max_position_deviation_mm=measured_max_mm,orientation_noise_deg=0.,
        modified_geometry_ranges=[[91,220],[275,406]],
        fixed_alignment_and_insertion_range=[221,274],fixed_insertion_range=[241,253],
        alignment_clearance_mm=(old[220]['position_m'][2]-old[240]['position_m'][2])*1000,requested_total_time_s=20.,
        timing_scope='first_waypoint_to_last_including_dwells_excluding_initial_alignment',
        physical_robot_executed=False,live_ui_applied=False)
    return data

original_popen=subprocess.Popen
def spawn(args,*a,**kw):
    args=list(args)
    if str(args[0]).endswith('/waypoint_telep_node'):
        args[2:2]=['--params-file',str(scripts.parent/'config/waypoint_telep.yaml')]
    return original_popen(args,*a,**kw)
subprocess.Popen=spawn
preview=NativePreview(dict(payload=dict(waypoint_file=source,preserve_outside=True),arm='right',
                          model=model,limits=limits,max_speed_scale=90.,robot_description=xml),
                      scripts/'waypoint_telep_ui.py')
subprocess.Popen=original_popen
try:
    preview.wait(lambda: preview.bridge.arm_states['right']['status'].startswith('MODEL_READY:'),15)
    for variant in range(int(sys.argv[1]),int(sys.argv[2])+1):
        data=generate(variant)
        ws=data['waypoints']
        response=preview.bridge.import_waypoints(data)
        assert response['success'],response
        result=preview.bridge.equalize_segment_times(dict(arm='right',total_duration_s=20.,distribution='scheduled'))
        assert result['verified'] and abs(result['total_s']-20)<1e-6,result
        def complete_plan_received():
            # Settings, reset trajectories, and the final plan use separate
            # ROS topics. Wait for this variant's nonempty final trajectory.
            with preview.bridge.lock:
                state=preview.bridge.arm_states['right']
                targets=state['waypoint_targets']
                trajectory=state['trajectory']
                if trajectory is None or len(trajectory.points)<2 or len(targets)!=493:
                    return False
                if max(abs(a-b) for a,b in zip(targets[185]['positions_rad'],ws[185]['joint_positions_rad']))>1e-12:
                    return False
                events=state.get('path_refinement_events',[])
                if not events or events[-1].get('stage')!='success':
                    return False
                finish=trajectory.points[-1].time_from_start
                return abs(finish.sec+finish.nanosec*1e-9-targets[0]['time_s']-20)<1e-6
        preview.wait(complete_plan_received,10)
        with preview.bridge.lock:
            state=preview.bridge.arm_states['right']
            trajectory=state['trajectory']
            targets=copy.deepcopy(state['waypoint_targets'])
            scales=list(state['waypoint_speed_scales'])
            refinement=copy.deepcopy(state['path_refinement_events'][-1])
        assert refinement['stage']=='success',refinement
        for w,scale in zip(ws,scales):
            w['speed_scale']=scale
        samples=[]
        for point in trajectory.points:
            q=np.array(point.positions)
            kin.check(q)
            f=kin.fk(q)
            samples.append(dict(t=point.time_from_start.sec+point.time_from_start.nanosec*1e-9,
                                q=q,p=np.array([f.p[j] for j in range(3)]),rotation=f.M))
        peak_velocity=np.max(np.array([abs(b['q']-a['q'])/(b['t']-a['t']) for a,b in zip(samples,samples[1:])]),axis=0)
        urdf_velocity=np.array([float(joints[n].find('limit').get('velocity')) for n in model['movable_joint_names']+['gripper_r_joint1']])
        assert np.all(peak_velocity<=urdf_velocity+1e-6),(variant,peak_velocity,urdf_velocity)
        maxstep=max(float(np.max(abs(b['q']-a['q']))) for a,b in zip(samples,samples[1:]))
        assert maxstep<=.05+1e-9
        for i,target in enumerate(targets):
            assert np.max(abs(np.array(target['positions_rad'])-ws[i]['joint_positions_rad']))<1e-12
        assert abs(samples[-1]['t']-targets[0]['time_s']-20)<1e-6
        preserved=[s for s in samples if targets[220]['time_s']<=s['t']<=targets[273]['time_s']]
        refp=np.array(ws[240]['position_m'])
        xy=max(float(np.linalg.norm(s['p'][:2]-refp[:2])*1000) for s in preserved)
        angle=max(K.diff(s['rotation'],kin.fk(ws[240]['joint_positions_rad']).M).Norm()*180/math.pi for s in preserved)
        assert xy<.1 and angle<.01,(variant,xy,angle)
        for a,b in ((220,246),(246,273)):
            z=[s['p'][2] for s in samples if targets[a]['time_s']<=s['t']<=targets[b]['time_s']]
            assert max(np.diff(z))<1e-7 if a==220 else min(np.diff(z))>-1e-7
        holds=[]
        for i in (7,185,246,310):
            start,dwell=targets[i]['time_s'],ws[i]['dwell_s']
            hold=[s for s in samples if start+1e-7<s['t']<start+dwell-1e-7]
            assert hold and max(float(np.max(abs(s['q']-ws[i]['joint_positions_rad']))) for s in hold)<1e-9
            holds.append(dict(waypoint=i+1,dwell_s=dwell,samples=len(hold)))
        # Joint target values, poses, and dwell commands in the insertion region
        # must be identical across variants; only their timing is fitted anew.
        for i in range(220,274):
            assert {k:v for k,v in ws[i].items() if k!='speed_scale'}=={k:v for k,v in old[i].items() if k!='speed_scale'}
        report=dict(passed=True,variant=variant,waypoints=len(ws),samples=len(samples),
                    total_s=result['total_s'],total_error_s=result['total_error_s'],peak_joint_velocity_radps=peak_velocity.tolist(),urdf_velocity_limits_radps=urdf_velocity.tolist(),
                    max_command_step_rad=maxstep,max_insertion_xy_error_mm=xy,
                    max_insertion_orientation_error_deg=angle,dwell_checks=holds,
                    max_position_deviation_mm=data['generator']['max_position_deviation_mm'],
                    corner_offset_mm=data['generator']['corner_offset_mm'],
                    fixed_insertion_targets_verified=True,all_targets_verified=True,
                    isolated_ros_domain=preview.domain,planner_sha256=preview.planner_sha256,
                    publish_enabled=False,direct_action_enabled=False,robot_motion_executed=False,
                    collision_check_performed=False,timing_result=result)
        data['generator']['validation']={k:v for k,v in report.items() if k!='timing_result'}
        name=f'right_waypoints_curve_{variant:02d}_20s.json'
        (root/name).write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
        report['output_sha256']=hashlib.sha256((root/name).read_bytes()).hexdigest()
        (root/f'validation_{variant:02d}.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
        print(json.dumps(dict(variant=variant,passed=True,total_s=result['total_s'],noise_mm=report['max_position_deviation_mm'],insertion_xy_error_mm=xy)),flush=True)
finally:
    preview.close()

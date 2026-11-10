import copy,hashlib,json,subprocess,sys
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np
import PyKDL as K

root=Path(__file__).resolve().parent
scripts=Path('/root/ros2_ws/src/ai_worker/waypoint_telep/scripts')
sys.path.insert(0,str(scripts))
from waypoint_curve_generator import Kinematics,NativePreview
source=json.loads((root/'reference.json').read_text())
model=json.loads((root/'model.json').read_text());xml=(root/'robot.urdf').read_text()
joints={j.get('name'):j for j in ET.fromstring(xml).findall('joint')}
names=model['movable_joint_names']+['gripper_r_joint1']
limits=[[float(joints[n].find('limit').get(k)) for k in ['lower','upper']] for n in names]
vlim=np.array([float(joints[n].find('limit').get('velocity')) for n in names])
kin=Kinematics(model,limits)
original_popen=subprocess.Popen
def spawn(args,*a,**kw):
    args=list(args)
    if str(args[0]).endswith('/waypoint_telep_node'):args[2:2]=['--params-file',str(scripts.parent/'config/waypoint_telep.yaml')]
    return original_popen(args,*a,**kw)
subprocess.Popen=spawn
preview=NativePreview(dict(payload=dict(waypoint_file=source,preserve_outside=True),arm='right',model=model,
                          limits=limits,max_speed_scale=90.,robot_description=xml),scripts/'waypoint_telep_ui.py')
subprocess.Popen=original_popen
try:
    preview.wait(lambda:preview.bridge.arm_states['right']['status'].startswith('MODEL_READY:'),15)
    for variant in [0]:
        path=root/'baseline_source.json'
        original=json.loads(path.read_text());data=copy.deepcopy(original);ws=data['waypoints']
        changed=[]
        for i,w in enumerate(ws):
            if w['speed_scale']!=source['waypoints'][i]['speed_scale']:changed.append(i+1)
            w['speed_scale']=source['waypoints'][i]['speed_scale']
            assert {k:v for k,v in w.items() if k!='speed_scale'}=={k:v for k,v in original['waypoints'][i].items() if k!='speed_scale'}
        assert ws[220:274]==source['waypoints'][220:274]
        data['generator']=dict(algorithm='zero_noise_straight_baseline/v1',source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            noise_amplitude_mm=0.,orientation_noise_deg=0.,reference_variant=1,
            straight_segment_anchors_1based=[90,186,241,247,253,311,407],
            common_stored_insertion_points_1based=[221,274],identical_speed_profile_all_waypoints=True,
            requested_total_time_s=20.,timing_scope='first_waypoint_to_last_including_dwells_excluding_initial_alignment',
            physical_robot_executed=False,live_ui_applied=False)
        positions=np.array([w['position_m'] for w in ws]);straight_stored=[]
        anchors=[89,185,240,246,252,310,406]
        for a,b in zip(anchors[:-1],anchors[1:]):
            delta=positions[b]-positions[a];u=delta/np.linalg.norm(delta);relative=positions[a:b+1]-positions[a]
            error=float(np.max(np.linalg.norm(relative-np.outer(relative@u,u),axis=1))*1000)
            assert error<1e-9,(a,b,error)
            straight_stored.append(dict(start=a+1,end=b+1,max_error_mm=error))
        result=preview.bridge.import_waypoints(data);assert result['success'],result
        with preview.bridge.lock:
            state=preview.bridge.arm_states['right'];state['trajectory']=None;state['waypoint_targets']=[];state['path_refinement_events']=[]
        result=preview.bridge._call_planner_action('right','preview');assert result['success'],result
        def ready():
            with preview.bridge.lock:
                s=preview.bridge.arm_states['right'];ev=s['path_refinement_events']
                return s['trajectory'] is not None and len(s['trajectory'].points)>1 and len(s['waypoint_targets'])==493 and ev and ev[-1]['stage']=='success'
        preview.wait(ready,30)
        with preview.bridge.lock:
            traj=preview.bridge.arm_states['right']['trajectory'];targets=copy.deepcopy(preview.bridge.arm_states['right']['waypoint_targets'])
        t=np.array([p.time_from_start.sec+p.time_from_start.nanosec*1e-9 for p in traj.points]);q=np.array([p.positions for p in traj.points])
        qt=np.array([x['positions_rad'] for x in targets]);tt=np.array([x['time_s'] for x in targets])
        assert np.max(abs(qt-np.array([w['joint_positions_rad'] for w in ws])))<1e-12
        duration=t[-1]-tt[0];assert abs(duration-20)<1e-6,(variant,duration)
        dt=np.diff(t);step=float(abs(np.diff(q,axis=0)).max());velocity=np.max(abs(np.diff(q,axis=0))/dt[:,None],axis=0)
        print(dict(variant=variant,dt_min=float(dt.min()),max_step=step,velocity=velocity.tolist(),sample_count=len(t),stream_duration=float(np.maximum(.01,np.diff(t[t>=tt[0]-1e-8])).sum())),flush=True)
        np.savez_compressed(root/f'debug_{variant:02d}.npz',t=t,q=q,target_times=tt)
        assert np.diff(t[t>=tt[0]-1e-8]).min()>=.00999999 and step<.05 and np.all(velocity<=vlim+1e-6)
        assert abs(np.maximum(.01,np.diff(t[t>=tt[0]-1e-8])).sum()-20)<1e-6
        for values in q:kin.check(values)
        mask=(t>=tt[220]-1e-8)&(t<=tt[273]+1e-8)
        cmask=(t>=tt[240]-1e-8)&(t<=tt[252]+1e-8)
        xyz=[];rpy=[];quat=[]
        for values in q[mask]:
            f=kin.fk(values);xyz.append([f.p[j] for j in range(3)]);rpy.append(f.M.GetRPY());quat.append(f.M.GetQuaternion())
        xyz=np.array(xyz);rpy=np.array(rpy);quat=np.array(quat)
        axis_error=float(np.linalg.norm(xyz[:,:2]-np.array(ws[240]['position_m'])[:2],axis=1).max()*1000)
        ref_rot=kin.fk(ws[240]['joint_positions_rad']).M
        rot_error=max(K.diff(ref_rot,K.Rotation.Quaternion(*v)).Norm()*180/np.pi for v in quat)
        assert axis_error<.1 and rot_error<.01
        for i in [7,185,246,310]:
            hold=(t>tt[i]+1e-7)&(t<tt[i]+ws[i]['dwell_s']-1e-7)
            assert hold.any() and np.max(abs(q[hold]-qt[i]))<1e-9
        report=dict(passed=True,variant=variant,total_s=float(duration),waypoint_count=len(ws),samples=len(q),
            max_step_rad=step,peak_velocity_radps=velocity.tolist(),max_vertical_xy_error_mm=axis_error,
            max_vertical_orientation_error_deg=rot_error,changed_speed_waypoints=changed,
            geometry_matches_zero_noise_baseline=True,straight_stored_segments=straight_stored,all_waypoint_targets_verified=True,global_z_parallel_verified=True,
            identical_stored_insertion_points=True,isolated_ros_domain=preview.domain,publish_enabled=False,
            direct_action_enabled=False,robot_motion_executed=False,planner_sha256=preview.planner_sha256)
        reference=np.load(root/'reference_plan.npz')
        assert q[cmask].shape==reference['core_q'].shape
        assert np.array_equal(q[cmask],reference['core_q'])
        assert np.array_equal(t[cmask]-tt[240],reference['core_t'])
        report['core_insertion_joint_time_difference_from_variants']=0.
        report['extended_straight_xyz_difference_from_variants_mm']=float(abs(xyz-reference['insertion_xyz']).max()*1000)
        report['extended_straight_rpy_difference_from_variants_deg']=float(abs(rpy-reference['insertion_rpy']).max()*180/np.pi)
        all_xyz=np.array([[kin.fk(values).p[j] for j in range(3)] for values in q])
        planned_straight=[]
        for a,b in zip(anchors[:-1],anchors[1:]):
            pick=(t>=tt[a]-1e-8)&(t<=tt[b]+1e-8)
            delta=positions[b]-positions[a];u=delta/np.linalg.norm(delta);relative=all_xyz[pick]-positions[a]
            error=float(np.max(np.linalg.norm(relative-np.outer(relative@u,u),axis=1))*1000)
            assert error<.1,(a,b,error)
            planned_straight.append(dict(start=a+1,end=b+1,max_error_mm=error))
        report['planned_straight_segments']=planned_straight
        data['generator']['validation']=report.copy()
        output=root/'right_baseline_straight_20s.json';output.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
        report['output_sha256']=hashlib.sha256(output.read_bytes()).hexdigest()
        (root/'baseline_validation.json').write_text(json.dumps(report,indent=2)+'\n')
        np.savez_compressed(root/'baseline_plan.npz',t=t,q=q,target_times=tt,xyz=all_xyz)
        print(json.dumps(report),flush=True)
finally:preview.close()

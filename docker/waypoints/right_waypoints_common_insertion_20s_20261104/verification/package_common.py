import csv,hashlib,json,shutil,zipfile
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
out=Path('/home/robotis/cyclo_intelligence/docker/waypoints/right_waypoints_common_insertion_20s_20261104')
reference=json.loads((root/'right_common_insertion_01_20s.json').read_text())
ref=np.load(root/'plan_01.npz')
reports=[]
for i in range(1,11):
    filename=f'right_common_insertion_{i:02d}_20s.json'
    data=json.loads((root/filename).read_text());old=json.loads((root/'inputs'/f'right_waypoints_curve_{i:02d}_20s.json').read_text())
    report=json.loads((root/f'validation_{i:02d}.json').read_text());assert report['passed']
    assert report['geometry_unchanged_except_guard_waypoints_220_275']
    assert report['output_sha256']==hashlib.sha256((root/filename).read_bytes()).hexdigest()
    assert data['waypoints'][219:275]==reference['waypoints'][219:275]
    assert abs(report['total_s']-20)<1e-6
    for j,(w,b) in enumerate(zip(data['waypoints'],old['waypoints'])):
        if j not in [219,274]:
            assert {k:v for k,v in w.items() if k!='speed_scale'}=={k:v for k,v in b.items() if k!='speed_scale'}
    plan=np.load(root/f'plan_{i:02d}.npz');deltas={}
    for key in ['insertion_t','insertion_q','insertion_xyz','insertion_rpy','insertion_quat','core_t','core_q']:
        assert plan[key].shape==ref[key].shape,(i,key)
        delta=float(np.max(np.abs(plan[key]-ref[key])))
        assert delta<1e-12,(i,key,delta)
        deltas[key]=delta
    report['cross_variant_max_difference_from_01']=deltas
    reports.append(report)
out.mkdir(exist_ok=False)
(out/'verification').mkdir()
for i in range(1,11):
    shutil.copy2(root/f'right_common_insertion_{i:02d}_20s.json',out)
shutil.copy2(root/'global_frame_verification.json',out/'verification')
shutil.copy2(root/'validate_common.py',out/'verification')
shutil.copy2(__file__,out/'verification')
summary=dict(passed=True,reference_variant=1,identical_stored_waypoints_1based=[220,275],
             identical_planned_straight_interval_1based=[221,274],insertion_core_interval_1based=[241,253],
             coordinate_frame='arm_base_link',global_frame='odom',global_z_parallel=True,
             global_comparison_assumption='same mobile base and lift transform for all variants',
             source_folder=(root/'input_path.txt').read_text().strip(),
             waypoint_count=493,files=10,total_s=20,initial_alignment_excluded=True,
             robot_motion_executed=False,collision_check_performed=False,variants=reports)
(out/'verification/validation.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
with (out/'verification/comparison.csv').open('w') as f:
    w=csv.writer(f);w.writerow(['variant','total_s','max_xyz_delta_mm','max_rpy_delta_deg','max_joint_delta_rad','max_time_delta_s'])
    for r in reports:
        d=r['cross_variant_max_difference_from_01'];w.writerow([r['variant'],r['total_s'],d['insertion_xyz']*1000,d['insertion_rpy']*180/np.pi,d['insertion_q'],d['insertion_t']])
(out/'README.txt').write_text('오른팔 삽입 공통 궤적 — 01~10번\n\n01번을 기준으로 모든 파일의 시간 배율을 통일하고, 직선 구간 양끝 바깥의 220·275번 점도 동일하게 맞췄습니다.\n저장된 220~275번 점: 관절값, XYZ, quaternion, gripper, dwell, speed_scale 모두 동일.\n실제 플래너 생성 궤적 221~274번: 모든 파일의 위치(XYZ), 자세(RPY/quaternion), 관절값, 상대시간 일치(허용차 1e-12).\n파지 직전 241번 및 복귀 253번:\n[-1.2905812, -0.8840403, 2.1118601, -1.8008096, -1.1329167, -0.6823938, 0.1588844, 0.90]\n삽입 핵심 구간: 241~253번, 247번에서 20 mm 아래까지 삽입.\n상부 접근 및 후퇴 곡선 노이즈는 유지했습니다.\n모든 파일은 첫 점 도착 후 마지막 점까지 정지 시간을 포함해 20초입니다. 현재 자세에서 첫 점까지의 정렬 시간은 별도입니다.\n대기: 8번 1초, 186번 0.5초, 247번 1.5초, 311번 0.5초 유지.\n\n글로벌 odom Z와 arm_base_link Z의 평행 관계는 global_frame_verification.json의 베이스/리프트 상태를 기준으로 검증했습니다.\n여러 파일의 글로벌 위치·자세 비교는 같은 베이스/리프트 자세를 전제로 합니다.\n저장한 점은 직선 기준이며, JOINT 보간 중 직선 이탈량은 validation.json에 기록되어 있습니다.\n격리된 ROS 도메인의 실제 플래너로 검증했으며 로봇을 움직이지 않았습니다. 충돌 검사는 수행하지 않았습니다.\n\nUI에서 right_common_insertion_01_20s.json ~ right_common_insertion_10_20s.json을 새로 불러오세요.\n파일별로 시간 배정을 다시 실행하면 공통 시간 배율이 달라질 수 있습니다.\n기존 폴더와 파일은 보존했습니다.\n',encoding='utf-8')
archive=out.with_suffix('.zip')
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for p in sorted(out.rglob('*')):
        if p.is_file():z.write(p,Path(out.name)/p.relative_to(out))
print(json.dumps(dict(folder=str(out),zip=str(archive),max_xyz_delta_mm=max(r['cross_variant_max_difference_from_01']['insertion_xyz'] for r in reports)*1000,max_rpy_delta_deg=max(r['cross_variant_max_difference_from_01']['insertion_rpy'] for r in reports)*180/np.pi),ensure_ascii=False))

from pathlib import Path
import csv
import hashlib
import json
import shutil
import zipfile

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

root=Path(__file__).resolve().parent
output=Path((root/'output_path.txt').read_text())
source=json.loads((root/'source.json').read_text())
reference=json.loads((root/'reference.json').read_text())
output.mkdir(exist_ok=False)
(output/'_validation').mkdir()
records=[]
variants=[]
for i in range(1,11):
    name=f'right_waypoints_curve_{i:02d}_20s.json'
    report=json.loads((root/f'validation_{i:02d}.json').read_text())
    assert report['passed'] and abs(report['total_s']-20)<1e-6
    assert hashlib.sha256((root/name).read_bytes()).hexdigest()==report['output_sha256']
    data=json.loads((root/name).read_text())
    assert len(data['waypoints'])==493 and data['start_waypoint']==1 and data['end_waypoint']==493
    prior=json.loads((root.parent/'right_waypoints_curve_noise_small_20s_20261104_104305'/name).read_text())
    baseline=np.array([w['position_m'] for w in source['waypoints']])
    old_baseline=np.array([w['position_m'] for w in json.loads((root/'old_source.json').read_text())['waypoints']])
    previous_delta=np.array([w['position_m'] for w in prior['waypoints']])-old_baseline
    current_delta=np.array([w['position_m'] for w in data['waypoints']])-baseline
    assert np.max(abs(current_delta-previous_delta))<1e-12
    assert report['max_position_deviation_mm']<=1.+1e-9
    for j in range(220,274):
        assert {k:v for k,v in data['waypoints'][j].items() if k!='speed_scale'}=={
            k:v for k,v in source['waypoints'][j].items() if k!='speed_scale'}
    global_check=reference['global_frame_verification']
    ps=np.array([w['position_m'] for w in data['waypoints'][220:274]])
    world=ps @ np.array(global_check['world_from_arm_base_rotation']).T + np.array(global_check['world_from_arm_base_translation'])
    assert np.max(np.ptp(world[:,:2],axis=0))<1e-12
    assert data['waypoints'][240]['joint_positions_rad']==reference['reference_joints_rad']
    assert data['waypoints'][252]['joint_positions_rad']==reference['reference_joints_rad']
    data['generator']['global_frame_verification']=global_check
    (output/name).write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
    report['output_sha256']=hashlib.sha256((output/name).read_bytes()).hexdigest()
    report['global_z_parallel_verified']=True
    report['global_straight_xy_variation_m']=float(np.max(np.ptp(world[:,:2],axis=0)))
    report['global_planned_xy_error_mm']=report['max_insertion_xy_error_mm']
    (output/'_validation'/f'validation_{i:02d}.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    records.append(report)
    variants.append(data)
assert len({r['output_sha256'] for r in records})==10
assert len(list(output.glob('right_waypoints_curve_*_20s.json')))==10
for name in ('generate_variants.py','update_baseline.py','package_results.py','output_path.txt','reference.json','global_frame_verification.json','world_frame_snapshot.json','source.json','old_source.json','model.json','robot.urdf'):
    shutil.copy2(root/name,output/'_validation'/name)

fontpaths=font_manager.findSystemFonts()
fontpath=next(p for p in fontpaths if p.endswith('NotoSansCJK-Regular.ttc'))
font_manager.fontManager.addfont(fontpath)
plt.rcParams.update({'font.family':font_manager.FontProperties(fname=fontpath).get_name(),
                     'axes.unicode_minus':False,'font.size':10})
colors=plt.get_cmap('tab10').colors
base=np.array([w['position_m'] for w in source['waypoints']])*1000
ref=base[240]
fig=plt.figure(figsize=(14,10),layout='constrained')
fig.suptitle('새 파지 직전 기준 · 수직 삽입 정렬 · 10개 · 각 20초',fontsize=18,fontweight='bold')
ax=fig.add_subplot(2,2,1,projection='3d')
ax.plot(*base.T,color='#222222',lw=2,ls='--',label='기준 경로')
for i,data in enumerate(variants):
    p=np.array([w['position_m'] for w in data['waypoints']])*1000
    ax.plot(*p.T,color=colors[i],lw=.85,alpha=.7)
ax.plot(*base[240:253].T,color='red',lw=4,label='동일한 삽입·복귀')
ax.scatter(*base[240],color='black',s=30)
ax.set(xlabel='X (mm)',ylabel='Y (mm)',zlabel='Z (mm)',title='전체 경로: 삽입 위치는 모두 동일')
ax.view_init(elev=23,azim=-125)
ax.legend(fontsize=8,loc='upper left')

ax=fig.add_subplot(2,2,2)
circle=plt.Circle((0,0),1,fill=False,color='#aaaaaa',linestyle='--')
ax.add_patch(circle)
for i,r in enumerate(records):
    x,y,_=r['corner_offset_mm']
    ax.plot([0,x],[0,y],color=colors[i],alpha=.6)
    ax.scatter(x,y,s=65,color=colors[i])
    ax.annotate(f'{i+1:02d}',(x,y),xytext=(6,4),textcoords='offset points',color=colors[i],fontweight='bold')
ax.scatter(0,0,color='black',marker='+',s=90,label='기준점 / 정렬선')
ax.set(xlabel='기준 대비 X 이동 (mm)',ylabel='기준 대비 Y 이동 (mm)',
       title='상부 꺾임점 변화: 0.4–1.0 mm',xlim=(-2.5,2.5),ylim=(-2.5,2.5),aspect='equal')
ax.grid(alpha=.2)
ax.legend(fontsize=9,loc='lower right')

ax=fig.add_subplot(2,2,3)
for i,data in enumerate(variants):
    p=np.array([w['position_m'] for w in data['waypoints']])*1000
    ax.plot(p[185:247,0]-ref[0],p[185:247,2]-ref[2],color=colors[i],lw=1.8,label=f'{i+1:02d}')
ax.axhspan(-20,20.537,color='#eeeeee',zorder=-1,label='같은 수직 경로')
ax.axvline(0,color='black',lw=.7,ls='--')
ax.scatter([0,0],[0,-20],color=['black','red'],s=30,zorder=10)
ax.annotate('파지 직전',(0,0),xytext=(.35,3))
ax.annotate('삽입 20 mm',(0,-20),xytext=(.35,-18))
ax.set(xlabel='삽입선 대비 X 편차 (mm)',ylabel='파지 직전 대비 높이 (mm)',
       title='접근 확대: 약 20 mm 전에 새 수직선으로 정렬',xlim=(-2.5,2.5),ylim=(-25,85))
ax.grid(alpha=.2)

ax=fig.add_subplot(2,2,4)
for i,data in enumerate(variants):
    p=np.array([w['position_m'] for w in data['waypoints']])*1000
    deviation=np.linalg.norm(p-base,axis=1)
    ax.plot(np.arange(1,494),deviation,color=colors[i],lw=1.4,label=f'{i+1:02d}')
ax.axvspan(221,274,color='#eeeeee',zorder=-1)
ax.text(247.5,2.08,'정렬·삽입 유지',ha='center',fontsize=9)
ax.set(xlabel='Waypoint 번호',ylabel='기준 경로 대비 위치 편차 (mm)',
       title='작은 곡선 변화 후 보정 기준 경로에 복귀',xlim=(80,415),ylim=(-.05,2.3))
ax.grid(alpha=.2)
ax.legend(ncol=5,fontsize=8,loc='upper center',bbox_to_anchor=(.5,-.18))
fig.savefig(output/'경로_비교.png',dpi=160)
plt.close(fig)

with (output/'검증_요약.csv').open('w',newline='',encoding='utf-8-sig') as f:
    writer=csv.writer(f)
    writer.writerow(['파일','전체시간_초','최대노이즈_mm','꺾임점_dx_mm','꺾임점_dy_mm','삽입_XY_최대오차_mm','검증'])
    for r in records:
        writer.writerow([f"right_waypoints_curve_{r['variant']:02d}_20s.json",f"{r['total_s']:.6f}",
                         f"{r['max_position_deviation_mm']:.6f}",*r['corner_offset_mm'][:2],
                         r['max_insertion_xy_error_mm'],'PASS'])
(output/'설명.txt').write_text(f'''오른팔 곡선 노이즈 10개

기준: 기존 작은 곡선 노이즈 10개를 새 파지 직전 관절값으로 보정(파일당 493개 지점).
파지 직전 관절값: {reference['reference_joints_rad']}
저장 좌표계: {reference['coordinate_frame']}
수직 방향 기준: 글로벌 odom의 Z축(현재 arm_base_link Z축과 평행함을 확인).
검증 시 글로벌 파지 직전 XYZ(m): {reference['global_frame_verification']['reference_world_xyz_m']}
221~274번은 글로벌 X·Y 일정, Z축과 평행한 삽입·복귀 구간입니다.
파지 직전 XYZ(m): {reference['reference_xyz_m']}
241번과 253번은 사용자 입력 관절값과 정확히 동일합니다.
파일: right_waypoints_curve_01_20s.json ~ right_waypoints_curve_10_20s.json
실행 구간: 모든 파일 1~493번.
시간: 첫 waypoint부터 마지막 waypoint까지 각 20초. 기존 대기시간을 포함하며,
현재 로봇 자세에서 첫 waypoint로 정렬하는 시간은 별도입니다.

변형: 186번과 311번 상부 꺾임점에 XY 방향 0.4~1.0mm의 작은 위치 변화.
곡선 변화량을 부드럽게 키웠다가 줄여 기준 경로에 합류합니다. 자세 노이즈는 없습니다.
221번(파지 직전 약 20.537mm 위)부터 274번까지 새 X·Y로 정렬된 수직 구간입니다.
해당 구간의 관절값과 위치는 10개 파일에서 동일합니다. 기존 곡선 노이즈 크기와 방향은 유지했습니다.
241번 파지 직전 / 247번 20mm 삽입 / 253번 복귀 위치는 모든 파일에서 동일합니다.

유지한 대기: 8번 그리퍼 닫힘 후 1초, 186번 0.5초, 247번 1.5초, 311번 0.5초.
각 파일을 독립 ROS 도메인의 실제 플래너로 검증하고 20초로 시간 배정했습니다.
관절 제한, 명령 간 변화량, 수직 구간 XY 오차, 대기 구간, 목표 관절값을 검사했습니다.
실제 로봇 동작과 충돌 검사는 수행하지 않았습니다. 실행 중인 UI에는 적용하지 않았습니다.

경로_비교.png: 전체 경로와 작은 노이즈 구간 확대 비교.
검증_요약.csv: 파일별 시간·노이즈·삽입 오차.
_validation/: 기준 파일, 재생성 스크립트, 상세 검증 결과.
''',encoding='utf-8')
manifest=dict(reference=reference,files=10,waypoints_per_file=493,all_passed=True,
              max_total_error_s=max(r['total_error_s'] for r in records),
              max_insertion_xy_error_mm=max(r['max_insertion_xy_error_mm'] for r in records),
              max_command_step_rad=max(r['max_command_step_rad'] for r in records),records=records)
(output/'_validation'/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
archive=output.with_suffix('.zip')
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for p in sorted(output.rglob('*')):
        if p.is_file():z.write(p,Path(output.name)/p.relative_to(output))
print(json.dumps(dict(folder=str(output),archive=str(archive),files=10,all_passed=True,
                     max_total_error_s=manifest['max_total_error_s'],
                     max_insertion_xy_error_mm=manifest['max_insertion_xy_error_mm']),ensure_ascii=False,indent=2))

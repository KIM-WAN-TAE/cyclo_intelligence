import csv
import hashlib
import json
from pathlib import Path
import zipfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np

root=Path(__file__).resolve().parent.parent
font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
plt.rcParams['font.family']=font.get_name()
plt.rcParams['axes.unicode_minus']=False
validation=json.loads((root/'verification/validation.json').read_text())
assert validation['passed'] and len(validation['reports'])==11
for r in validation['reports']:
    assert r['output_sha256']==hashlib.sha256((root/r['file']).read_bytes()).hexdigest()
name='right_common_insertion_01_20s.json'
data=json.loads((root/name).read_text())
old=json.loads((root/'verification/inputs'/name).read_text())
ws=data['waypoints']
newp=np.array([w['position_m'] for w in ws])*1000
oldp=np.array([w['position_m'] for w in old['waypoints']])*1000
plan=np.load(root/'verification'/f'{Path(name).stem}_plan.npz')
t,tt,xyz=plan['t'],plan['target_times'],plan['xyz']*1000
pick=(t>=tt[219]-1e-8)&(t<=tt[274]+1e-8)

fig=plt.figure(figsize=(13,9),layout='constrained')
ax=fig.add_subplot(221,projection='3d')
for p in sorted(root.glob('right_*.json')):
    a=np.array([w['position_m'] for w in json.loads(p.read_text())['waypoints']]) * 1000
    ax.plot(*a.T,alpha=.4,lw=.8)
ax.plot(*oldp.T,color='black',ls='--',alpha=.5,lw=1,label='기존 01번')
ax.scatter(*newp[240],color='#dc2626',s=35,label='새 파지 직전점')
ax.set(xlabel='X (mm)',ylabel='Y (mm)',zlabel='Z (mm)',title='최종 11개 경로 · arm_base_link 기준')
ax.legend(fontsize=8)
ax=fig.add_subplot(222)
ax.plot(oldp[219:275,0],oldp[219:275,2],'--',color='gray',label='기존 직선')
ax.plot(newp[219:275,0],newp[219:275,2],color='#2563eb',lw=2,label='수정 직선')
ax.scatter(newp[[240,246],0],newp[[240,246],2],color=['#dc2626','#16a34a'],zorder=3)
ax.annotate('241 / 253: 파지 직전·복귀',newp[240,[0,2]],xytext=(8,6),textcoords='offset points',fontsize=9)
ax.annotate('247: 20 mm 아래',newp[246,[0,2]],xytext=(8,3),textcoords='offset points',fontsize=9)
ax.set(xlabel='X (mm)',ylabel='Z (mm)',title=f'X 고정: {newp[240,0]:.6f} mm',xlim=(newp[240,0]-2,oldp[240,0]+6))
ax.legend();ax.grid(alpha=.2)
ax=fig.add_subplot(223)
ax.plot(oldp[219:275,1],oldp[219:275,2],'--',color='gray',label='기존 직선')
ax.plot(newp[219:275,1],newp[219:275,2],color='#2563eb',lw=2,label='수정 직선')
ax.scatter(newp[[240,246],1],newp[[240,246],2],color=['#dc2626','#16a34a'],zorder=3)
ax.set(xlabel='Y (mm)',ylabel='Z (mm)',title=f'Y 고정: {newp[240,1]:.6f} mm')
ax.legend();ax.grid(alpha=.2)
ax=fig.add_subplot(224)
error=np.linalg.norm(xyz[pick,:2]-newp[240,:2],axis=1)
ax.plot(t[pick]-tt[219],error,color='#7c3aed')
ax.set(xlabel='직선 구간 상대시간 (s)',ylabel='XY 직선 이탈 (mm)',title=f'실제 플래너 보간 검증 · 최대 {error.max():.6f} mm')
ax.grid(alpha=.2)
fig.suptitle('새 파지점 반영 최종본 | 493점 × 11개 | 각 20초 | 로봇 실행 없음',fontsize=15)
fig.savefig(root/'final_path_comparison.png',dpi=180)
plt.close(fig)

with (root/'key_waypoints.csv').open('w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(['waypoint_1based','name','x_m','y_m','z_m']+[f'arm_r_joint{i}_rad' for i in range(1,8)]+['gripper_rad','dwell_s'])
    for i in [219,220,240,246,252,273,274]:
        w=ws[i]
        writer.writerow([i+1,w['name']]+w['position_m']+w['joint_positions_rad']+[w['dwell_s']])
maximum=max(r['max_vertical_xy_error_mm'] for r in validation['reports'])
text=f'''오른팔 새 파지점 최종본 v2 — 2026-11-05

01~10번 및 baseline: 총 11개, 각 493점.
이전 최종본 right_waypoints_common_insertion_20s_final_20261105는 변경하지 않았습니다.
UI에서 이 최종본 폴더의 JSON을 새로 불러오세요. 자동 로드나 실행은 하지 않았습니다.

241번 파지 직전 및 253번 복귀의 관절값(요청값 그대로):
{ws[240]['joint_positions_rad']}
기준 좌표계: arm_base_link / 손끝 링크: end_effector_r_link
파지 직전 XYZ (m): {ws[240]['position_m']}
247번 삽입 XYZ (m): {ws[246]['position_m']}
220~275번은 모두 같은 X, Y, 손끝 자세를 유지합니다.
247번은 파지 직전보다 Z 방향으로 20 mm 아래입니다.
접근·후퇴 경로에 위치 및 자세 변화를 연결했고, baseline의 직선도 유지했습니다.
기존 곡선 변형들은 같은 위치 이동을 적용하여 상대 위치 차이를 유지했습니다.

검증 결과:
- 모든 파일에서 요청한 241·253번 관절값과 정확히 일치.
- 저장한 직선점의 XY 편차 0; 플래너 JOINT 보간의 최대 XY 이탈 {maximum:.9f} mm.
- 11개 파일의 221~274번 공통 직선 구간 관절 궤적·상대시간 일치.
- 첫 점 도착 후 마지막 점까지 대기 포함 20초. 첫 점까지 정렬 시간은 별도.
- 기존 그리퍼 값 및 대기(8번 1초, 186번 0.5초, 247번 1.5초, 311번 0.5초) 유지.
- 관절 위치·속도 제한, 경로 연속성, FK/IK 일치 검증.
- 실제 플래너를 별도 ROS 도메인에서 publish_enabled=false, direct_action_enabled=false로 실행.
- 실제 로봇 동작 없음. 충돌 검사 및 실제 로봇 정밀도 검증은 수행하지 않았습니다.

최종 경로 그림: final_path_comparison.png
주요 지점 수치: key_waypoints.csv
재현 코드 및 검증 근거: verification/ (inputs는 수정 전 원본 사본)
'''
(root/'README.txt').write_text(text)
archive=root.with_suffix('.zip')
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for p in sorted(root.rglob('*')):
        if p.is_file():z.write(p,Path(root.name)/p.relative_to(root))
print(text)
print('ZIP:',archive)

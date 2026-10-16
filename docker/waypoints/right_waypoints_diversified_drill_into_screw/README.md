# Right-arm low-noise waypoints (24 variants)

현재 데이터셋의 기존 waypoint 591 최종점을 그대로 유지하면서 waypoint 590과 최종점 사이를 직선 보간하고, 끝에 드릴 삽입 및 1초 대기 동작을 추가했다.

- 파일 수: 24개 + nominal 1개
- 기존 waypoint 1–590: 변경 없음
- 기존 waypoint 591 최종점: 새 waypoint 604로 이동하며 수치 보존
- 직선 연결 추가 waypoint: 13개
- 직선 구간: waypoint 590–604, 총 14개 동일 간격
- waypoint 605: 드릴 삽입 목표 `[-0.8556843, -0.4173182, 0.7941009, -1.5980109, -0.8902505, 0.3639666, 0.4314350, 0.95]`, 도착 후 1초 대기
- 종료 waypoint: 605
- 실행 구간: waypoint 458–605
- 저장 좌표 기준 직선 이탈 최댓값: 0.000000000000 mm
- 대표 Waypoint UI preview 검수: 2개 모두 `JOINT_CONTINUOUS`
- 대표 UI FK 기준 직선 이탈 최댓값: 0.012774 mm
- 전체 수치 검수: 24/24 통과
- 검수 방식: 실행 API를 호출하지 않은 preview 및 수치 검증
- 변경 전 백업: `/tmp/right_waypoints_diversified_24_v2_low_noise_pre_bridge_20261001`

기존 직선 연결 검증 수치는 `simulation_report.json`과 `simulation_report.csv`, 궤적 비교는 `trajectory_visualization.png`에서 확인할 수 있다. 드릴 삽입점 정렬 내역과 변경 전후 해시는 `drill_endpoint_append_report.json`에 기록했다.

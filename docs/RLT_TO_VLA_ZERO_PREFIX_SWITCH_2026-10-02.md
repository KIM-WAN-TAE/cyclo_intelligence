# MLP→VLA 전환의 첫 요청만 prefix=0

2026-10-02. F2 최신 소스를 기준으로 제어 루프만 변경했다. 모델·학습·Replay·VLA 정규화 변경은 없다.

## 동작

- TT-RTC에서 MLP 활성 상태로 VLA 버튼을 누르면 기존 실행 버퍼를 끝까지 소비한다. 다음 MLP refill은 받지 않는다.
- 전환 요청의 generation을 증가시켜 이미 계산 중인 MLP 응답이 늦게 와도 버퍼에 들어가지 못하게 한다.
- 버퍼가 비면 현재 state/영상으로 VLA를 prefix=0 요청한다. 추론 중에는 마지막 관절 목표를 유지한다.
- 첫 VLA chunk는 기존 RobotClient의 실제 관절 피드백 기반 속도 제한 연결 구간으로 이어진다. F2에 이미 있던 닫힌 오른쪽 그리퍼의 0.95 유지 정책도 연결 구간 전체에서 보존한다.
- 응답이 정상적으로 버퍼에 들어가야 VLA 전환 완료로 응답한다. 이후 VLA 요청은 기존 TT-RTC 설정을 사용한다.
- VLA→MLP 및 MLP 연속 실행의 prefix 방식은 유지한다. 기본 prefix6 설정에서 VLA→MLP→VLA→MLP 반복 전환을 테스트했다.
- 새 영구 모드/전역 prefix 설정 없이 기존 `active=rlt, pending=base, request_mode=tt_rtc` 상태로 일회성 요청을 판별한다.
- 중복 전환 요청은 거절한다. STOP/UNLOAD는 pending 상태와 generation을 무효화한다.
- 첫 VLA 요청 실패/전환 시간 초과 시 기존 TT-RTC 실패 처리로 pause한다. 늦은 응답은 실행하지 않는다.
- STOP이 pending VLA 전환을 취소했는데 성공으로 응답할 수 있던 조건도 수정했다.

## 변경 파일

- `cyclo_brain/policy/common/runtime/main_runtime/control_loop.py`
- `cyclo_brain/policy/common/runtime/tests/test_control_loop.py`

## 검증

F2 cyclo_intelligence 컨테이너의 분리된 소스에서 pytest 112 passed:
제어 루프, 서비스 핸들러, TT-RTC 타임라인, 추론 요청기.
반복 전환, 100/200Hz 버퍼 소진, 일회성 prefix=0 및 이후 prefix6 복원, overlap 설정 호환,
늦은 MLP 응답 폐기, 중복 요청, STOP 취소, VLA 요청 실패, 전환 시간 초과, 기존 gripper 정책을 확인했다.
실제 모델/로봇 동작 검증은 수행하지 않았다.

## 운영 반영

원본 파일 해시 대조 후 백업하고 변경 파일만 적용한다.
백업: `/tmp/cyclo-switch-backup-20261002/`
테스트 로그: cyclo_intelligence 컨테이너 `/tmp/cyclo-switch-test-20261002/tests.log`
작업 중 `groot_server`는 정지 상태였다. 실행 중인 다른 컨테이너는 재시작하지 않는다.
다음 GR00T backend 시작 때 mount된 새 제어 코드가 로드된다.

## 실기 확인 순서

동일 모델 세션에서 VLA 실행 → MLP → VLA → MLP를 반복한다.
MLP→VLA 때 현재 chunk가 끝나고 추론 동안 잠시 유지한 뒤, 첫 요청 delay_steps=0,
다음 정상 refill delay_steps=기존 설정값인지 recording/로그에서 확인한다.
첫 구간 연결 길이는 실제 관절 상태와 VLA 첫 목표의 차이에 따라 달라진다.

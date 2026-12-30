# Cyclo Intelligence · 실시간 추론과 RL Token 학습

`cyclo_intelligence` · `feature/rl_playground_simplify` · [영문 README](README.md) · [빠른 실행](#빠른-실행)

<a name="system-architecture"></a>

## 시스템 아키텍처

**한국어** · [English](README.md#system-architecture)

작업자가 예측을 수정했다면 다음 관측을 만든 것은 수정된 동작입니다. 기록기는 **실제로 실행한 값과 그 결과를 함께 저장**해, 정책이 제안했지만 실행되지 않은 동작에 보상이 연결되는 일을 피합니다.

[![Cyclo · RL · 실행된 동작과 다음 관측을 연결한 학습](docs/architecture/system.ko.svg)](docs/architecture/system.ko.svg)

<details>
<summary>단계별 동작 설명</summary>

1. **실행 시각 조정** · TT-RTC가 이미 확정된 동작은 남겨 두고 새 예측으로 이후 구간을 갱신합니다. 새 목표가 늦으면 마지막 목표를 유지했다가 같은 위치에서 보간을 재개합니다.
2. **경험 기록** · 작업자가 제안 동작을 수정했다면 수정된 실행값을 기록합니다. 기록기는 이 값과 관측 변화, 결과를 함께 저장해 다음 학습에 사용합니다.
3. **정책 갱신** · 먼저 행동 모델이 기록된 동작을 모방합니다. 이후 두 가치 모델이 행동의 결과를 평가하고 성공 시범을 따르는 학습 항을 함께 사용해 정책을 갱신합니다. 새 체크포인트는 다음 추론에 사용할 수 있습니다.

</details>

<details>
<summary>세부 처리 흐름 보기 · Mermaid</summary>

```mermaid
flowchart TD
    A["Policy prediction"] --> B["Action timeline"]
    B --> C["Executed actions"]
    C --> D["Replay with outcomes"]
    D --> E["Actor warm-up"]
    E --> F["Critic and RL updates"]
    F --> G["Updated policy"]
    classDef source fill:#f3f7fb,stroke:#96b9de,color:#18324e,stroke-width:2px
    class A source
    classDef operation fill:#e0eaf5,stroke:#709fd2,color:#18324e,stroke-width:2px
    class B,C,D,E,F operation
    classDef result fill:#22466d,stroke:#22466d,color:#ffffff,stroke-width:2px
    class G result
```

</details>

<details>
<summary>관련 소스와 인터페이스</summary>

[`rlt_recorder.py`](cyclo_data/cyclo_data/recorder/rlt_recorder.py) · [`stage2.py`](cyclo_brain/algorithm/rl/rlt/stage2.py) · [`tt_rtc_timeline.py`](cyclo_brain/policy/common/runtime/main_runtime/tt_rtc_timeline.py)

</details>

## 빠른 실행

<details>
<summary>이 브랜치 내려받기</summary>

```bash
git clone --branch feature/rl_playground_simplify --single-branch https://github.com/KIM-WAN-TAE/cyclo_intelligence.git
cd cyclo_intelligence
```

</details>

저장소 루트에서 실행합니다.

```bash
python3 -m pytest -q cyclo_brain/policy/common/runtime/tests/test_tt_rtc_timeline.py
```

Python 3, NumPy, pytest로 동작 큐 테스트 11개를 실행합니다. 예측 지연과 확정된 구간의 보존을 확인하며 모델은 학습하지 않습니다.

[전체 실행 환경과 기여 내역](README.md)

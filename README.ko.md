# Cyclo Intelligence · K1 HX4 물 따르기 학습

`cyclo_intelligence` · `feature/k1-hx4-water-pouring-handoff` · [영문 README](README.md) · [빠른 실행](#빠른-실행)

**[학습 코드](cyclo_brain/policy/k1_auto_onpolicy/k1_auto/)** · [인수인계 및 실행 방법](cyclo_brain/policy/k1_auto_onpolicy/README.md) · [학습 규칙](cyclo_brain/policy/k1_auto_onpolicy/BC_RULES.md)

[![K1이 양손으로 물병을 열고 컵에 물을 따른 뒤 뚜껑을 다시 닫는 MuJoCo 시연](docs/media/water_pouring_demo.gif)](docs/media/water_pouring_demo.mp4)

**[MP4 영상 보기](docs/media/water_pouring_demo.mp4)** · 27초 · 무음

MuJoCo에서 [`left_0004` 시연 기록](https://github.com/KIM-WAN-TAE/k1-mujoco-water-pouring/blob/74657250d8c1a2a984805ef19368aa716b82ff7a/docs/media/provenance.json)을 재생한 영상입니다. 학습한 정책의 성능은 별도의 무보조 평가로 측정합니다.

<a name="system-architecture"></a>

## 시스템 아키텍처

**한국어** · [English](README.md#system-architecture)

개발 평가 24건에서 완주가 늘어도 확장 평가 48건에서 줄면 기존 최고 모델을 유지합니다. **실제로 개발 평가에서는 21/24에서 22/24로 늘었지만, 확장 평가에서는 36/48에서 35/48로 줄었습니다.** 이 경우 목표 달성 기록은 남기고 모델은 교체하지 않습니다.

[![K1 HX4 · 물 따르기 정책 학습과 모델 채택 기준](docs/architecture/k1-hx4-training.ko.svg)](docs/architecture/k1-hx4-training.ko.svg)

[실행 환경과 인수인계](cyclo_brain/policy/k1_auto_onpolicy/README.md) · [실험 기록과 판정 규칙](cyclo_brain/policy/k1_auto_onpolicy/BC_RULES.md) · [후보 채택 코드](cyclo_brain/policy/k1_auto_onpolicy/k1_auto/progression.py#L115-L175)

<details>
<summary>단계별 동작 설명</summary>

1. **초기 조건을 맞춥니다.** 별도 패키지의 행동 복제 모델과 원본 시연 48개를 검증합니다. 50,000스텝 학습한 모델에서 출발해 현재 정책으로 MuJoCo 궤적을 새로 수집합니다.
2. **후보 정책을 학습합니다.** 같은 초기 상태에서 반대 방향으로 탐색한 결과와 시연을 DAPG 학습에 사용합니다. 같은 구간에서 실패가 반복되면 그 구간을 집중적으로 학습하고, 실제로 복구에 성공한 궤적만 복구 시연으로 추가합니다.
3. **같은 조건에서 비교합니다.** 기존 정책과 후보를 같은 초기 상태에서 보조 없이 실행합니다. 일반 조건과 외란 조건을 나눠 뚜껑 분리, 물 투입, 안착, 체결, 완주 중 어느 단계에서 결과가 달라지는지 확인합니다.
4. **최고 모델을 결정합니다.** 학습에 쓰지 않은 배치로 평가합니다. 개발 평가의 총 완주 횟수가 늘고, 두 평가 모두에서 일반·외란별 완주 횟수가 줄지 않아야 후보를 채택합니다. 두 평가 집합 모두 모델 선택에 사용합니다.

</details>

<details>
<summary>학습과 후보 판정 흐름 · Mermaid</summary>

```mermaid
flowchart TD
    A["행동 복제 모델과 시연 48개"] --> B["현재 정책으로 MuJoCo 궤적 수집"]
    B --> C["DAPG로 후보 학습"]
    C --> D{"같은 조건에서 무보조 비교"}
    D -->|단계별 지표 하락| R["직전 검증 지점으로 복귀"]
    R --> B
    D -->|학습 계속| B
    D -->|평가 진행| E["개발 평가 24건"]
    E -->|교체 조건 충족 또는 첫 목표 달성| F["확장 평가 48건"]
    E -->|그 외| G["기존 최고 모델 유지"]
    F --> H{"개발 완주가 늘고 두 평가의 조건별 완주가 유지됐는가?"}
    H -->|예| I["최고 모델 교체"]
    H -->|아니요| G
    classDef source fill:#f3f7fb,stroke:#96b9de,color:#18324e,stroke-width:2px
    class A source
    classDef operation fill:#e0eaf5,stroke:#709fd2,color:#18324e,stroke-width:2px
    class B,C,R operation
    classDef decision fill:#bdd3ea,stroke:#3c7bbe,color:#162d46,stroke-width:2px
    class D,E,F,H decision
    classDef result fill:#22466d,stroke:#22466d,color:#ffffff,stroke-width:2px
    class G,I result
```

</details>

<details>
<summary>Cyclo 플랫폼의 시연 녹화와 정책 실행</summary>

시연을 녹화하는 세션과 학습된 정책을 실행하는 세션은 같은 관리 노드에서 시작합니다. 녹화 데이터가 학습을 거쳐 체크포인트가 되면 두 경로가 연결됩니다.

```mermaid
flowchart TD
    A["Session request"] --> B["Orchestrator"]
    B -->|record| C["Cyclo Data"]
    C --> D["Demonstrations"]
    D -->|training| E["Policy checkpoint"]
    E --> F["Cyclo Brain"]
    B -->|inference session| F
    F --> G["Action targets"]
    classDef source fill:#f3f7fb,stroke:#96b9de,color:#18324e,stroke-width:2px
    class A source
    classDef operation fill:#e0eaf5,stroke:#709fd2,color:#18324e,stroke-width:2px
    class B,C,D,E,F operation
    classDef result fill:#22466d,stroke:#22466d,color:#ffffff,stroke-width:2px
    class G result
```

[`orchestrator/README.md`](orchestrator/README.md) · [`cyclo_data/README.md`](cyclo_data/README.md) · [`cyclo_brain/README.md`](cyclo_brain/README.md) · [`interfaces/`](interfaces/)

</details>

## 빠른 실행

<details>
<summary>이 브랜치 내려받기</summary>

```bash
git clone --branch feature/k1-hx4-water-pouring-handoff --single-branch https://github.com/KIM-WAN-TAE/cyclo_intelligence.git
cd cyclo_intelligence
```

</details>

저장소 루트에서 실행합니다.

```bash
python3 -m pytest -q test_install_sh.py
```

Python 3, Bash, pytest로 설치 스크립트 테스트 11개를 실행합니다. 임시 디렉터리와 모의 명령을 사용하며 녹화나 추론은 시작하지 않습니다.

[전체 실행 환경과 기여 내역](README.md)

# Cyclo Intelligence · 시연 녹화와 정책 실행

`cyclo_intelligence` · `main` · [영문 README](README.md) · [빠른 실행](#빠른-실행)

<a name="system-architecture"></a>

## 시스템 아키텍처

**한국어** · [English](README.md#system-architecture)

시연 녹화와 추론은 별도 세션입니다. Cyclo Data가 관측과 행동을 짝지어 기록하고, 학습이 만든 **체크포인트**를 Cyclo Brain이 읽어 새 관측에 맞는 행동을 예측합니다.

[![Cyclo · 시연 데이터에서 정책 실행까지](docs/architecture/system.ko.svg)](docs/architecture/system.ko.svg)

<details>
<summary>단계별 동작 설명</summary>

1. **세션 선택** · 오케스트레이터가 사용자 요청과 세션 상태를 관리합니다. 작업 순서를 행동 트리로 실행할 때는 별도 프로세스가 ROS 2 서비스로 관리 노드와 통신합니다.
2. **시연 저장** · 녹화 세션에서 Cyclo Data가 관측과 행동을 기록하고 학습용 데이터로 변환합니다. 학습 단계에서 이 데이터로 모델을 갱신해 체크포인트를 저장합니다.
3. **정책 실행** · 추론 세션에서는 Cyclo Brain이 선택한 체크포인트를 읽고 새 관측에서 행동 목표를 계산합니다. 실행 결과가 다음 관측이 되고 세션 종료는 관리 노드가 조율합니다.

</details>

<details>
<summary>세부 처리 흐름 보기 · Mermaid</summary>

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

</details>

<details>
<summary>관련 소스와 인터페이스</summary>

[`orchestrator/README.md`](orchestrator/README.md) · [`cyclo_data/README.md`](cyclo_data/README.md) · [`cyclo_brain/README.md`](cyclo_brain/README.md) · [`interfaces/`](interfaces/)

</details>

## 빠른 실행

<details>
<summary>이 브랜치 내려받기</summary>

```bash
git clone --branch main --single-branch https://github.com/KIM-WAN-TAE/cyclo_intelligence.git
cd cyclo_intelligence
```

</details>

저장소 루트에서 실행합니다.

```bash
python3 -m pytest -q test_install_sh.py
```

Python 3, Bash, pytest로 설치 스크립트 테스트 11개를 실행합니다. 임시 디렉터리와 모의 명령을 사용하며 녹화나 추론은 시작하지 않습니다.

[전체 실행 환경과 기여 내역](README.md)

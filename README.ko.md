# K1 · 보행에서 양팔 파지로

`cyclo_intelligence` · `feature/k1-fetchman-xr1` · [영문 README](README.md) · [빠른 실행](#빠른-실행)

<a name="system-architecture"></a>

## 시스템 아키텍처

**한국어** · [English](README.md#system-architecture)

보행 상태 28개 중 각속도 3개와 발 접촉값 2개를 제외하고 **관절각 23개만 이름으로 재정렬**합니다. 단독 실행은 이 변환을 확인하며, 양팔로 상자를 옮기는 동작은 전체 시뮬레이션에서 실행합니다.

[![Cyclo · K1 · 보행 상태에서 파지용 관절각 분리](docs/architecture/system.ko.svg)](docs/architecture/system.ko.svg)

<details>
<summary>단계별 동작 설명</summary>

1. **이동 목표 생성** · FetchMan이 연속 영상 두 장과 28개 상태값을 읽어 몸체 기준 이동 목표를 예측합니다. SONIC이 목표를 따라 선반까지 걸어갑니다.
2. **자세 전달** · 변환기가 각속도 3개와 발 접촉값 2개를 관절각과 구분합니다. 두 모델의 관절 이름이 정확히 일치하는지 검사하고 관절각 23개만 XR-1 순서로 저장합니다.
3. **운반과 배치** · 전체 시뮬레이션에서는 XR-1이 팔을 제어해 물체를 들고, 보행 후 테이블에 내려놓습니다. 아래 단독 실행은 연결 지점인 관절 변환까지만 확인합니다.

</details>

<details>
<summary>세부 처리 흐름 보기 · Mermaid</summary>

```mermaid
flowchart TD
    A["Two frames and robot state"] --> B["FetchMan"]
    B --> C["SONIC approach"]
    C --> D["Reorder 23 joints"]
    D --> E["XR-1 grasp"]
    E --> F["Carry and place"]
    classDef source fill:#f3f7fb,stroke:#96b9de,color:#18324e,stroke-width:2px
    class A source
    classDef operation fill:#e0eaf5,stroke:#709fd2,color:#18324e,stroke-width:2px
    class B,C,D,E operation
    classDef result fill:#22466d,stroke:#22466d,color:#ffffff,stroke-width:2px
    class F result
```

</details>

<details>
<summary>관련 소스와 인터페이스</summary>

[`robot_state.py`](examples/k1_fetchman_xr1/robot_state.py) · [`demo.py`](examples/k1_fetchman_xr1/demo.py) · [`examples/k1_fetchman_xr1/simulation/README.md`](examples/k1_fetchman_xr1/simulation/README.md)

</details>

## 빠른 실행

<details>
<summary>이 브랜치 내려받기</summary>

```bash
git clone --branch feature/k1-fetchman-xr1 --single-branch https://github.com/KIM-WAN-TAE/cyclo_intelligence.git
cd cyclo_intelligence
```

</details>

저장소 루트에서 실행합니다.

```bash
cd examples/k1_fetchman_xr1
python3 robot_state.py state.json --output outputs/joints.json
```

Python 3.12에서 관절각 23개와 발 접촉 상태 두 개를 확인합니다. `outputs/joints.json`에는 재정렬한 관절각만 저장됩니다.

[전체 실행 환경과 기여 내역](README.md)

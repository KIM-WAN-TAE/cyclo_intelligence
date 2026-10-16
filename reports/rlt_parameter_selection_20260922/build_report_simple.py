#!/usr/bin/env python3
"""Create a short, non-expert-friendly TT-RTC/RLT parameter guide."""

from pathlib import Path

from build_report import CONTENT_W, H, M, NAVY, Report, W


BLUE = (0.12, 0.29, 0.56)
MID_BLUE = (0.35, 0.50, 0.71)
PALE_BLUE = (0.92, 0.95, 0.98)
PALE_BLUE_2 = (0.86, 0.91, 0.97)
PALE_GRAY = (0.95, 0.96, 0.97)
TEXT = (0.07, 0.13, 0.22)
MUTED = (0.34, 0.40, 0.49)
LINE = (0.75, 0.80, 0.87)
WHITE = (1, 1, 1)


def card(r, x, y, w, title, value, note, strong=False):
    fill = PALE_BLUE_2 if strong else PALE_GRAY
    r.rect(x, y, w, 105, fill, LINE, 9, 1)
    r.text(x + 14, y + 12, w - 28, title, 11, True, BLUE)
    r.text(x + 14, y + 40, w - 28, value, 19, True, NAVY)
    r.text(x + 14, y + 76, w - 28, note, 8.2, False, MUTED)


def simple_callout(r, y, title, body, height=76):
    r.rect(M, y, CONTENT_W, height, PALE_BLUE, None, 8)
    r.rect(M, y, 5, height, BLUE, None, 2)
    r.text(M + 15, y + 10, CONTENT_W - 28, title, 10.5, True, BLUE)
    r.text(M + 15, y + 34, CONTENT_W - 28, body, 9.5, False, TEXT)


def build() -> None:
    output = Path(__file__).resolve().parent / "TT_RTC_RLT_core_parameter_guide_20260922.pdf"
    r = Report(output)

    # Page 1: answer first
    r.start()
    r.text(M, 52, CONTENT_W, "쉬운 설명 · 2026-09-22", 9, True, BLUE)
    r.text(M, 116, CONTENT_W, "결론부터 말하면", 30, True, NAVY)
    r.text(M, 174, CONTENT_W, "두 번 나누어 학습하면 됩니다.", 22, True, NAVY)
    r.text(M, 222, CONTENT_W, "현재 로봇과 7분 분량의 데이터를 기준으로 정한 시작값입니다.", 12, False, MUTED)

    card(r, M, 285, 243, "첫 번째 학습", "한 번에 16개씩", "총 5,000번 반복", True)
    card(r, M + 263, 285, 248, "두 번째 학습", "한 번에 32개씩", "우선 1,500번 반복", True)

    simple_callout(r, 421, "왜 두 번째 학습은 1,500번만 하나요?",
                   "데이터가 약 7분으로 많지 않습니다. 너무 오래 반복하면 새로운 상황을 배우기보다 기존 데이터를 외울 수 있습니다.", 82)

    simple_callout(r, 525, "로봇에 적용하기 전에 한 가지 더 확인합니다.",
                   "새 동작을 계산하는 시간이 0.35초보다 느리면, 기다리는 동안 사용할 동작을 6개에서 8~9개로 늘려야 합니다.", 82)

    r.text(M, 650, CONTENT_W, "기억할 숫자는 세 가지입니다.", 13, True, NAVY, "center")
    r.text(M, 696, CONTENT_W, "16 / 5,000     ·     32 / 1,500     ·     0.35초", 19, True, BLUE, "center")
    r.text(M, 735, CONTENT_W, "첫 번째 학습     ·     두 번째 학습     ·     실행 속도 기준", 8.5, False, MUTED, "center")
    r.end()

    # Page 2: explain terms
    r.start("용어 설명")
    y = r.title("1. 숫자의 뜻부터 쉽게 보기", "설정 화면에서 자주 보는 단어 네 개만 알면 됩니다.")
    terms = [
        ("Batch", "한 번에 보는 데이터 수", "Batch 16은 사진과 로봇 상태를 한 번에 16개씩 보고 학습한다는 뜻입니다."),
        ("Step", "공부를 반복하는 횟수", "5,000 step은 학습 계산을 5,000번 반복한다는 뜻입니다."),
        ("Prefix", "기다리는 동안 쓸 예비 동작", "새 계산이 끝날 때까지 로봇이 멈추지 않도록 미리 준비해 둔 동작입니다."),
        ("p99", "거의 가장 느릴 때의 계산 시간", "500번 측정했다면 가장 느린 몇 번까지 포함해 보는 안전 기준입니다."),
    ]
    for idx, (term, plain, detail) in enumerate(terms):
        fill = PALE_BLUE if idx % 2 == 0 else PALE_GRAY
        r.rect(M, y, CONTENT_W, 112, fill, None, 8)
        r.text(M + 16, y + 15, 115, term, 16, True, BLUE)
        r.text(M + 137, y + 15, CONTENT_W - 153, plain, 12, True, NAVY)
        r.text(M + 137, y + 49, CONTENT_W - 153, detail, 9.4, False, TEXT)
        y += 130

    simple_callout(r, y + 3, "이 보고서의 기준",
                   "평균 속도가 빨라도 가끔 계산이 늦으면 로봇 동작이 끊길 수 있습니다. 그래서 평균이 아니라 p99를 확인합니다.", 74)
    r.end()

    # Page 3: system flow
    r.start("동작 구조")
    y = r.title("2. 로봇 동작은 이렇게 만들어집니다", "카메라를 보고, 기본 동작을 만든 뒤, 작은 모델이 한 번 더 다듬습니다.")

    boxes = [
        ("1", "카메라로 본다", "물체와 로봇 자세 확인"),
        ("2", "VLA가 계획한다", "앞으로 할 동작 예측"),
        ("3", "MLP가 다듬는다", "나사 체결 동작 보정"),
        ("4", "로봇이 실행한다", "보정된 동작 사용"),
    ]
    x = M
    for i, (num, title, note) in enumerate(boxes):
        r.rect(x, y, 110, 112, PALE_BLUE if i % 2 == 0 else PALE_GRAY, MID_BLUE, 9, 1.1)
        r.rect(x + 40, y + 10, 30, 30, BLUE, None, 15)
        r.text(x + 40, y + 16, 30, num, 11, True, WHITE, "center")
        r.text(x + 7, y + 52, 96, title, 10.5, True, NAVY, "center")
        r.text(x + 9, y + 81, 92, note, 7.8, False, MUTED, "center")
        if i < 3:
            r.text(x + 112, y + 40, 23, "→", 17, True, BLUE, "center")
        x += 134
    y += 150

    r.text(M, y, CONTENT_W, "로봇이 멈추지 않게 하는 방법", 14, True, NAVY)
    y += 37
    r.rect(M, y, 203, 88, PALE_GRAY, MID_BLUE, 8, 1.1)
    r.text(M, y + 15, 203, "미리 준비한 동작 6개", 14, True, NAVY, "center")
    r.text(M + 12, y + 50, 179, "새 계산을 기다리는 동안 사용", 8.2, False, MUTED, "center")
    r.text(M + 210, y + 26, 37, "+", 20, True, BLUE, "center")
    r.rect(M + 254, y, 257, 88, PALE_BLUE, BLUE, 8, 1.1)
    r.text(M + 254, y + 15, 257, "새로 보정한 동작 10개", 14, True, NAVY, "center")
    r.text(M + 266, y + 50, 233, "다음에 실행할 동작", 8.2, False, MUTED, "center")
    y += 118

    simple_callout(r, y, "왜 6개가 문제일 수 있나요?",
                   "로봇은 1초에 15번 움직입니다. 동작 6개는 0.4초 분량입니다. 그런데 실제 계산은 느릴 때 약 0.55초가 걸렸습니다.", 84)
    y += 106

    r.text(M, y, CONTENT_W, "계산 시간이 0.35초 이하면", 12, True, NAVY)
    r.rect(M, y + 31, 220, 46, PALE_BLUE_2, BLUE, 7, 1)
    r.text(M, y + 42, 220, "기존 6개를 그대로 사용", 11.5, True, NAVY, "center")
    r.text(M + 233, y + 39, 45, "그보다\n느리면", 8.5, True, MUTED, "center")
    r.rect(M + 291, y + 31, 220, 46, PALE_GRAY, MID_BLUE, 7, 1)
    r.text(M + 291, y + 42, 220, "8~9개로 늘려 다시 학습", 11.5, True, NAVY, "center")
    r.end()

    # Page 4: why numbers and procedure
    r.start("선택 이유와 실행 순서")
    y = r.title("3. 왜 이 숫자를 골랐나요?", "많이 학습시키는 것보다 데이터 크기에 맞춰 멈추는 것이 중요합니다.")

    stats = [("30개", "작업 기록"), ("약 7분", "전체 데이터"), ("17회", "성공"), ("13회", "실패")]
    x = M
    for value, label in stats:
        r.rect(x, y, 116, 72, PALE_BLUE if label in {"작업 기록", "성공"} else PALE_GRAY, None, 8)
        r.text(x, y + 10, 116, value, 18, True, BLUE, "center")
        r.text(x, y + 43, 116, label, 8.3, False, MUTED, "center")
        x += 131
    y += 103

    rows = [
        ("첫 번째 학습", "한 번에 16개", "5,000번", "현재 Jetson에서 안정적으로 동작"),
        ("두 번째 학습", "한 번에 32개", "우선 1,500번", "작은 모델이라 32개 처리 가능"),
    ]
    y = r.table(M, y, [118, 112, 100, 181], ["구분", "한 번에", "반복", "이유"], rows, 9.0)
    y += 18

    simple_callout(r, y, "1,500번을 먼저 권하는 이유",
                   "두 번째 학습용 데이터는 서로 비슷한 장면이 많습니다. 1,500번이면 전체 데이터를 약 16번 보는 셈입니다. 먼저 여기서 성능을 확인한 뒤 필요할 때만 더 학습합니다.", 90)
    y += 115

    r.text(M, y, CONTENT_W, "실제로 진행할 순서", 14, True, NAVY)
    y += 37
    steps = [
        ("1", "첫 번째 학습을 5,000번까지 끝냅니다."),
        ("2", "두 번째 학습 모델을 1,000·1,500·2,000번에 각각 저장합니다."),
        ("3", "계산 속도를 500번 측정합니다."),
        ("4", "로봇에 보내지 않고 동작이 끊기거나 튀는지 먼저 확인합니다."),
        ("5", "실제 나사 체결을 20번 시험하고 가장 잘되는 모델을 고릅니다."),
    ]
    for num, text in steps:
        r.rect(M, y, 30, 30, BLUE, None, 15)
        r.text(M, y + 6, 30, num, 10.5, True, WHITE, "center")
        r.text(M + 43, y + 3, CONTENT_W - 43, text, 9.5, False, TEXT)
        y += 49

    simple_callout(r, y + 7, "최종 선택 기준",
                   "학습 화면의 숫자가 가장 낮은 모델이 아니라, 실제 성공 횟수가 많고 작업 시간이 짧은 모델을 선택합니다.", 72)
    r.end()

    r.finish()


if __name__ == "__main__":
    build()

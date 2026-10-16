#!/usr/bin/env python3
"""Render the TT-RTC/RLT parameter report as a deterministic Korean PDF."""

from __future__ import annotations

import math
from pathlib import Path

import cairo
import gi

gi.require_version("Pango", "1.0")
gi.require_version("PangoCairo", "1.0")
gi.require_version("Rsvg", "2.0")
from gi.repository import Pango, PangoCairo, Rsvg  # noqa: E402


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "TT_RTC_RLT_parameter_selection_report_20260922.pdf"
W, H = 595.28, 841.89
M = 42.0
CONTENT_W = W - 2 * M

NAVY = (0.063, 0.137, 0.247)
BLUE = (0.129, 0.310, 0.600)
MID_BLUE = (0.290, 0.475, 0.760)
GREEN = (0.145, 0.570, 0.390)
ORANGE = (0.875, 0.560, 0.165)
RED = (0.820, 0.315, 0.315)
TEXT = (0.075, 0.137, 0.230)
MUTED = (0.345, 0.405, 0.505)
LINE = (0.780, 0.820, 0.875)
PALE_BLUE = (0.935, 0.960, 1.000)
PALE_GREEN = (0.910, 0.975, 0.940)
PALE_ORANGE = (1.000, 0.955, 0.875)
PALE_PURPLE = (0.945, 0.930, 1.000)
WHITE = (1, 1, 1)


class Report:
    def __init__(self, output: Path = OUT) -> None:
        self.surface = cairo.PDFSurface(str(output), W, H)
        self.ctx = cairo.Context(self.surface)
        self.page_no = 0

    def color(self, rgb) -> None:
        self.ctx.set_source_rgb(*rgb)

    def rect(self, x, y, w, h, fill, stroke=None, radius=0, line_width=1) -> None:
        c = self.ctx
        if radius:
            r = min(radius, w / 2, h / 2)
            c.new_sub_path()
            c.arc(x + w - r, y + r, r, -math.pi / 2, 0)
            c.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
            c.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
            c.arc(x + r, y + r, r, math.pi, 3 * math.pi / 2)
            c.close_path()
        else:
            c.rectangle(x, y, w, h)
        self.color(fill)
        c.fill_preserve()
        if stroke:
            self.color(stroke)
            c.set_line_width(line_width)
            c.stroke()
        else:
            c.new_path()

    def layout(self, text, width, size=10, bold=False, color=TEXT, align="left", spacing=2):
        layout = PangoCairo.create_layout(self.ctx)
        layout.set_width(int(width * Pango.SCALE))
        layout.set_wrap(Pango.WrapMode.WORD_CHAR)
        layout.set_spacing(int(spacing * Pango.SCALE))
        layout.set_alignment({"left": Pango.Alignment.LEFT, "center": Pango.Alignment.CENTER, "right": Pango.Alignment.RIGHT}[align])
        desc = Pango.FontDescription("Noto Sans CJK KR")
        desc.set_absolute_size(size * Pango.SCALE)
        desc.set_weight(Pango.Weight.BOLD if bold else Pango.Weight.NORMAL)
        layout.set_font_description(desc)
        layout.set_text(str(text), -1)
        return layout, color

    def text(self, x, y, width, text, size=10, bold=False, color=TEXT, align="left", spacing=2):
        layout, rgb = self.layout(text, width, size, bold, color, align, spacing)
        self.ctx.move_to(x, y)
        self.color(rgb)
        PangoCairo.show_layout(self.ctx, layout)
        _, logical = layout.get_pixel_extents()
        return logical.height

    def line(self, x1, y1, x2, y2, color=LINE, width=1, dash=None) -> None:
        self.ctx.save()
        self.color(color)
        self.ctx.set_line_width(width)
        if dash:
            self.ctx.set_dash(dash)
        self.ctx.move_to(x1, y1)
        self.ctx.line_to(x2, y2)
        self.ctx.stroke()
        self.ctx.restore()

    def start(self, section=None) -> None:
        self.page_no += 1
        self.color(WHITE)
        self.ctx.paint()
        if section:
            self.text(M, 19, CONTENT_W, section, 7.5, True, BLUE, "right")
            self.line(M, 34, W - M, 34, LINE, 0.7)

    def end(self) -> None:
        self.line(M, H - 28, W - M, H - 28, LINE, 0.6)
        self.text(M, H - 23, CONTENT_W, f"ROBOTIS · TT-RTC + RL Token 파라미터 선택 · {self.page_no}", 7, False, MUTED, "right")
        self.surface.show_page()

    def title(self, title, subtitle=None):
        y = 48
        y += self.text(M, y, CONTENT_W, title, 21, True, NAVY, spacing=3)
        if subtitle:
            y += 7
            y += self.text(M, y, CONTENT_W, subtitle, 9, False, MUTED)
        y += 8
        self.line(M, y, W - M, y, BLUE, 2)
        return y + 13

    def callout(self, x, y, w, text, fill=PALE_GREEN, accent=GREEN, title=None, h=None):
        layout, _ = self.layout(text, w - 26, 9.5, False, TEXT, spacing=2)
        _, logical = layout.get_pixel_extents()
        title_h = 17 if title else 0
        height = h or max(45, logical.height + 20 + title_h)
        self.rect(x, y, w, height, fill, None, 7)
        self.rect(x, y, 5, height, accent, None, 2)
        yy = y + 9
        if title:
            self.text(x + 14, yy, w - 24, title, 10, True, accent)
            yy += 18
        self.text(x + 14, yy, w - 24, text, 9.5, False, TEXT)
        return height

    def bullet(self, x, y, w, items, size=9.5, gap=5):
        for item in items:
            self.rect(x, y + 6, 4, 4, BLUE, None, 2)
            h = self.text(x + 12, y, w - 12, item, size, False, TEXT)
            y += h + gap
        return y

    def table(self, x, y, widths, headers, rows, font=8.2, header_font=8.5, padding=6):
        total = sum(widths)
        header_h = 28
        self.rect(x, y, total, header_h, NAVY)
        xx = x
        for width, value in zip(widths, headers):
            self.text(xx + padding, y + 7, width - 2 * padding, value, header_font, True, WHITE)
            xx += width
        y += header_h
        for ridx, row in enumerate(rows):
            layouts = [self.layout(value, width - 2 * padding, font, cidx == 0, TEXT, spacing=1.5)[0] for cidx, (width, value) in enumerate(zip(widths, row))]
            heights = [layout.get_pixel_extents()[1].height for layout in layouts]
            rh = max(27, max(heights) + 2 * padding)
            self.rect(x, y, total, rh, (0.970, 0.980, 0.993) if ridx % 2 else WHITE, LINE)
            xx = x
            for width, value, layout in zip(widths, row, layouts):
                self.line(xx, y, xx, y + rh, LINE, 0.6)
                self.ctx.move_to(xx + padding, y + padding)
                self.color(TEXT)
                PangoCairo.show_layout(self.ctx, layout)
                xx += width
            self.line(x + total, y, x + total, y + rh, LINE, 0.6)
            y += rh
        return y

    def svg(self, filename, x, y, w, h) -> None:
        handle = Rsvg.Handle.new_from_file(str(ROOT / filename))
        viewport = Rsvg.Rectangle()
        viewport.x, viewport.y, viewport.width, viewport.height = x, y, w, h
        handle.render_document(self.ctx, viewport)

    def finish(self) -> None:
        self.surface.finish()


def build() -> None:
    r = Report()

    # 1. Cover
    r.start()
    r.text(M, 58, CONTENT_W, "ENGINEERING DECISION REPORT · 2026-09-22", 9, True, BLUE)
    r.text(M, 126, CONTENT_W, "Jetson Orin 기반", 27, True, NAVY)
    r.text(M, 174, CONTENT_W, "TT-RTC + RL Token", 31, True, NAVY)
    r.text(M, 230, CONTENT_W, "학습 파라미터 선택 보고서", 27, True, NAVY)
    r.text(M, 301, CONTENT_W, "F2 양팔 로봇 · Drill into Screw · 15 Hz · 16D action", 13, False, MUTED)
    r.rect(M, 360, CONTENT_W, 126, PALE_BLUE, None, 10)
    r.text(M + 18, 376, CONTENT_W - 36, "대상", 9, True, BLUE)
    r.text(M + 18, 398, CONTENT_W - 36, "Task_Inference_0922_MCAP_lerobot_v21", 12, True, NAVY)
    r.text(M + 18, 430, CONTENT_W - 36, "기준 체크포인트", 9, True, BLUE)
    r.text(M + 18, 452, CONTENT_W - 36, "groot/Dongkkka/drill_60k_new", 12, True, NAVY)
    r.callout(M, 520, CONTENT_W,
              "Stage 1은 batch 16 / 5,000 step을 유지한다. Stage 2는 feature batch 2, optimizer batch 32, critic 1,500 step에서 먼저 평가한다. 단, prefix 6을 쓰려면 warmed end-to-end p99가 350 ms 이하여야 한다.",
              PALE_GREEN, GREEN, "최종 권고", 103)
    r.text(M, 674, CONTENT_W, "근거 구분", 11, True, NAVY)
    labels = [("관측", PALE_BLUE, BLUE), ("논문", PALE_PURPLE, (0.38, 0.28, 0.66)), ("권고", PALE_GREEN, GREEN), ("제약", PALE_ORANGE, ORANGE)]
    x = M
    for label, fill, color in labels:
        r.rect(x, 704, 76, 28, fill, None, 14)
        r.text(x, 711, 76, label, 9, True, color, "center")
        x += 90
    r.end()

    # 2. Executive decision
    r.start("의사결정 요약")
    y = r.title("1. 의사결정 요약", "숫자를 그대로 복사하지 않고 데이터 크기·시간축·Orin 메모리에 맞춰 선택한다.")
    rows = [
        ("TT-RTC", "prefix 6은 p99≤350 ms일 때만", "6 step=400 ms, 안전 여유 50 ms"),
        ("Stage 1", "batch 16 · 5,000 step", "12.6 frame-pass, 논문 2k~10k 범위"),
        ("Replay", "feature batch 2 · C10 · stride 2", "VLA feature 메모리와 논문 구조 반영"),
        ("Stage 2", "batch 32 · critic 1,500", "15.7 replay-pass, 1k/2k 비교 전제"),
        ("MLP", "actor/critic 2×256", "7분 데이터에서 3×512 과적합 억제"),
        ("Online", "critical phase + UTD 5", "고정 offline replay만으로는 논문 재현 불가"),
    ]
    y = r.table(M, y, [86, 195, 230], ["구간", "권장값", "판정 근거"], rows, 8.4)
    y += 16
    r.callout(M, y, CONTENT_W,
              "학습 step을 늘리기 전에 action buffer underflow를 막아야 한다. 관측 상단 지연 약 554 ms는 prefix 6의 400 ms보다 길다. 새 chunk가 늦으면 학습 성능과 무관하게 오래된 action이 실행된다.",
              PALE_ORANGE, ORANGE, "가장 중요한 결정", 79)
    y += 100
    r.text(M, y, CONTENT_W, "권장 실행 순서", 13, True, NAVY)
    y += 32
    boxes = [("Stage 1", "16 × 5,000"), ("Stage 2", "32 × 1,500"), ("Shadow", "latency gate")]
    x = M
    for idx, (a, b) in enumerate(boxes):
        r.rect(x, y, 132, 62, PALE_BLUE, MID_BLUE, 8, 1.5)
        r.text(x, y + 10, 132, a, 10, True, NAVY, "center")
        r.text(x, y + 33, 132, b, 9, False, MUTED, "center")
        if idx < 2:
            r.text(x + 136, y + 20, 54, "→", 18, True, BLUE, "center")
        x += 190
    y += 87
    boxes = [("Critical rollout", "20~30회"), ("Online update", "UTD 5"), ("Final eval", "50회")]
    x = M
    for idx, (a, b) in enumerate(boxes):
        r.rect(x, y, 132, 62, PALE_GREEN, GREEN, 8, 1.5)
        r.text(x, y + 10, 132, a, 10, True, NAVY, "center")
        r.text(x, y + 33, 132, b, 9, False, MUTED, "center")
        if idx < 2:
            r.text(x + 136, y + 20, 54, "→", 18, True, GREEN, "center")
        x += 190
    r.end()

    # 3. Architecture
    r.start("시스템 구조")
    y = r.title("2. 시스템 구조와 시간축", "16D action과 6+10=16 time steps는 서로 다른 축이다.")
    r.svg("figure_architecture.svg", M, y, CONTENT_W, 190)
    y += 202
    rows = [
        ("현재 prefix", "6", "0.400 s", "새 결과가 도착하기 전 이전 chunk로 버티는 시간"),
        ("RLT chunk", "10", "0.667 s", "한 번에 보정하는 미래 action 구간"),
        ("결합 buffer", "16", "1.067 s", "prefix 6 + corrected 10"),
        ("VLA horizon", "32", "2.133 s", "reference 전체 시간 범위"),
    ]
    y = r.table(M, y, [105, 55, 78, 273], ["항목", "steps", "15 Hz 시간", "의미"], rows, 8.0)
    y += 12
    r.callout(M, y, CONTENT_W,
              "RLT 논문의 C=10은 50 Hz에서 0.2초지만 현재 로봇에서는 0.667초다. 숫자 10을 그대로 사용해도 폐루프 시간 특성은 논문보다 3.33배 느리다. 구현 계약에는 맞지만 접촉 구간의 최적 시간축인지는 실로봇 검증이 필요하다.",
              PALE_ORANGE, ORANGE, "논문과 현재 시스템의 차이", 82)
    r.end()

    # 4. Dataset
    r.start("데이터 근거")
    y = r.title("3. 데이터가 허용하는 학습 범위", "성공/실패 균형은 양호하지만 총 시간과 독립 장면 수는 작다.")
    r.svg("figure_dataset.svg", M, y, CONTENT_W, 219)
    y += 231
    r.text(M, y, 240, "학습에 유리한 점", 12, True, GREEN)
    r.text(M + 267, y, 244, "과적합·일반화 제약", 12, True, ORANGE)
    y += 28
    left = [
        "성공 17 / 실패 13으로 critic이 두 결과를 모두 관찰한다.",
        "세 카메라와 양팔 action이 F2 embodiment와 일치한다.",
        "정지 프레임 정제 후 데이터이므로 반복 정지 구간이 줄었다.",
    ]
    right = [
        "총 7.06분으로 논문의 약 5시간보다 매우 작다.",
        "stride 2 window는 인접 표본끼리 8 step을 공유한다.",
        "terminal +1 reward는 episode 초반까지 전달되기 어렵다.",
        "고정 데이터는 actor가 만든 새 상태 분포를 포함하지 않는다.",
    ]
    r.bullet(M, y, 240, left, 8.8, 6)
    r.bullet(M + 267, y, 244, right, 8.8, 6)
    r.callout(M, 684, CONTENT_W,
              "현재 데이터는 Stage 2 초기 policy에는 사용할 수 있지만 online improvement의 증거로는 부족하다. 1,500 step은 최종값이 아니라 첫 평가 지점이다.",
              PALE_GREEN, GREEN, "데이터 판정", 70)
    r.end()

    # 5. Latency
    r.start("실시간 지연")
    y = r.title("4. Prefix는 지연 분포로 결정한다", "평균이 아니라 warmed end-to-end p99와 scheduling margin을 사용한다.")
    r.svg("figure_latency.svg", M, y, CONTENT_W, 223)
    y += 237
    r.rect(M, y, CONTENT_W, 43, (0.965, 0.973, 0.985), LINE, 6)
    r.text(M, y + 12, CONTENT_W, "d = ceil((Lₚ₉₉ + Jₛₐfₑₜᵧ) × 15 Hz)", 12, True, NAVY, "center")
    y += 57
    r.text(M, y, CONTENT_W, "관측 상단값 0.55초 + margin 0.05초 → ceil(0.60×15) = 9", 11, True, RED, "center")
    y += 35
    rows = [
        ("A · 6+10 고정", "warmed p99≤350 ms, underflow 0회", "조건부 허용"),
        ("B · 현재 지연 유지", "max delay 8~9 재학습, watermark 일치", "안정성 우선 권장"),
        ("C · 추론 최적화", "BF16/FlashAttention/TRT stream 개선 후 재측정", "prefix 6 복귀 검토"),
    ]
    y = r.table(M, y, [124, 267, 120], ["운용안", "필수 조건", "판정"], rows, 8.2)
    y += 12
    r.callout(M, y, CONTENT_W,
              "TT-RTC 논문은 실제 추론 delay를 학습 때 모사한다. 500회 warmed latency에서 d=ceil(latency×15) 히스토그램을 만든 뒤 delay sampling 확률로 사용하는 편이 균등 0~6보다 원리에 가깝다.",
              PALE_PURPLE, (0.38, 0.28, 0.66), "TT-RTC 논문 근거", 76)
    r.end()

    # 6. Stage 1
    r.start("Stage 1")
    y = r.title("5. Stage 1 · RL Token 파라미터", "현재 실행값은 Orin 자원과 논문의 학습 범위에 모두 들어간다.")
    cards = [("16", "optimizer batch"), ("5,000", "gradient steps"), ("12.6×", "frame exposure")]
    x = M
    for val, label in cards:
        r.rect(x, y, 157, 75, PALE_BLUE, None, 8)
        r.text(x, y + 9, 157, val, 21, True, BLUE, "center")
        r.text(x, y + 45, 157, label, 8.5, False, MUTED, "center")
        x += 177
    y += 95
    rows = [
        ("batch", "16", "현재 Orin에서 안정 실행; 32는 memory 위험"),
        ("steps", "5,000", "논문 2k~10k 범위 중앙; 12.6-pass"),
        ("learning rate", "1e-4", "현 구현 기본값; loss 안정 감소"),
        ("weight decay", "1e-4", "현 구현 기본값 유지"),
        ("max grad norm", "1.0", "작은 데이터의 급격한 update 제한"),
        ("save frequency", "1,000", "3k/4k/5k rollout 비교"),
    ]
    y = r.table(M, y, [125, 92, 294], ["파라미터", "권장값", "선택 이유"], rows, 8.3)
    y += 16
    r.text(M, y, CONTENT_W, "Jetson Orin 실측 스냅샷", 12, True, NAVY)
    y += 26
    rows = [
        ("GPU", "GR3D 99%", "Stage 1이 GPU compute를 실제 사용"),
        ("RAM", "20.1 / 30.7 GB", "다른 컨테이너 포함 unified memory"),
        ("Swap", "5.47 GB", "batch 확대보다 현재 값 유지가 안전"),
        ("속도", "약 0.69 s/step", "5,000 step optimizer 구간 약 58분"),
    ]
    r.table(M, y, [105, 125, 281], ["항목", "측정값", "해석"], rows, 8.2)
    r.end()

    # 7. Stage 2
    r.start("Stage 2")
    y = r.title("6. Stage 2 · Actor/Critic 파라미터", "Replay 반복 횟수는 최적값이 아니라 과적합을 관리하는 예산이다.")
    r.svg("figure_budget.svg", M, y, CONTENT_W, 237)
    y += 248
    rows = [
        ("feature / optimizer batch", "2 / 32", "VLA memory 분리, critic 분산 감소"),
        ("critic / actor update", "1,500 / 750", "1k·1.5k·2k checkpoint 비교"),
        ("hidden dims", "2×256 / 2×256", "7분 데이터에서 3×512 보류"),
        ("actor / critic LR", "1e-4 / 3e-4", "불확실한 critic을 actor가 빨리 추종하지 않게 함"),
        ("dropout / τ", "0.5 / 0.005", "논문 구조와 현재 구현 유지"),
        ("β / fixed std", "2.0 / 0.05", "offline OOD action을 보수적으로 제한"),
        ("gradient clip", "1.0 / 1.0", "현재 None에서 안정성 보강"),
        ("γ", "0.995", "15 Hz terminal reward의 장기 credit"),
    ]
    r.table(M, y, [151, 116, 244], ["파라미터", "Offline 권고", "선택 이유"], rows, 7.7)
    r.end()

    # 8. Rationale and paper mapping
    r.start("근거 매핑")
    y = r.title("7. 논문 수치와 권고 수치를 분리", "직접 인용 가능한 값과 현재 시스템에 환산한 값을 구분한다.")
    rows = [
        ("RLT Stage 1", "2k~10k gradient step", "5,000 step", "논문 범위 중앙"),
        ("RLT MLP", "일반 2×256, screw 3×512", "2×256", "논문은 약 5시간, 현재는 7분"),
        ("RLT chunk", "C=10, stride=2, 50 Hz", "C=10, stride=2, 15 Hz", "구조 일치, 시간은 3.33배"),
        ("Reference dropout", "50%", "50%", "그대로 적용"),
        ("Update ratio", "critic 2 : actor 1, UTD 5", "2:1, online UTD 5", "offline 1.5k 후 online 전환"),
        ("TT-RTC delay", "실제 latency 분포 모사", "500회 p99 기반 d", "15 Hz로 환산"),
        ("Batch/LR/β/std", "보편 최적값 미공개", "Orin·offline 안전성 기반", "권고이며 실험 필요"),
    ]
    y = r.table(M, y, [115, 152, 117, 127], ["항목", "논문", "현재 권고", "해석"], rows, 7.5)
    y += 16
    r.text(M, y, CONTENT_W, "핵심 산정식", 12, True, NAVY)
    y += 28
    r.rect(M, y, CONTENT_W, 54, (0.965, 0.973, 0.985), LINE, 7)
    r.text(M, y + 10, CONTENT_W, "Stage 2 pass = batch × critic steps / replay windows", 10, True, NAVY, "center")
    r.text(M, y + 31, CONTENT_W, "32 × 1,500 / 3,063 = 15.7", 11, True, BLUE, "center")
    y += 69
    r.rect(M, y, CONTENT_W, 54, (0.965, 0.973, 0.985), LINE, 7)
    r.text(M, y + 10, CONTENT_W, "할인 시간상수 τ = −1 / (15 × ln γ)", 10, True, NAVY, "center")
    r.text(M, y + 31, CONTENT_W, "γ=.99 → 6.63 s   ·   γ=.995 → 13.30 s", 11, True, BLUE, "center")
    y += 70
    r.callout(M, y, CONTENT_W,
              "γ=.995와 β=2.0은 논문에서 그대로 가져온 값이 아니다. 현재 15 Hz terminal reward와 작은 offline buffer에서 reward 전파와 OOD action을 보수적으로 다루기 위한 실험 시작값이다.",
              PALE_ORANGE, ORANGE, "권고값의 한계", 72)
    r.end()

    # 9. Validation + implementation
    r.start("검증 및 구현")
    y = r.title("8. 배포 전 검증 Gate", "Training loss가 아니라 latency, action 안전성, 실제 성공률로 선택한다.")
    rows = [
        ("G1 지연", "500회 warmed inference", "prefix 6이면 p99≤350 ms"),
        ("G2 buffer", "Shadow 연속 실행", "underflow 0 · stale action 0"),
        ("G3 action", "RLT−VLA deviation", "joint/action limit 초과 0"),
        ("G4 offline", "1k/1.5k/2k", "critic 발산·held-out 악화 없음"),
        ("G5 robot", "critical phase 20회", "base보다 성공률/시간 동시 악화 없음"),
        ("G6 final", "동일 조건 50회", "사전 정의 success/throughput 충족"),
    ]
    y = r.table(M, y, [100, 190, 221], ["Gate", "측정", "통과 기준"], rows, 8.0)
    y += 15
    r.text(M, y, CONTENT_W, "필요한 구현 변경", 12, True, NAVY)
    y += 27
    items = [
        "Stage 2 CLI와 immutable manifest에 actor/critic LR, β, std, τ, dropout, hidden dims, gradient clip, γ를 노출한다.",
        "Episode 단위 24 train / 6 validation split을 만들고 task와 성공/실패 비율을 맞춘다.",
        "500회 latency benchmark와 prefix 계약 검증을 배포 전 자동 gate로 추가한다.",
        "Offline bootstrap과 online continuation의 β/std schedule을 manifest에 기록한다.",
        "TT-RTC max delay를 바꾸면 새 checkpoint fingerprint로 Stage 1/2 lineage를 다시 묶는다.",
    ]
    y = r.bullet(M, y, CONTENT_W, items, 9.0, 7)
    r.callout(M, y + 8, CONTENT_W,
              "drill_60k_new용 Stage 1 encoder와 Stage 2 bundle은 다른 TT-RTC checkpoint artifact와 섞지 않는다. Delay 재학습은 model identity 변경으로 취급한다.",
              PALE_ORANGE, ORANGE, "Artifact 호환성", 69)
    r.end()

    # 10. Sources and final
    r.start("근거 및 최종 권고")
    y = r.title("9. 근거, 한계, 최종 권고", "보고서 수치가 어디에서 왔는지 추적할 수 있도록 정리한다.")
    r.text(M, y, CONTENT_W, "논문", 12, True, NAVY)
    y += 26
    papers = [
        "[1] RL Token: Bootstrapping Online RL with Vision-Language-Action Models — https://arxiv.org/html/2604.23073",
        "[2] Training-Time Action Conditioning for Efficient Real-Time Chunking — https://arxiv.org/html/2512.05964",
    ]
    y = r.bullet(M, y, CONTENT_W, papers, 8.6, 7)
    y += 8
    r.text(M, y, CONTENT_W, "로컬 근거", 12, True, NAVY)
    y += 26
    local = [
        "Dataset meta/info.json: 30 episodes, 6,351 frames, 15 Hz, state 22D, action 16D, cameras 3.",
        "drill_60k_new/experiment_cfg/tt_rtc_training_manifest.json: H32, action 16D, max delay 6, denoising 4.",
        "stage1.py: LR 1e-4, WD 1e-4, clip 1.0. stage2.py: std .1, β 1, τ .005, dropout .5, LR 3e-4, 2×256.",
        "2026-09-22 docker logs / tegrastats: Stage 1 처리 속도·자원, VLA 추론 지연 범위.",
    ]
    y = r.bullet(M, y, CONTENT_W, local, 8.5, 6)
    y += 8
    r.text(M, y, CONTENT_W, "해석 한계", 12, True, NAVY)
    y += 26
    limits = [
        "RLT 논문은 batch, LR, β, std의 보편적 최적값을 공개하지 않는다.",
        "지연 범위는 운영 로그 표본이며 정식 500회 p99 benchmark가 아니다.",
        "15 replay-pass는 학습 예산이지 최적성의 증명이 아니다.",
        "최종 모델은 동일 초기 조건의 실로봇 성공률과 완료 시간으로 선택해야 한다.",
    ]
    y = r.bullet(M, y, CONTENT_W, limits, 8.5, 6)
    y += 10
    r.callout(M, y, CONTENT_W,
              "현재 Stage 1은 그대로 완료한다. Stage 2는 batch 32 / critic 1,500 step으로 시작하고 1k·2k checkpoint도 남긴다. 동시에 prefix 6 latency gate를 측정한다. Gate 실패 시 Stage 2 학습량을 늘리지 말고 TT-RTC delay 계약을 8~9로 확장한다.",
              PALE_GREEN, GREEN, "최종 권고", 93)
    r.text(M, 775, CONTENT_W, "이 문서는 파라미터 결정을 위한 기술 보고서이며 로봇 안전 제한·비상정지·작업자 감독을 대체하지 않는다.", 7.4, False, MUTED, "center")
    r.end()

    r.finish()


if __name__ == "__main__":
    build()

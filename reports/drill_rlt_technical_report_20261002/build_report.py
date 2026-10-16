#!/usr/bin/env python3
"""Build portable HTML and diagram assets for the Drill RLT PDF report."""

from __future__ import annotations

import html
import math
import re
import shutil
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "docs/DRILL_RLT_ALGORITHM_TECHNICAL_REPORT_2026-10-02.md"
OUT = Path(__file__).resolve().parent
ASSETS = OUT / "assets"
PHOTO_SOURCE = ROOT / "docs/assets/drill_rlt/drill_insertion_episode_000000_frame_000184.jpg"
PHOTO_OUTPUT = ASSETS / PHOTO_SOURCE.name
PHOTO_COVER = ASSETS / "drill_insertion_cover.jpg"
FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
BOLD_FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
LANCZOS = getattr(getattr(Image, "Resampling", Image), "LANCZOS")


def font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont:
    path = BOLD_FONT_PATH if bold and Path(BOLD_FONT_PATH).is_file() else FONT_PATH
    return ImageFont.truetype(path, size=size)


COLORS = {
    "navy": "#17324D", "blue": "#246B9E", "sky": "#EAF5FB",
    "green": "#2D7D66", "mint": "#EAF6F2", "orange": "#C96B2C",
    "peach": "#FFF0E4", "purple": "#6B5B95", "lavender": "#F1EEFA",
    "gray": "#5B6570", "light": "#F4F6F8", "line": "#8C98A4",
    "white": "#FFFFFF", "red": "#A33C3C",
}


class Diagram:
    def __init__(self, width: int, height: int, title: str):
        self.image = Image.new("RGB", (width, height), COLORS["white"])
        self.draw = ImageDraw.Draw(self.image)
        self.width = width
        self.height = height
        self.draw.text((width // 2, 34), title, fill=COLORS["navy"],
                       font=font(46, bold=True), anchor="ma")

    def text(self, xy, value, *, size=27, fill=None, bold=False, anchor="mm"):
        self.draw.multiline_text(xy, value, fill=fill or COLORS["navy"],
                                 font=font(size, bold=bold), anchor=anchor,
                                 align="center", spacing=8)

    def fit_size(self, value: str, maximum_width: int, start: int, minimum: int) -> int:
        for size in range(start, minimum - 1, -1):
            selected = font(size, bold=True)
            widths = [self.draw.textbbox((0, 0), line, font=selected)[2] for line in value.splitlines()]
            if not widths or max(widths) <= maximum_width:
                return size
        return minimum

    def box(self, x, y, w, h, title, detail="", *, fill=None, outline=None):
        fill = fill or COLORS["sky"]
        outline = outline or COLORS["blue"]
        self.draw.rounded_rectangle((x, y, x + w, y + h), radius=20,
                                    fill=fill, outline=outline, width=4)
        if detail:
            title_size = self.fit_size(title, w - 24, 40, 27)
            detail_start = 26 if len(detail.splitlines()) >= 4 else 30
            detail_size = self.fit_size(detail, w - 22, detail_start, 21)
            self.text((x + w / 2, y + h * 0.36), title, size=title_size, bold=True)
            self.text((x + w / 2, y + h * 0.72), detail, size=detail_size,
                      fill=COLORS["gray"])
        else:
            title_size = self.fit_size(title, w - 24, 40, 27)
            self.text((x + w / 2, y + h / 2), title, size=title_size, bold=True)
        return (x, y, w, h)

    def lane(self, y, h, label, *, fill):
        self.draw.rounded_rectangle((35, y, self.width - 35, y + h), radius=26,
                                    fill=fill, outline="#D4DAE0", width=3)
        self.text((70, y + 28), label, size=34, bold=True, anchor="la")

    def arrow(self, start, end, *, color=None, width=6, label=None, label_offset=(0, -20)):
        color = color or COLORS["line"]
        x1, y1 = start
        x2, y2 = end
        self.draw.line((x1, y1, x2, y2), fill=color, width=width)
        angle = math.atan2(y2 - y1, x2 - x1)
        head = 18
        spread = 0.55
        points = [
            (x2, y2),
            (x2 - head * math.cos(angle - spread), y2 - head * math.sin(angle - spread)),
            (x2 - head * math.cos(angle + spread), y2 - head * math.sin(angle + spread)),
        ]
        self.draw.polygon(points, fill=color)
        if label:
            self.text(((x1 + x2) / 2 + label_offset[0],
                       (y1 + y2) / 2 + label_offset[1]), label, size=25,
                      fill=COLORS["gray"])

    def save(self, name: str):
        path = ASSETS / name
        target_width = 620
        target_height = round(self.image.height * target_width / self.image.width)
        resized = self.image.resize((target_width, target_height), LANCZOS)
        resized.save(path, quality=95)
        return path


def make_diagrams() -> list[Path]:
    diagrams = []

    d = Diagram(1900, 1440, "Drill RLT 전체 구조: 오프라인 학습과 로봇 추론")
    d.lane(105, 585, "오프라인 준비·학습", fill="#F7FAFC")
    b1 = d.box(90, 205, 280, 150, "LeRobot 기록", "영상·state·실행 action\n성공/실패·action source", fill=COLORS["peach"], outline=COLORS["orange"])
    b2 = d.box(460, 205, 280, 150, "동결 GR00T VLA", "TT-RTC reference와\nbackbone token 추출")
    b3 = d.box(830, 205, 280, 150, "Stage 1", "RL Token encoder\n재구성 학습", fill=COLORS["lavender"], outline=COLORS["purple"])
    b4 = d.box(1200, 205, 280, 150, "Replay 준비", "zRL·proprio·reference\n실행 action·reward")
    d.arrow((370, 280), (460, 280)); d.arrow((740, 280), (830, 280)); d.arrow((1110, 280), (1200, 280))
    a1 = d.box(275, 455, 280, 145, "Actor warmup", "성공 인간 행동 MSE", fill=COLORS["mint"], outline=COLORS["green"])
    a2 = d.box(650, 455, 280, 145, "Critic warmup", "Bellman 회귀")
    a3 = d.box(1025, 455, 280, 145, "RL", "Twin Critic +\n제약된 Actor")
    a4 = d.box(1400, 455, 300, 145, "검증된 bundle", "encoder·actor·state\nmanifest·hash", fill=COLORS["mint"], outline=COLORS["green"])
    d.arrow((1340, 355), (1165, 455), label="feature replay", label_offset=(0, -14))
    d.arrow((555, 527), (650, 527)); d.arrow((930, 527), (1025, 527)); d.arrow((1305, 527), (1400, 527))

    d.lane(735, 630, "실제 로봇 추론·실행", fill="#FBFCFD")
    r1 = d.box(70, 850, 245, 145, "관측 + prefix", "3 cameras·16D state\n확정 0/6 step", fill=COLORS["peach"], outline=COLORS["orange"])
    r2 = d.box(375, 850, 245, 145, "동결 VLA", "32-step reference\nimage tokens")
    r3 = d.box(680, 850, 245, 145, "RL Token", "2048D zRL", fill=COLORS["lavender"], outline=COLORS["purple"])
    r4 = d.box(985, 850, 245, 145, "Action MLP", "reference[6:16]\n10×16 행동")
    r5 = d.box(1290, 850, 245, 145, "검증·decode", "역정규화·hold\nfinite/shape")
    r6 = d.box(1595, 850, 245, 145, "TT-RTC queue", "15 Hz → 100 Hz\n실제 command", fill=COLORS["mint"], outline=COLORS["green"])
    for left, right in ((r1, r2), (r2, r3), (r3, r4), (r4, r5), (r5, r6)):
        d.arrow((left[0] + left[2], left[1] + left[3] / 2), (right[0], right[1] + right[3] / 2))
    d.arrow((1715, 1010), (1715, 1160), label="로봇 실행", label_offset=(85, 0))
    d.box(1530, 1160, 370, 120, "다음 요청 경계", "남은 6 step을 새 prefix로 캡처", fill=COLORS["peach"], outline=COLORS["orange"])
    d.arrow((1530, 1220), (200, 1040), label="feedback: committed source actions", label_offset=(0, 24))
    diagrams.append(d.save("diagram_01_overall.png"))

    d = Diagram(1750, 1120, "학습과 배포는 언제 실행되는가")
    steps = [
        ("1. Stage 1 시작", "Frozen VLA token 추출 → RL Token 재구성 학습", COLORS["lavender"], COLORS["purple"]),
        ("2. Stage 2 데이터 검증", "dataset·checkpoint·encoder·phase 고정 → replay/hash 생성", COLORS["sky"], COLORS["blue"]),
        ("3. Actor warmup", "성공 human action으로 MLP 초기화", COLORS["mint"], COLORS["green"]),
        ("4. Critic warmup → RL", "Bellman 학습 후 delayed constrained Actor 갱신", COLORS["sky"], COLORS["blue"]),
        ("5. LOAD", "VLA와 RLT bundle을 메모리에 올리되 active route는 VLA", COLORS["peach"], COLORS["orange"]),
        ("6. 운영자 route 전환", "유효한 RLT postfix가 준비된 inference 경계에서만 적용", COLORS["mint"], COLORS["green"]),
    ]
    y = 135
    previous = None
    for title, detail, fill, outline in steps:
        box = d.box(225, y, 1300, 120, title, detail, fill=fill, outline=outline)
        if previous:
            d.arrow((875, previous[1] + previous[3]), (875, y), color=COLORS["gray"])
        previous = box
        y += 155
    d.text((875, 1080), "※ 최신 관절별 정규화 bundle은 3단계까지만 허용되고 4단계는 코드에서 차단됨",
           size=25, bold=True, fill=COLORS["red"])
    diagrams.append(d.save("diagram_02_triggers.png"))

    d = Diagram(1850, 900, "RLT Stage 1: 많은 VLA token을 하나의 RL Token으로 압축")
    z1 = d.box(65, 270, 270, 155, "관측 영상", "head·left wrist\nright wrist", fill=COLORS["peach"], outline=COLORS["orange"])
    z2 = d.box(405, 270, 300, 155, "Frozen GR00T", "유효 image tokens\nz1 … zM")
    z3 = d.box(775, 180, 310, 155, "Transformer encoder", "learnable RL token 추가", fill=COLORS["lavender"], outline=COLORS["purple"])
    z4 = d.box(775, 505, 310, 155, "Causal decoder", "teacher forcing\n학습 후 폐기", fill=COLORS["light"], outline=COLORS["gray"])
    z5 = d.box(1160, 180, 270, 155, "zRL", "단일 2048D 표현", fill=COLORS["mint"], outline=COLORS["green"])
    z6 = d.box(1160, 505, 270, 155, "복원 token", "z_hat1 … z_hatM")
    z7 = d.box(1500, 385, 280, 155, "재구성 loss", "valid masked SSE\ntarget stop-gradient", fill=COLORS["peach"], outline=COLORS["orange"])
    d.arrow((335, 347), (405, 347)); d.arrow((705, 347), (775, 257)); d.arrow((1085, 257), (1160, 257))
    d.arrow((1295, 335), (930, 505))
    d.arrow((1085, 582), (1160, 582)); d.arrow((1430, 582), (1500, 500))
    d.arrow((705, 395), (1500, 410), label="원본 target (sg)", label_offset=(0, -28))
    d.text((925, 810), "학습 parameter: encoder + decoder  |  동결: 전체 GR00T  |  runtime 보존: encoder만",
           size=26, bold=True)
    diagrams.append(d.save("diagram_03_stage1.png"))

    d = Diagram(1880, 1040, "RLT Stage 2: Action MLP Actor와 Twin Critic")
    x1 = d.box(60, 180, 270, 135, "zRL", "B×2048", fill=COLORS["lavender"], outline=COLORS["purple"])
    x2 = d.box(60, 390, 270, 135, "proprioception", "B×16", fill=COLORS["peach"], outline=COLORS["orange"])
    x3 = d.box(60, 600, 270, 135, "VLA reference", "B×10×16")
    x4 = d.box(450, 320, 340, 255, "Action MLP Actor", "concat 2224D\nLinear 256 + ReLU\nLinear 256 + ReLU\noutput 10×16", fill=COLORS["mint"], outline=COLORS["green"])
    x5 = d.box(900, 210, 300, 150, "평균 μθ", "추론에서 직접 사용", fill=COLORS["mint"], outline=COLORS["green"])
    x6 = d.box(900, 545, 300, 150, "RL 표본", "μθ + σ ε\nσ = 0.1")
    q1 = d.box(1325, 265, 240, 135, "Critic Q1", "scalar value")
    q2 = d.box(1325, 540, 240, 135, "Critic Q2", "scalar value")
    qt = d.box(1610, 400, 245, 145, "Target", "min(Q1_target,\nQ2_target)", fill=COLORS["peach"], outline=COLORS["orange"])
    d.arrow((330, 247), (450, 385)); d.arrow((330, 457), (450, 447)); d.arrow((330, 667), (450, 510))
    d.arrow((790, 415), (900, 285)); d.arrow((1050, 360), (1050, 545), label="학습 시 noise", label_offset=(100, 0))
    d.arrow((1200, 620), (1325, 332)); d.arrow((1200, 620), (1325, 607))
    d.arrow((1565, 332), (1610, 450)); d.arrow((1565, 607), (1610, 500))
    d.text((940, 890), "Actor는 reference를 residual로 더하지 않고 10×16 행동을 직접 출력한다. Critic은 학습 시에만 사용한다.",
           size=27, bold=True)
    diagrams.append(d.save("diagram_04_actor_critic.png"))

    d = Diagram(1880, 1080, "정상 RLT 요청: prefix를 보존하며 다음 10-step을 연결")
    labels = [
        ("100 Hz 제어", "command 실행·기록", COLORS["peach"], COLORS["orange"]),
        ("TT-RTC queue", "남은 6-step 감지", COLORS["sky"], COLORS["blue"]),
        ("Frozen GR00T", "prefix-conditioned 32-step", COLORS["sky"], COLORS["blue"]),
        ("RL Token", "image token → 2048D", COLORS["lavender"], COLORS["purple"]),
        ("Action MLP", "reference[6:16] → 10×16", COLORS["mint"], COLORS["green"]),
        ("검증·append", "prefix 6 + postfix 10", COLORS["mint"], COLORS["green"]),
    ]
    boxes = []
    x = 55
    for title, detail, fill, outline in labels:
        boxes.append(d.box(x, 175, 260, 145, title, detail, fill=fill, outline=outline))
        x += 305
    events = [
        "① source action 실행\naction_commanded 기록",
        "② 정확한 6×16 prefix와\n최신 센서 snapshot",
        "③ 4-step flow 동안\nprefix를 매번 re-clamp",
        "④ 동일 VLA forward의\nimage token 압축",
        "⑤ deterministic mean\nphysical decode",
    ]
    for idx in range(len(boxes) - 1):
        left, right = boxes[idx], boxes[idx + 1]
        d.arrow((left[0] + left[2], 248), (right[0], 248), label=events[idx], label_offset=(0, 90))
    d.arrow((boxes[-1][0] + 130, 320), (boxes[-1][0] + 130, 660), color=COLORS["green"])
    d.box(1280, 660, 545, 150, "16-step source queue", "기존 prefix 6개는 변경하지 않고\n새 MLP postfix 10개만 뒤에 연결", fill=COLORS["mint"], outline=COLORS["green"])
    d.arrow((1420, 810), (340, 810), color=COLORS["orange"], label="10개 source action 실행 후 마지막 6개가 다음 prefix", label_offset=(0, 30))
    d.box(80, 735, 440, 150, "다음 결정 시점", "새 관측 + 남은 6-step prefix", fill=COLORS["peach"], outline=COLORS["orange"])
    d.text((940, 1000), "응답 지연·shape 오류·NaN·prefix 불일치 시 postfix를 거부하고 safe pause한다.",
           size=27, bold=True, fill=COLORS["red"])
    diagrams.append(d.save("diagram_05_runtime.png"))

    d = Diagram(1750, 1080, "반복 강화학습: 실행 경험을 검증된 새 Actor로 되돌리는 루프")
    nodes = [
        ("검증된 parent bundle", "고정 hash·phase state"), ("제한된 MLP 실행", "실제 로봇/preview"),
        ("최종 command 기록", "action source·관측"), ("성공/실패 확정", "episode label"),
        ("계보·정렬 검증", "parent SHA·frame·hash"), ("resume 학습", "Critic/Actor phase"),
        ("shadow + 운영자 검토", "held-out·물리 오차"), ("candidate 적용", "inference 경계"),
    ]
    centers = [(875, 185), (1280, 320), (1450, 610), (1240, 865),
               (510, 865), (300, 610), (470, 320), (875, 535)]
    for idx, ((title, detail), (cx, cy)) in enumerate(zip(nodes, centers)):
        fill = COLORS["mint"] if idx in (0, 7) else (COLORS["peach"] if idx in (1, 2, 3) else COLORS["sky"])
        outline = COLORS["green"] if idx in (0, 7) else (COLORS["orange"] if idx in (1, 2, 3) else COLORS["blue"])
        d.box(cx - 170, cy - 67, 340, 134, title, detail, fill=fill, outline=outline)
    for idx in range(len(centers) - 1):
        d.arrow(centers[idx], centers[idx + 1], width=5)
    d.arrow(centers[-1], centers[1], width=5, color=COLORS["green"], label="승인 후 다음 rollout", label_offset=(15, -25))
    d.text((875, 1015), "실패 episode는 버리지 않는다. Actor 모방 target에서는 제외하되 Critic의 낮은 가치 학습에 사용한다.",
           size=26, bold=True)
    diagrams.append(d.save("diagram_06_iterative.png"))

    return diagrams


def balanced_group(text: str, start: int) -> tuple[str, int] | None:
    if start >= len(text) or text[start] != "{":
        return None
    depth = 0
    for idx in range(start, len(text)):
        if text[idx] == "{":
            depth += 1
        elif text[idx] == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1:idx], idx + 1
    return None


def replace_fractions(value: str) -> str:
    while "\\frac" in value:
        pos = value.rfind("\\frac")
        first = balanced_group(value, pos + 5)
        if first is None:
            value = value[:pos] + "frac" + value[pos + 5:]
            continue
        numerator, next_pos = first
        second = balanced_group(value, next_pos)
        if second is None:
            value = value[:pos] + "frac" + value[pos + 5:]
            continue
        denominator, end_pos = second
        replacement = f"(({replace_fractions(numerator)}) / ({replace_fractions(denominator)}))"
        value = value[:pos] + replacement + value[end_pos:]
    return value


def plain_math(value: str) -> str:
    value = replace_fractions(value)
    value = re.sub(r"\\mathbb\s*\{?R\}?", "ℝ", value)
    value = re.sub(r"\\mathbb\s*\{?E\}?", "E", value)
    value = re.sub(r"\\(?:mathrm|mathcal|mathbf|text)\{([^{}]*)\}", r"\1", value)
    value = re.sub(r"\\(?:mathrm|mathcal|mathbf)\s+([A-Za-z])", r"\1", value)
    value = re.sub(r"\\operatorname\*?\{([^{}]*)\}", r"\1", value)
    value = re.sub(r"\\hat\{([^{}]*)\}", r"hat(\1)", value)
    value = re.sub(r"\\hat\s+([A-Za-z])", r"hat(\1)", value)
    value = re.sub(r"\\bar\{([^{}]*)\}", r"bar(\1)", value)
    value = re.sub(r"\\bar\s+([A-Za-z])", r"bar(\1)", value)
    value = re.sub(r"\\tilde\{([^{}]*)\}", r"tilde(\1)", value)
    value = re.sub(r"\\tilde\s+([A-Za-z])", r"tilde(\1)", value)
    replacements = {
        "\\mathbb{R}": "ℝ", "\\operatorname{MSE}": "MSE", "\\operatorname{Uniform}": "Uniform",
        "\\operatorname{norm}": "norm", "\\operatorname{denorm}": "denorm", "\\operatorname{sg}": "sg",
        "\\operatorname": "", "\\mathrm": "", "\\text": "", "\\leftarrow": "←", "\\rightarrow": "→",
        "\\sim": "∼", "\\le": "≤", "\\ge": "≥", "\\in": "∈", "\\cdot": "·", "\\times": "×",
        "\\sum": "∑", "\\gamma": "γ", "\\lambda": "λ", "\\tau": "τ", "\\theta": "θ",
        "\\phi": "φ", "\\psi": "ψ", "\\epsilon": "ε", "\\sigma": "σ", "\\beta": "β",
        "\\mu": "μ", "\\pi": "π", "\\tilde": "~", "\\bar": "¯", "\\min": "min", "\\max": "max",
        "\\odot": "⊙", "\\mid": "|", "\\qquad": "   ", "\\quad": "  ", "\\,": " ", "\\!": "",
        "\\;": " ", "\\left": "", "\\right": "", "\\Big": "", "\\big": "", "\\|": "‖",
        "\\lVert": "‖", "\\rVert": "‖", "\\ldots": "…", "\\cdots": "…", "\\\\": " ; ",
        "\\begin{cases}": "{", "\\end{cases}": "", "\\boxed": "", "\\underbrace": "",
        "\\mathcal": "", "\\mathbf": "", "\\operatorname*": "", "\\": "",
    }
    for source, target in sorted(replacements.items(), key=lambda item: len(item[0]), reverse=True):
        value = value.replace(source, target)
    value = re.sub(r"\^\{([^{}]+)\}", r"^(\1)", value)
    value = re.sub(r"_\{([^{}]+)\}", r"_(\1)", value)
    value = value.replace("{", "(").replace("}", ")")
    value = value.replace("&", "")
    value = re.sub(r"\s+", " ", value)
    return value.strip()


def inline_markup(value: str) -> str:
    escaped = html.escape(value, quote=False)

    def math_repl(match):
        return f'<span class="math-inline">{html.escape(plain_math(html.unescape(match.group(1))))}</span>'

    escaped = re.sub(r"\\\((.+?)\\\)", math_repl, escaped)
    escaped = re.sub(r"`([^`]+)`", r"<code>\1</code>", escaped)
    escaped = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escaped)
    escaped = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", r'<a href="\2">\1</a>', escaped)
    return escaped


def slug(value: str, used: set[str]) -> str:
    base = re.sub(r"[^0-9A-Za-z가-힣]+", "-", value).strip("-").lower() or "section"
    candidate = base
    counter = 2
    while candidate in used:
        candidate = f"{base}-{counter}"
        counter += 1
    used.add(candidate)
    return candidate


def markdown_to_html(markdown: str, diagrams: list[Path]) -> tuple[str, list[tuple[str, str]]]:
    lines = markdown.splitlines()
    output: list[str] = []
    toc: list[tuple[str, str]] = []
    used_slugs: set[str] = set()
    paragraph: list[str] = []
    list_kind: str | None = None
    diagram_index = 0
    idx = 0

    def flush_paragraph():
        nonlocal paragraph
        if paragraph:
            output.append(f"<p>{inline_markup(' '.join(x.strip() for x in paragraph))}</p>")
            paragraph = []

    def close_list():
        nonlocal list_kind
        if list_kind:
            output.append(f"</{list_kind}>")
            list_kind = None

    if lines and lines[0].startswith("# "):
        idx = 1
    while idx < len(lines) and (not lines[idx].strip() or lines[idx].startswith(">")):
        idx += 1
    if idx < len(lines) and lines[idx].strip() == "---":
        idx += 1

    while idx < len(lines):
        line = lines[idx]
        stripped = line.strip()

        if stripped.startswith("```"):
            flush_paragraph(); close_list()
            language = stripped[3:].strip()
            code: list[str] = []
            idx += 1
            while idx < len(lines) and not lines[idx].strip().startswith("```"):
                code.append(lines[idx]); idx += 1
            if language == "mermaid" and diagram_index < len(diagrams):
                path = diagrams[diagram_index]
                diagram_index += 1
                output.append(f'<figure class="diagram"><img src="{path.resolve().as_uri()}" alt="구조도 {diagram_index}"></figure>')
            else:
                output.append(f'<pre><code>{html.escape(chr(10).join(code))}</code></pre>')
            idx += 1
            continue

        if stripped == r"\[":
            flush_paragraph(); close_list()
            formula: list[str] = []
            idx += 1
            while idx < len(lines) and lines[idx].strip() != r"\]":
                formula.append(lines[idx]); idx += 1
            readable = plain_math(" ".join(formula))
            output.append(f'<div class="formula">{html.escape(readable)}</div>')
            idx += 1
            continue

        heading = re.match(r"^(#{1,4})\s+(.+)$", stripped)
        if heading:
            flush_paragraph(); close_list()
            level = len(heading.group(1)); title = heading.group(2)
            anchor = slug(re.sub(r"[*`]", "", title), used_slugs)
            output.append(f'<h{level} id="{anchor}">{inline_markup(title)}</h{level}>')
            if level == 2:
                toc.append((title, anchor))
            idx += 1
            continue

        if stripped.startswith("!["):
            flush_paragraph(); close_list()
            match = re.match(r"!\[([^\]]*)\]\(([^)]+)\)", stripped)
            if match:
                target = (SOURCE.parent / match.group(2)).resolve()
                output.append(f'<figure class="photo"><img src="{target.as_uri()}" alt="{html.escape(match.group(1))}"></figure>')
            idx += 1
            continue

        if stripped.startswith("|") and idx + 1 < len(lines) and re.match(r"^\s*\|?\s*:?-{3,}", lines[idx + 1]):
            flush_paragraph(); close_list()
            headers = [cell.strip() for cell in stripped.strip("|").split("|")]
            idx += 2
            rows = []
            while idx < len(lines) and lines[idx].strip().startswith("|"):
                rows.append([cell.strip() for cell in lines[idx].strip().strip("|").split("|")]); idx += 1
            output.append("<table><thead><tr>" + "".join(f"<th>{inline_markup(c)}</th>" for c in headers) + "</tr></thead><tbody>")
            for row in rows:
                output.append("<tr>" + "".join(f"<td>{inline_markup(c)}</td>" for c in row) + "</tr>")
            output.append("</tbody></table>")
            continue

        item = re.match(r"^\s*(-|\d+\.)\s+(.+)$", line)
        if item:
            flush_paragraph()
            kind = "ol" if item.group(1)[0].isdigit() else "ul"
            if list_kind != kind:
                close_list(); output.append(f"<{kind}>"); list_kind = kind
            content = re.sub(r"^\[ \]\s*", "☐ ", item.group(2))
            content = re.sub(r"^\[x\]\s*", "☑ ", content, flags=re.I)
            output.append(f"<li>{inline_markup(content)}</li>")
            idx += 1
            continue

        if stripped.startswith(">"):
            flush_paragraph(); close_list(); quotes = []
            while idx < len(lines) and lines[idx].strip().startswith(">"):
                quotes.append(lines[idx].strip()[1:].strip()); idx += 1
            output.append(f"<blockquote>{inline_markup(' '.join(quotes))}</blockquote>")
            continue

        if stripped == "---":
            flush_paragraph(); close_list(); output.append("<hr>"); idx += 1; continue
        if not stripped:
            flush_paragraph(); close_list(); idx += 1; continue
        paragraph.append(line); idx += 1

    flush_paragraph(); close_list()
    return "\n".join(output), toc


CSS = r"""
@page { size: A4; margin: 18mm 17mm 18mm 17mm; }
html, body { font-family: 'Noto Sans CJK KR', 'Noto Sans KR', sans-serif; color: #1C2733; }
body { font-size: 10.2pt; line-height: 1.52; max-width: 178mm; margin: 0 auto; }
.cover { page-break-after: always; text-align: center; padding-top: 20mm; }
.cover .eyebrow { color: #246B9E; font-size: 12pt; font-weight: bold; letter-spacing: 0.08em; }
.cover h1 { color: #17324D; font-size: 29pt; line-height: 1.25; margin: 13mm 0 5mm; border: none; }
.cover .subtitle { color: #2D7D66; font-family: 'Noto Serif CJK KR', serif; font-weight: bold; font-size: 16pt; margin: 5mm 0; }
.cover img { margin: 7mm auto 5mm; border: 1px solid #D4DAE0; }
.cover .meta { color: #5B6570; font-size: 10pt; line-height: 1.7; margin-top: 10mm; }
.cover .meta div { text-align: center; margin: 1mm 0; }
.cover .status { margin: 9mm auto 0; width: 145mm; padding: 4mm; background: #FFF0E4; border-left: 4px solid #C96B2C; text-align: left; }
.toc { page-break-after: always; }
.toc h2 { color: #17324D; font-size: 22pt; }
.toc-entries { columns: 2; column-gap: 13mm; }
.toc-entry { margin: 0 0 2.2mm; break-inside: avoid; text-align: left; }
h2 { color: #17324D; font-size: 20pt; border-bottom: 2px solid #246B9E; padding-bottom: 2.5mm; margin-top: 0; page-break-before: always; }
h3 { color: #246B9E; font-size: 14.5pt; margin-top: 8mm; page-break-after: avoid; }
h4 { color: #2D7D66; font-size: 12pt; margin-top: 6mm; page-break-after: avoid; }
p { margin: 2.5mm 0 3.5mm; text-align: justify; }
ul, ol { margin: 2mm 0 4mm 7mm; padding-left: 5mm; }
li { margin: 1.2mm 0; }
strong { color: #17324D; }
code { font-family: 'Noto Sans Mono CJK KR', monospace; background: #F1F3F5; color: #8A3B12; padding: 0.2mm 0.8mm; }
pre { font-family: 'Noto Sans Mono CJK KR', monospace; font-size: 8.4pt; line-height: 1.42; background: #F4F6F8; border: 1px solid #D8DEE4; border-left: 4px solid #5B6570; padding: 4mm; white-space: pre-wrap; page-break-inside: avoid; }
pre code { background: transparent; color: #263442; padding: 0; }
blockquote { margin: 4mm 0; padding: 3mm 5mm; background: #EAF5FB; border-left: 4px solid #246B9E; color: #33485B; }
table { border-collapse: collapse; width: 100%; margin: 4mm 0 6mm; font-size: 8.6pt; page-break-inside: auto; }
th { background: #17324D; color: white; font-weight: bold; padding: 2.3mm; border: 1px solid #AEB8C2; text-align: left; }
td { padding: 2.1mm; border: 1px solid #C7CFD7; vertical-align: top; }
tr:nth-child(even) td { background: #F7F9FA; }
tr { page-break-inside: avoid; }
.formula { font-family: 'Noto Sans Mono CJK KR', monospace; font-size: 10pt; line-height: 1.55; white-space: pre-wrap; overflow-wrap: anywhere; text-align: center; margin: 5mm 3mm; padding: 4mm; background: #FAFBFC; border-top: 1px solid #AEB8C2; border-bottom: 1px solid #AEB8C2; color: #17324D; page-break-inside: avoid; }
.math-inline { font-family: 'Noto Serif CJK KR', serif; color: #17324D; white-space: nowrap; }
figure { text-align: center; margin: 5mm auto; page-break-inside: avoid; }
figure img { max-width: 100%; height: auto; }
figure.photo img { border: 1px solid #AEB8C2; }
figure.diagram img { border: 1px solid #D8DEE4; }
hr { border: none; border-top: 1px solid #D8DEE4; margin: 7mm 0; }
a { color: #246B9E; text-decoration: none; }
.footer-note { margin-top: 10mm; color: #66727E; font-size: 8.5pt; text-align: center; }
"""


def main() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    shutil.copy2(PHOTO_SOURCE, PHOTO_OUTPUT)
    with Image.open(PHOTO_SOURCE) as source_photo:
        cover_photo = source_photo.convert("RGB").resize((480, 360), LANCZOS)
        cover_photo.save(PHOTO_COVER, quality=92)
    diagrams = make_diagrams()
    body, toc = markdown_to_html(SOURCE.read_text(encoding="utf-8"), diagrams)
    toc_html = "\n".join(f'<p class="toc-entry"><a href="#{anchor}">{inline_markup(title)}</a></p>' for title, anchor in toc)
    document = f"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8">
<meta name="author" content="CYCLO Intelligence Engineering">
<meta name="description" content="Drill Into Screw RLT 강화학습 알고리즘 기술 보고서">
<title>Drill Into Screw RLT 강화학습 알고리즘 기술 보고서</title><style>{CSS}</style></head>
<body>
<section class="cover">
  <div class="eyebrow">CYCLO INTELLIGENCE · TECHNICAL REPORT</div>
  <h1>Drill Into Screw<br>RLT 강화학습 알고리즘 기술 보고서</h1>
  <div class="subtitle">VLA · Training-Time RTC · RL Token · Actor-Critic</div>
  <img src="{PHOTO_COVER.resolve().as_uri()}" alt="F2 로봇의 실제 드릴 삽입 장면">
  <div class="meta"><div>문서 기준일: 2026-10-02</div><div>대상: F2 양팔 로봇 / GR00T N1.7 / Screw_100k</div><div>실제 코드·체크포인트·데이터 manifest 기준</div></div>
  <div class="status"><strong>현재 상태:</strong> 최신 관절별 정규화 Actor는 warmup까지 완료됐으며, 해당 좌표계의 Critic/RL 이관은 아직 코드에서 차단되어 있다. 모든 최신 산출물은 실제 로봇 배포 검증 전 상태다.</div>
</section>
<section class="toc"><h2>목차</h2><div class="toc-entries">{toc_html}</div>
<p class="footer-note">이 문서는 실제 드릴 삽입 사진, 6개의 정적 구조도, 손실 함수와 현재 구현 상태를 포함한다.</p></section>
{body}
</body></html>"""
    target = OUT / "DRILL_RLT_ALGORITHM_TECHNICAL_REPORT_2026-10-02.html"
    target.write_text(document, encoding="utf-8")
    print(target)
    for item in diagrams:
        print(item)


if __name__ == "__main__":
    main()

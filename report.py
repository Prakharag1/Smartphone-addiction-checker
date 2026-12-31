"""Builds the PDF report for one prediction."""
from datetime import datetime

from fpdf import FPDF

INK, GREY, LINE = (25, 25, 25), (102, 102, 102), (225, 230, 240)
BLUE, RED, GREEN = (31, 95, 214), (220, 60, 61), (0, 128, 60)
PARTS = [("social_media_hours", (37, 125, 224)), ("gaming_hours", (244, 114, 48)),
         ("work_study_hours", (0, 184, 148))]
LEFT, WIDTH = 15, 180


def build(sections, answers, result):
    pdf = FPDF(format="A4")
    pdf.set_title("Smartphone addiction report")
    pdf.set_margins(LEFT, 15)
    pdf.set_auto_page_break(False)
    pdf.add_page()

    def text(x, y, s, size=10, color=INK, bold=False, align="L", w=0):
        pdf.set_font("Helvetica", "B" if bold else "", size)
        pdf.set_text_color(*color)
        pdf.set_xy(x, y)
        pdf.cell(w or pdf.get_string_width(s) + 2, 5, s, align=align)

    def block(x, y, w, h, color):
        pdf.set_fill_color(*color)
        pdf.rect(x, y, w, h, style="F")

    # Header band
    block(0, 0, 210, 30, BLUE)
    text(LEFT, 9, "Smartphone addiction report", 20, (255, 255, 255), True)
    now = datetime.now()
    text(LEFT, 18, f"Created {now.day} {now:%B %Y, %H:%M}", 10, (255, 255, 255))

    # Score
    percent = result["probability"] * 100
    addicted = result["label"] == "Addicted"
    color = RED if addicted else GREEN
    shown = ">99%" if percent > 99.5 else "<1%" if percent < 0.5 else f"{percent:.0f}%"
    text(LEFT, 42, shown, 40, color, True)
    text(65, 38, f"Prediction: {result['label'].lower()}", 15, INK, True)
    text(65, 45, "Addiction risk score. 50% or more counts as addicted.", 10, GREY)
    block(66, 53, 129, 4, LINE)
    block(66, 53, 129 * percent / 100, 4, color)
    block(66 + 129 / 2 - 0.2, 52, 0.4, 6, INK)

    # Answers, two columns
    y = 66
    text(LEFT, y, "Details entered", 13, INK, True)
    y += 8
    fields = [f for _, group in sections for f in group]
    half = (len(fields) + 1) // 2
    for i, f in enumerate(fields):
        x, row = (LEFT, i) if i < half else (LEFT + 93, i - half)
        value = answers[f["name"]]
        if value is None:
            value = "Left blank"
        elif "unit" in f:
            value = f"{value:g} {f['unit']}"
        text(x, y + row * 7, f["label"], 10, GREY)
        text(x + 47, y + row * 7, value, 10, INK, True, "R", 40)
        pdf.set_draw_color(*LINE)
        pdf.line(x + 1, y + row * 7 + 6, x + 87, y + row * 7 + 6)
    y += half * 7 + 7

    # What moved the score
    labels = {f["name"]: f["label"] for f in fields}
    top = [e for e in result["effects"] if abs(e["points"]) >= 0.1][:6]
    if top:
        text(LEFT, y, "What moved the score", 13, INK, True)
        text(LEFT, y + 6, "Change in percentage points, compared with a healthy level or a typical age. "
                          "Red raises the score, blue lowers it.", 9, GREY)
        y += 15
        middle, most = 130, max(abs(e["points"]) for e in top)
        for e in top:
            w = abs(e["points"]) / most * 45
            text(LEFT, y, labels[e["name"]])
            if e["points"] > 0:
                block(middle, y + 0.5, w, 4, RED)
                text(middle + w + 1, y, f"+{e['points']:.1f}", 9)
            else:
                block(middle - w, y + 0.5, w, 4, BLUE)
                text(middle - w - 21, y, f"{e['points']:.1f}", 9, align="R", w=20)
            y += 7
        pdf.set_draw_color(*GREY)
        pdf.line(middle, y - 7 * len(top) - 1, middle, y - 1)
        y += 6

    # Daily screen time
    total = answers["daily_screen_time_hours"]
    parts = [(labels[name], answers[name], c) for name, c in PARTS]
    if total and all(p[1] is not None for p in parts):
        rest = round(total - sum(p[1] for p in parts), 2)
        if rest >= 0:
            parts.append(("Everything else", rest, (175, 180, 190)))
            text(LEFT, y, "Where daily screen time goes", 13, INK, True)
            text(LEFT, y + 6, f"{total:g} hours a day in total.", 9, GREY)
            y += 14
            x = LEFT + 1
            for i, (name, hours, c) in enumerate(parts):
                w = hours / total * (WIDTH - 1)
                if w > 0:
                    block(x, y, max(w - 0.6, 0.3), 6, c)
                x += w
                block(LEFT + 1 + i * 45, y + 10, 3, 3, c)
                text(LEFT + 5 + i * 45, y + 9, f"{name} {hours:g} h", 9)

    pdf.set_draw_color(*LINE)
    pdf.line(LEFT + 1, 274, LEFT + WIDTH, 274)
    text(LEFT, 277, "This is an AI analysis based on past data trends and phone habits, not a medical diagnosis.", 9, GREY)
    return bytes(pdf.output())

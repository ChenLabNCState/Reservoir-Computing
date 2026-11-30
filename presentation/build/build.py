"""Build the QRC summary deck on the NC State 16x9 template."""
import json, os, copy
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_LABEL_POSITION, XL_TICK_LABEL_POSITION
from pptx.oxml.ns import qn
from lxml import etree

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = r"c:\Users\grant\Documents\Development\Reservoir-Computing"
EQ = os.path.join(HERE, "eq")
EQSIZE = json.load(open(os.path.join(EQ, "sizes.json")))
SWEEP = json.load(open(os.path.join(HERE, "delay_sweep.json")))
OUT = os.path.join(HERE, "..", "QRC_Summary.pptx")

# NC State palette
RED = RGBColor(0xCC, 0x00, 0x00)
DARKRED = RGBColor(0x99, 0x00, 0x00)
INK = RGBColor(0x1A, 0x1A, 0x1A)
GRAY = RGBColor(0x59, 0x59, 0x59)
MUTED = RGBColor(0x8C, 0x8C, 0x8C)
CARD = RGBColor(0xF2, 0xF2, 0xF2)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
BLUE = RGBColor(0x42, 0x7E, 0x93)     # Innovation Blue
GREEN = RGBColor(0x6F, 0x7D, 0x1C)    # Genomic Green
ORANGE = RGBColor(0xD1, 0x49, 0x05)   # Pyroman Flame
FONT = "Arial"
EQ_SCALE = 0.62  # inches of slide per (px/300); keeps every equation the same type size

prs = Presentation(os.path.join(HERE, "tpl_as_pptx.pptx"))
# drop the template's empty sample slide
sldIdLst = prs.slides._sldIdLst
for sldId in list(sldIdLst):
    prs.part.drop_rel(sldId.rId); sldIdLst.remove(sldId)

L_TITLE, L_TITLEONLY, L_SECTION = prs.slide_layouts[0], prs.slide_layouts[5], prs.slide_layouts[2]


# ---------- helpers ----------
def _run_fmt(run, size, color=INK, bold=False, italic=False):
    f = run.font; f.name = FONT; f.size = Pt(size); f.bold = bold; f.italic = italic; f.color.rgb = color


def text(slide, x, y, w, h, paras, size=16, color=INK, bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, bullets=False, space_after=6, name=None):
    """paras: list of str or list of [(text, {bold, color, italic, size})] runs."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name: tb.name = name
    tf = tb.text_frame; tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.05); tf.margin_top = tf.margin_bottom = Inches(0.03)
    tf.vertical_anchor = anchor
    for i, p in enumerate(paras):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = align
        para.space_after = Pt(space_after)
        runs = p if isinstance(p, list) else [(p, {})]
        for t, o in runs:
            r = para.add_run(); r.text = t
            _run_fmt(r, o.get("size", size), o.get("color", color), o.get("bold", bold), o.get("italic", False))
        if bullets:
            pPr = para._p.get_or_add_pPr()
            pPr.set("marL", str(Inches(0.25))); pPr.set("indent", str(-Inches(0.22)))
            for tag in ("a:buNone", "a:buChar", "a:buAutoNum"):
                for el in pPr.findall(qn(tag)): pPr.remove(el)
            buClr = etree.SubElement(pPr, qn("a:buClr")); c = etree.SubElement(buClr, qn("a:srgbClr")); c.set("val", "CC0000")
            buFont = etree.SubElement(pPr, qn("a:buFont")); buFont.set("typeface", "Arial")
            bu = etree.SubElement(pPr, qn("a:buChar")); bu.set("char", "•")
    return tb


def box(slide, x, y, w, h, fill=CARD, line=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06, name=None):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if name: s.name = name
    s.fill.solid(); s.fill.fore_color.rgb = fill
    if line is None: s.line.fill.background()
    else: s.line.color.rgb = line; s.line.width = Pt(1.25)
    s.shadow.inherit = False
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = radius
    s.text_frame.text = ""
    return s


def badge(slide, x, y, label, d=0.42, fill=RED, size=14):
    s = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(d), Inches(d))
    s.fill.solid(); s.fill.fore_color.rgb = fill; s.line.fill.background(); s.shadow.inherit = False
    tf = s.text_frame; tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER; r = p.add_run(); r.text = label
    _run_fmt(r, size, WHITE, bold=True)
    return s


def eq(slide, key, x, y, scale=EQ_SCALE, center_w=None, name=None):
    pw, ph = EQSIZE[key]
    w, h = pw / 300 * scale, ph / 300 * scale
    if center_w is not None: x = x + (center_w - w) / 2
    pic = slide.shapes.add_picture(os.path.join(EQ, key + ".png"), Inches(x), Inches(y), Inches(w), Inches(h))
    pic.name = name or f"Equation {key}"
    return pic, w, h


def arrow(slide, x1, y1, x2, y2, color=GRAY):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = color; c.line.width = Pt(2)
    ln = c.line._get_or_add_ln(); tail = etree.SubElement(ln, qn("a:tailEnd")); tail.set("type", "triangle")
    return c


def new_slide(title, kicker=None, notes=None):
    s = prs.slides.add_slide(L_TITLEONLY)
    t = s.shapes.title; t.text = title
    t.left = Inches(0.5); t.width = Inches(9.0); t.top = Inches(0.72); t.height = Inches(0.62)
    for p in t.text_frame.paragraphs:
        for r in p.runs: _run_fmt(r, 28, INK, bold=True)
    if kicker:
        text(s, 0.5, 0.55, 6, 0.25, [kicker.upper()], size=10, color=RED, bold=True, name="Section kicker")
    if notes: s.notes_slide.notes_text_frame.text = notes
    return s


def picture(slide, path, x, y, w=None, h=None, name=None):
    p = slide.shapes.add_picture(path, Inches(x), Inches(y), Inches(w) if w else None, Inches(h) if h else None)
    if name: p.name = name
    return p


def style_chart(chart, legend=True, size=11):
    chart.font.name = FONT; chart.font.size = Pt(size); chart.font.color.rgb = GRAY
    chart.has_legend = legend
    if legend:
        chart.legend.position = XL_LEGEND_POSITION.TOP; chart.legend.include_in_layout = False
        chart.legend.font.size = Pt(size); chart.legend.font.name = FONT


def axis_title(ax, t, size=11):
    ax.has_title = True; ax.axis_title.text_frame.text = t
    r = ax.axis_title.text_frame.paragraphs[0].runs[0]; _run_fmt(r, size, GRAY)


def quiet_axes(chart, gridcolor="D9D9D9"):
    va, ca = chart.value_axis, chart.category_axis
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = RGBColor.from_string(gridcolor)
    va.major_gridlines.format.line.width = Pt(0.75)
    va.format.line.fill.background()
    ca.format.line.color.rgb = RGBColor.from_string("BFBFBF")
    va.tick_labels.font.size = Pt(11); ca.tick_labels.font.size = Pt(11)


# =====================================================================
# 1. Title
s = prs.slides.add_slide(L_TITLE)
s.shapes.title.text = "Quantum Reservoir Computing with Open Quantum Systems"
for p in s.shapes.title.text_frame.paragraphs:
    for r in p.runs: _run_fmt(r, 34, INK, bold=True)
sub = s.placeholders[1]
sub.text_frame.text = "Memory, information processing capacity, and benchmarks"
p2 = sub.text_frame.add_paragraph(); p2.text = "Grant Scotto  ·  Advisor: Weijian Chen"
for i, p in enumerate(sub.text_frame.paragraphs):
    for r in p.runs: _run_fmt(r, 18 if i == 0 else 16, GRAY if i == 0 else INK, bold=(i == 1))
s.notes_slide.notes_text_frame.text = (
    "Roadmap: RC basics and why it is attractive, what has been done, how we measure memory (IPC), "
    "what we found with open quantum systems as reservoirs, and conclusions plus the final plots still needed.")

# =====================================================================
# 2. What is a reservoir computer
s = new_slide("What is a reservoir computer?", "1 · Reservoir computing basics",
              "A fixed dynamical system maps the input history into a high-dimensional state. "
              "Only the linear readout W is trained, by ridge regression.")
# diagram
Y = 1.55
b = box(s, 0.5, Y + 0.35, 1.35, 0.9, fill=WHITE, line=GRAY, name="Input box")
text(s, 0.5, Y + 0.35, 1.35, 0.9, [[("Input", {"bold": True})], "u(t)"], size=14, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, space_after=0)
arrow(s, 1.9, Y + 0.8, 2.45, Y + 0.8)
res = box(s, 2.5, Y, 2.6, 1.6, fill=CARD, name="Reservoir box")
import random; random.seed(3)
nodes = [(2.85, Y + 0.35), (3.45, Y + 0.25), (4.1, Y + 0.4), (4.6, Y + 0.7), (3.1, Y + 0.95), (3.8, Y + 0.85), (4.3, Y + 1.15), (3.4, Y + 1.25)]
for (ax_, ay), (bx, by) in [(0, 1), (1, 2), (2, 3), (0, 4), (4, 5), (5, 2), (5, 6), (3, 6), (4, 7), (7, 5), (1, 5)] and [(nodes[i], nodes[j]) for i, j in [(0, 1), (1, 2), (2, 3), (0, 4), (4, 5), (5, 2), (5, 6), (3, 6), (4, 7), (7, 5), (1, 5)]]:
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(ax_ + 0.09), Inches(ay + 0.09), Inches(bx + 0.09), Inches(by + 0.09))
    c.line.color.rgb = RGBColor(0xBF, 0xBF, 0xBF); c.line.width = Pt(1.25)
for (nx, ny) in nodes:
    o = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(nx), Inches(ny), Inches(0.18), Inches(0.18))
    o.fill.solid(); o.fill.fore_color.rgb = RED; o.line.fill.background(); o.shadow.inherit = False
text(s, 2.5, Y + 1.62, 2.6, 0.3, [[("Reservoir: ", {"bold": True}), ("fixed, not trained", {})]], size=12, color=GRAY, align=PP_ALIGN.CENTER)
arrow(s, 5.15, Y + 0.8, 5.7, Y + 0.8)
box(s, 5.75, Y + 0.35, 1.55, 0.9, fill=WHITE, line=RED, name="Readout box")
text(s, 5.75, Y + 0.35, 1.55, 0.9, [[("Readout W", {"bold": True, "color": RED})], "trained"], size=14, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, space_after=0)
arrow(s, 7.35, Y + 0.8, 7.9, Y + 0.8)
box(s, 7.95, Y + 0.35, 1.55, 0.9, fill=WHITE, line=GRAY, name="Output box")
text(s, 7.95, Y + 0.35, 1.55, 0.9, [[("Output", {"bold": True})], "ŷ(t)"], size=14, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, space_after=0)
# equations row
ey = 3.75
box(s, 0.5, ey - 0.1, 9.0, 1.25, fill=CARD, name="Equation card")
_, w1, h1 = eq(s, "rc_state", 0.5, ey + 0.05, center_w=3.0)
_, w2, h2 = eq(s, "rc_readout", 3.5, ey - 0.02, center_w=3.0)
_, w3, h3 = eq(s, "rc_ridge", 6.5, ey + 0.05, center_w=3.0)
for xx, lab in [(0.5, "state update"), (3.5, "linear readout"), (6.5, "ridge-regression training")]:
    text(s, xx, ey + 0.72, 3.0, 0.3, [lab], size=11, color=GRAY, align=PP_ALIGN.CENTER)

# =====================================================================
# 3. Why reservoir computing
s = new_slide("Why reservoir computing?", "1 · Reservoir computing basics",
              "Key selling point: all the hard, nonlinear, recurrent work is done by physics; learning is a single linear solve.")
cards = [("1", "Training is one linear solve", "Ridge regression on the readout only: convex, no backpropagation through time."),
         ("2", "Memory comes for free", "Recurrent dynamics keep a fading trace of past inputs, a natural fit for time series."),
         ("3", "Physics does the computing", "Photonics, spintronics, Josephson junctions and qubits can all act as the reservoir."),
         ("4", "Fast and low power", "The computation is the hardware's own evolution; only the readout runs digitally.")]
for i, (n, h, d) in enumerate(cards):
    cx = 0.5 + (i % 2) * 4.6; cy = 1.55 + (i // 2) * 1.75
    box(s, cx, cy, 4.4, 1.5, name=f"Card {n}")
    badge(s, cx + 0.25, cy + 0.3, n)
    text(s, cx + 0.85, cy + 0.22, 3.4, 0.4, [h], size=16, bold=True)
    text(s, cx + 0.85, cy + 0.62, 3.4, 0.8, [d], size=14, color=GRAY)

# =====================================================================
# 4. What it does / downsides
s = new_slide("What can it do, and where does it struggle?", "1 · Reservoir computing basics",
              "Hyperparameters (input scaling, decay, time step) matter more than reservoir details. "
              "Next-generation RC (Gauthier 2021) shows a linear model on delayed inputs plus polynomial terms often matches RC.")
for col, (head, colr, items) in enumerate([
        ("Typical tasks", GREEN, ["Chaotic time-series forecasting (Mackey-Glass, Lorenz)",
                                  "Speech and spoken-digit recognition",
                                  "Signal processing: channel equalization, waveform classification"]),
        ("Downsides", RED, ["Hyperparameters tuned by hand (input scaling, decay, time step)",
                            "Memory vs. nonlinearity trade-off: one reservoir can't maximize both",
                            "Fixed features: simple linear baselines often match it"])]):
    cx = 0.5 + col * 4.6
    box(s, cx, 1.5, 4.4, 3.5, name=f"{head} card")
    badge(s, cx + 0.25, 1.7, "✓" if col == 0 else "!", fill=colr, size=16)
    text(s, cx + 0.8, 1.72, 3.4, 0.4, [head], size=18, bold=True)
    text(s, cx + 0.25, 2.35, 3.95, 2.6, items, size=15, bullets=True, space_after=12)

# =====================================================================
# 5. Classical -> quantum
s = new_slide("From classical to quantum reservoirs", "1 · Reservoir computing basics",
              "The reservoir is an open quantum system. The input sets the drive amplitude for one pulse of length tau; "
              "after each pulse we record expectation values. Dissipation erases old inputs, which supplies fading memory.")
text(s, 0.5, 1.55, 4.3, 3.4, [
    "Reservoir = an open (dissipative) quantum system",
    "Each input uₖ sets the drive amplitude for one pulse of length τ",
    "Features = measured expectation values ⟨Oᵢ⟩",
    "Dissipation κ erases old inputs and provides fading memory",
    "Hilbert space grows as 2ⁿ, so many potential features"], size=15, bullets=True, space_after=10)
box(s, 5.0, 1.55, 4.5, 3.35, name="Equation card")
text(s, 5.2, 1.65, 4.1, 0.3, ["Lindblad master equation"], size=12, color=GRAY, bold=True)
eq(s, "lindblad", 5.0, 2.07, scale=0.44, center_w=4.5)
text(s, 5.2, 3.05, 4.1, 0.3, ["Reservoir features"], size=12, color=GRAY, bold=True)
eq(s, "features", 5.0, 3.5, center_w=4.5)
text(s, 5.2, 4.25, 4.1, 0.5, ["Readout is the same linear regression as the classical case"], size=12, color=GRAY, align=PP_ALIGN.CENTER)

# =====================================================================
# 6. Literature timeline
s = new_slide("Previous work", "2 · Literature",
              "ESN and LSM introduced RC; Appeltant showed a single delayed nonlinear node suffices; Dambre defined IPC; "
              "Fujii and Nakajima proposed QRC; Govia used a single oscillator; Gauthier's NG-RC is a strong classical baseline; "
              "Martinez-Pena and Sannia study how dissipation and dynamical phase affect QRC.")
events = [("2001–02", "Echo-state & liquid-state machines", "Jaeger; Maass et al."),
          ("2011", "Single-node delay reservoir", "Appeltant et al."),
          ("2012", "Information processing capacity", "Dambre et al."),
          ("2017", "Quantum RC with spin networks", "Fujii & Nakajima"),
          ("2021", "Single-oscillator QRC; next-gen RC", "Govia et al.; Gauthier et al."),
          ("2021–24", "Dissipation as a resource", "Martínez-Peña et al.; Sannia et al.")]
ly = 2.55
ln_ = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(0.7), Inches(ly), Inches(9.3), Inches(ly))
ln_.line.color.rgb = RGBColor(0xBF, 0xBF, 0xBF); ln_.line.width = Pt(2.5)
step = 8.6 / len(events)
for i, (yr, what, who) in enumerate(events):
    cx = 0.7 + step * (i + 0.5)
    q = "quantum" in what.lower() or "QRC" in what or "Dissipation" in what
    o = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(cx - 0.11), Inches(ly - 0.11), Inches(0.22), Inches(0.22))
    o.fill.solid(); o.fill.fore_color.rgb = RED if q else GRAY; o.line.fill.background(); o.shadow.inherit = False
    text(s, cx - step / 2, ly - 0.72, step, 0.4, [yr], size=16, bold=True, color=RED if q else INK, align=PP_ALIGN.CENTER)
    text(s, cx - step / 2 + 0.03, ly + 0.25, step - 0.06, 0.9, [what], size=13, bold=True, align=PP_ALIGN.CENTER)
    text(s, cx - step / 2 + 0.03, ly + 1.15, step - 0.06, 0.6, [who], size=11, color=GRAY, align=PP_ALIGN.CENTER)
o = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(0.7), Inches(4.65), Inches(0.16), Inches(0.16))
o.fill.solid(); o.fill.fore_color.rgb = RED; o.line.fill.background()
text(s, 0.9, 4.57, 3, 0.3, ["quantum reservoir work"], size=11, color=GRAY)
o = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(3.4), Inches(4.65), Inches(0.16), Inches(0.16))
o.fill.solid(); o.fill.fore_color.rgb = GRAY; o.line.fill.background()
text(s, 3.6, 4.57, 3, 0.3, ["classical foundations"], size=11, color=GRAY)

# =====================================================================
# 7. IPC definition
s = new_slide("Information processing capacity (IPC)", "3 · Capacity and memory",
              "IPC asks how well a linear readout of the reservoir can reconstruct every orthogonal function of past inputs. "
              "Summed over a complete basis, the total cannot exceed the number of linearly independent features K.")
text(s, 0.5, 1.55, 4.0, 3.4, [
    "Drive with i.i.d. input u ∈ [−1, 1]",
    "Targets: products of normalized Legendre polynomials of past inputs",
    "Capacity 1 = perfect reconstruction, 0 = none",
    "Sum over all targets is bounded by the number of features K",
    "Grouping by total degree D separates memory (D = 1) from nonlinearity"], size=15, bullets=True, space_after=10)
box(s, 4.75, 1.5, 4.75, 3.5, name="Equation card")
for i, (k, lab) in enumerate([("target", "target function"), ("capacity", "capacity of one target"), ("total", "total capacity")]):
    yy = 1.62 + i * 1.12
    text(s, 4.9, yy, 4.4, 0.25, [lab], size=11, color=GRAY, bold=True)
    eq(s, k, 4.75, yy + 0.27, center_w=4.75, scale=0.6 if k == "target" else 0.68)

# =====================================================================
# 8. Logistic map validation
s = new_slide("Validating IPC on the driven logistic map", "3 · Capacity and memory",
              "Reproduction of Dambre et al. 2012, Fig. on the logistic map: capacity normalized to 1 for a single node. "
              "As input scaling grows, capacity moves from linear memory into nonlinear terms.")
picture(s, os.path.join(REPO, r"test_plots\IPC_Test\Logistic_Map\ipc_logistic_sweep_2.png"), 0.5, 1.45, h=3.6, name="Logistic map IPC sweep")
text(s, 5.25, 1.6, 4.25, 3.4, [
    "Single-node map: total capacity is at most 1",
    "Small input scaling ι: linear memory (D = 1) dominates",
    "Larger ι: capacity shifts to higher degrees, the same trend as Dambre et al.",
    "Our degree 3–4 share is larger than published, which points to estimator noise"], size=15, bullets=True, space_after=12)

# =====================================================================
# 9. Noise floor
s = new_slide("The noise floor grows with the number of targets", "3 · Capacity and memory",
              "Each target that the reservoir cannot actually reproduce still picks up roughly K/T capacity from a finite-sample fit. "
              "With 10^5 targets at high degree this adds up to more than the bound. Values shown for tau_max = 20.")
cd = CategoryChartData(); cd.categories = [f"D = {d}" for d in range(1, 7)]
cd.add_series("Number of targets", [20, 210, 1540, 8855, 42504, 177100])
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.5), Inches(1.45), Inches(4.6), Inches(3.6), cd)
ch = gf.chart; style_chart(ch, legend=False); quiet_axes(ch)
ch.has_title = True; ch.chart_title.text_frame.text = "Targets per degree (τmax = 20, log scale)"
_run_fmt(ch.chart_title.text_frame.paragraphs[0].runs[0], 12, GRAY, bold=True)
ch.value_axis.tick_labels.number_format = '#,##0'; ch.value_axis.tick_labels.number_format_is_linked = False
va = ch.value_axis._element; scaling = va.find(qn("c:scaling"))
lb = etree.SubElement(scaling, qn("c:logBase")); lb.set("val", "10"); scaling.remove(lb); scaling.insert(0, lb)
ser = ch.plots[0].series[0]; ser.format.fill.solid(); ser.format.fill.fore_color.rgb = GRAY
ch.plots[0].gap_width = 60
pl = ch.plots[0]; pl.has_data_labels = True; pl.data_labels.font.size = Pt(10); pl.data_labels.number_format = '#,##0'
pl.data_labels.number_format_is_linked = False; pl.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
box(s, 5.35, 1.45, 4.15, 1.0, name="Noise equation card")
eq(s, "noise", 5.35, 1.6, scale=0.5, center_w=4.15)
for i, (big, small) in enumerate([("7.09", "qubit total (bound K = 2)"), ("33.7", "cavity total (bound K = 8)")]):
    cx = 5.35 + i * 2.15
    text(s, cx, 2.6, 2.0, 0.7, [big], size=36, bold=True, color=RED)
    text(s, cx, 3.25, 2.0, 0.5, [small], size=12, color=GRAY)
text(s, 5.35, 3.85, 4.15, 1.2, ["Degree ≥ 4 values are mostly noise; a fixed 3K/T threshold is not enough"],
     size=14, bullets=True)

# =====================================================================
# 10. Reservoirs studied
s = new_slide("Open quantum systems studied", "4 · Open quantum systems as reservoirs",
              "All three reservoirs use the same protocol: 20-pulse input window, pulse length 0.1, decay 2.7, "
              "state reset at the start of each window, ridge-regression readout.")
rs = [("Single qubit", "H_qubit", "K = 2 features", "⟨σᶻ⟩, ⟨σʸ⟩"),
      ("Driven cavity", "H_cavity", "K = 8 features", "Fock populations P₀ … P₇ (10 levels)"),
      ("Qubit network (3–5)", "H_chain", "K = 3n + edges", "⟨Xᵢ⟩, ⟨Yᵢ⟩, ⟨Zᵢ⟩ + ⟨ZᵢZⱼ⟩; chain, triangle, star")]
for i, (nm, k, feat, desc) in enumerate(rs):
    cx = 0.5 + i * 3.05
    box(s, cx, 1.55, 2.85, 2.75, name=f"{nm} card")
    text(s, cx + 0.15, 1.67, 2.55, 0.4, [nm], size=17, bold=True, align=PP_ALIGN.CENTER)
    eq(s, k, cx, 2.25 if k != "H_chain" else 2.15, scale=0.47, center_w=2.85)
    text(s, cx + 0.15, 3.05, 2.55, 0.35, [feat], size=16, bold=True, color=RED, align=PP_ALIGN.CENTER)
    text(s, cx + 0.15, 3.45, 2.55, 0.8, [desc], size=13, color=GRAY, align=PP_ALIGN.CENTER)
text(s, 0.5, 4.5, 9.0, 0.4, [[("Protocol: ", {"bold": True}), ("20-pulse window, τ = 0.1, κ = 2.7, reset every window, readout with bias", {})]],
     size=13, color=GRAY, align=PP_ALIGN.CENTER)

# =====================================================================
# 11. Dynamics
s = new_slide("Reservoir response to Mackey-Glass input", "4 · Open quantum systems as reservoirs",
              "Same 20-input window fed to both reservoirs at kappa = 2.7. The qubit's features swing and then settle; "
              "the cavity populations spread only over n <= 3, so P4 to P7 are wasted features.")
picture(s, os.path.join(HERE, "dyn_qubit.png"), 0.5, 1.45, w=4.4, name="Qubit dynamics")
picture(s, os.path.join(HERE, "dyn_cavity.png"), 5.1, 1.45, w=4.4, name="Cavity dynamics")
text(s, 0.5, 4.0, 4.4, 0.3, [[("Single qubit", {"bold": True})]], size=14, align=PP_ALIGN.CENTER)
text(s, 5.1, 4.0, 4.4, 0.3, [[("Driven cavity", {"bold": True})]], size=14, align=PP_ALIGN.CENTER)
text(s, 0.5, 4.35, 4.4, 0.7, ["Both features respond, then relax toward a drive-dependent steady state"], size=13, color=GRAY, bullets=True)
text(s, 5.1, 4.35, 4.4, 0.7, ["Weight stays in n ≤ 3: P₄ … P₇ ≈ 0, so half the features carry no signal"], size=13, color=GRAY, bullets=True)

# =====================================================================
# 12. One-step prediction bar chart
d1 = {k: SWEEP[k][0] for k in ["qubit", "cavity", "chain", "triangle", "linear", "persistence"]}
rows = [("Driven cavity", d1["cavity"]), ("Single qubit", d1["qubit"]), ("Persistence (copy last input)", d1["persistence"]),
        ("3-qubit chain", d1["chain"]), ("3-qubit triangle", d1["triangle"]), ("Linear fit, 20 past inputs", d1["linear"])]
s = new_slide("One-step Mackey-Glass prediction", "4 · Open quantum systems as reservoirs",
              "NRMSE on the held-out quarter of a 1000-point Mackey-Glass series (tau = 17), delay = 1. "
              "Persistence just outputs the most recent input. A linear fit on 2 past inputs gives 0.027.")
cd = CategoryChartData(); cd.categories = [r[0] for r in rows]; cd.add_series("NRMSE", [round(r[1], 3) for r in rows])
gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(0.4), Inches(1.4), Inches(5.6), Inches(3.7), cd)
ch = gf.chart; style_chart(ch, legend=False); quiet_axes(ch)
ch.has_title = True; ch.chart_title.text_frame.text = "NRMSE at delay = 1 (lower is better)"
_run_fmt(ch.chart_title.text_frame.paragraphs[0].runs[0], 12, GRAY, bold=True)
pl = ch.plots[0]; pl.gap_width = 50; pl.vary_by_categories = False
pl.has_data_labels = True; pl.data_labels.font.size = Pt(11); pl.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
pl.data_labels.number_format = '0.000'; pl.data_labels.number_format_is_linked = False
ser = pl.series[0]; ser.format.fill.solid(); ser.format.fill.fore_color.rgb = RED
colors = [RED, RED, MUTED, RED, RED, INK]
for i, c in enumerate(colors):
    pt = ser.points[i]; pt.format.fill.solid(); pt.format.fill.fore_color.rgb = c
ch.value_axis.maximum_scale = 0.9; ch.value_axis.tick_labels.number_format = '0.0'; ch.value_axis.tick_labels.number_format_is_linked = False
box(s, 6.25, 1.5, 3.25, 2.55, name="Takeaway card")
text(s, 6.4, 1.6, 3.0, 2.4, [
    [("Qubit and cavity do worse ", {"bold": True}), ("than copying the last input", {})],
    [("Best QRC (triangle) ", {"bold": True}), (f"beats persistence by {100*(1-d1['triangle']/d1['persistence']):.0f}%", {})],
    [("A linear fit on just 2 past inputs ", {"bold": True}), ("(0.027) beats every quantum reservoir", {})]],
    size=14, bullets=True, space_after=12)

# =====================================================================
# 13. Delay sweep line chart
s = new_slide("Reservoirs win only at long horizons", "4 · Open quantum systems as reservoirs",
              "Each reservoir is simulated once; the readout is refit for every delay (current code, with bias). "
              "Below about 10 steps the linear fit on raw inputs wins. Between 15 and 19 steps the cavity and chain reach about 0.19 "
              "while the linear fit is stuck near 0.40, so their nonlinear features add real information. Only 230 test points, so confirm on a longer series.")
cd = CategoryChartData(); cd.categories = [str(d) for d in SWEEP["delays"]]
series = [("Single qubit", "qubit", RED, False), ("Driven cavity", "cavity", BLUE, False),
          ("3-qubit chain", "chain", GREEN, False), ("Linear fit (20 inputs)", "linear", INK, True)]
for lab, k, _, _ in series: cd.add_series(lab, [round(v, 4) for v in SWEEP[k]])
gf = s.shapes.add_chart(XL_CHART_TYPE.LINE, Inches(0.4), Inches(1.4), Inches(6.0), Inches(3.7), cd)
ch = gf.chart; style_chart(ch, legend=True); quiet_axes(ch)
for (lab, k, col, dash), ser_ in zip(series, ch.plots[0].series):
    ser_.format.line.color.rgb = col; ser_.format.line.width = Pt(2.5); ser_.smooth = False
    if dash: ser_.format.line.dash_style = 4  # dash
axis_title(ch.category_axis, "prediction delay (steps)"); axis_title(ch.value_axis, "NRMSE")
ch.value_axis.minimum_scale = 0; ch.value_axis.tick_labels.number_format = '0.0'; ch.value_axis.tick_labels.number_format_is_linked = False
ch.category_axis.tick_label_position = XL_TICK_LABEL_POSITION.LOW
text(s, 6.6, 1.55, 2.9, 3.4, [
    [("Short horizons: ", {"bold": True}), ("the linear fit wins up to ~10 steps", {})],
    [("15–19 steps: ", {"bold": True}), ("cavity and chain reach 0.19 vs. 0.40 for linear", {})],
    [("Next check: ", {"bold": True}), ("a quadratic (NG-RC) baseline and a longer test set", {})]], size=14, bullets=True, space_after=12)

# =====================================================================
# 14. IPC qubit vs cavity
qub = [0.714, 0.000, 0.033, 0.244, 1.101, 4.999]
cav = [0.000, 0.440, 0.083, 0.696, 5.148, 27.294]
s = new_slide("Single-qubit and cavity IPC", "4 · Open quantum systems as reservoirs",
              "Values read from test_plots/IPC_Test qubit_capacities.png and fock_capacities.png (older runs, up to degree 6). "
              "Totals exceed the bound K, so everything from degree 4 up should be treated as noise until the threshold is fixed.")
cd = CategoryChartData(); cd.categories = [f"D = {d}" for d in range(1, 7)]
cd.add_series("Single qubit (K = 2)", qub); cd.add_series("Driven cavity (K = 8)", cav)
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.4), Inches(1.4), Inches(5.6), Inches(3.7), cd)
ch = gf.chart; style_chart(ch, legend=True); quiet_axes(ch)
for ser_, col in zip(ch.plots[0].series, [RED, BLUE]):
    ser_.format.fill.solid(); ser_.format.fill.fore_color.rgb = col
ch.plots[0].gap_width = 60; ch.plots[0].overlap = -10
pl = ch.plots[0]; pl.has_data_labels = True; pl.data_labels.font.size = Pt(9); pl.data_labels.number_format = '0.00'
pl.data_labels.number_format_is_linked = False; pl.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
axis_title(ch.value_axis, "capacity per degree")
ch.value_axis.tick_labels.number_format = '0'; ch.value_axis.tick_labels.number_format_is_linked = False
box(s, 6.25, 1.5, 3.25, 2.55, name="Takeaway card")
text(s, 6.4, 1.6, 3.0, 2.4, [
    [("D ≥ 4 is noise: ", {"bold": True}), ("totals break the bound K", {})],
    [("Qubit: ", {"bold": True}), ("linear memory 0.71, almost no D = 2–3", {})],
    [("Cavity: ", {"bold": True}), ("zero linear memory (D = 1), next slide explains why", {})]],
    size=14, bullets=True, space_after=12)

# =====================================================================
# 15. Parity symmetry
s = new_slide("Why the cavity has no linear memory", "4 · Open quantum systems as reservoirs",
              "H = u(a + a dagger) only displaces the vacuum, so the state stays a coherent state with amplitude linear in the input. "
              "Photon-number populations depend only on |alpha|^2, so flipping the sign of every input leaves them unchanged. "
              "Every odd-degree capacity is therefore exactly zero for a zero-mean input.")
box(s, 0.5, 1.5, 9.0, 1.05, name="Parity equation card")
eq(s, "parity", 0.5, 1.82, center_w=9.0)
for i, (head, body, col) in enumerate([
        ("Driven cavity", "Linear drive keeps a coherent state |α⟩. Populations depend only on |α|², so they are even in u and all odd-degree capacity vanishes.", BLUE),
        ("Single qubit", "⟨σz⟩ is even in u and ⟨σy⟩ is odd, so all of the qubit's linear memory has to come from one feature.", RED),
        ("Fixes to test", "Measure quadratures ⟨a + a†⟩, add a Kerr term K a†a†aa, or offset the input so it is not zero-mean.", GREEN)]):
    cx = 0.5 + i * 3.05
    box(s, cx, 2.75, 2.85, 2.25, name=f"{head} card")
    badge(s, cx + 0.2, 2.92, str(i + 1), d=0.38, fill=col, size=13)
    text(s, cx + 0.7, 2.93, 2.05, 0.4, [head], size=15, bold=True)
    text(s, cx + 0.2, 3.42, 2.5, 1.55, [body], size=12, color=GRAY)

# =====================================================================
# 15b. Network IPC
s = new_slide("5-qubit networks: graded decay unlocks capacity", "4 · Open quantum systems as reservoirs",
              "From chain_capacities.png, star_capacities.png and star_capacities_uniformkappa.png (T = 5000, tau_max = 20, D up to 5). "
              "Graded decay: kappa_i = 2.7 exp(-i), so the far qubits decay slowly and hold older inputs. "
              "K counts the bias, 15 local Paulis, and one ZZ correlator per edge: chain 20, star 26.")
nets = [("Star, uniform κ (K = 26)", [2.970, 2.113, 0.000], MUTED),
        ("Chain, graded κ (K = 20)", [7.934, 8.446, 0.586], BLUE),
        ("Star, graded κ (K = 26)", [8.104, 13.006, 0.101], RED)]
cd = CategoryChartData(); cd.categories = ["D = 1 (memory)", "D = 2", "D ≥ 3"]
for nm, v, _ in nets: cd.add_series(nm, v)
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.4), Inches(1.4), Inches(5.6), Inches(3.7), cd)
ch = gf.chart; style_chart(ch, legend=True); quiet_axes(ch)
for ser_, (_, _, col) in zip(ch.plots[0].series, nets):
    ser_.format.fill.solid(); ser_.format.fill.fore_color.rgb = col
ch.plots[0].gap_width = 60; ch.plots[0].overlap = -10
pl = ch.plots[0]; pl.has_data_labels = True; pl.data_labels.font.size = Pt(10); pl.data_labels.number_format = '0.0'
pl.data_labels.number_format_is_linked = False; pl.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
axis_title(ch.value_axis, "capacity per degree")
ch.value_axis.tick_labels.number_format = '0'; ch.value_axis.tick_labels.number_format_is_linked = False
for i, (big, small) in enumerate([("4×", "total IPC with graded κ (21.2 vs 5.1)"), ("19 / 20", "linear lags recalled: the full reset window")]):
    yy = 1.45 + i * 1.2
    text(s, 6.25, yy, 3.25, 0.65, [big], size=34, bold=True, color=RED)
    text(s, 6.25, yy + 0.62, 3.25, 0.5, [small], size=12, color=GRAY)
text(s, 6.25, 3.9, 3.25, 1.2, ["Both stay below K. Star > chain mostly from extra features (C/K ≈ 0.82 vs 0.85)"],
     size=13, bullets=True)

# =====================================================================
# 16. Conclusions
s = new_slide("Conclusions (draft)", "5 · Conclusions",
              "Draft conclusions drawn from the existing test_plots. Items 1 and 2 are the strongest; 3 to 5 need the final runs to confirm.")
concl = [("Small QRCs lose to trivial baselines.", " Qubit and cavity do worse than copying the last input; a 2-input linear fit beats every QRC."),
         ("Heterogeneous decay rates are the biggest lever.", " Graded κ gives a 5-qubit star 4× the IPC of uniform κ."),
         ("Capacity sits almost entirely in D ≤ 2.", " Star vs. chain gains track feature count, not topology."),
         ("Symmetry limits what the readout can see.", " A linearly driven cavity read in the Fock basis has zero odd-degree IPC."),
         ("Reservoirs win only at long horizons.", " At 15–19 steps, cavity and chain reach NRMSE ≈ 0.19 vs. 0.40 for a linear fit."),
         ("Older single-qubit and cavity IPC runs break the bound K.", " They need a rerun at the network settings.")]
for i, (h, b) in enumerate(concl):
    yy = 1.42 + i * 0.61
    badge(s, 0.5, yy + 0.09, str(i + 1), d=0.4)
    text(s, 1.05, yy, 8.45, 0.58, [[(h, {"bold": True}), (b, {"color": GRAY})]], size=14, anchor=MSO_ANCHOR.MIDDLE)

# =====================================================================
# 17. Gaps & proposed final plots
s = new_slide("Open gaps and proposed final plots", "5 · Conclusions",
              "Pick one or two for the final figures. Recommended: row 1 (kappa spread on the 5-qubit star, NRMSE and IPC) plus row 4 (NG-RC baseline). "
              "Also not yet covered: IPC uses u in [-1, 1] while Mackey-Glass input lives in [0.8, 1.5].")
rows = [("Gap", "Proposed final plot", "Cost"),
        ("Graded κ untested on prediction; κ = 0.5 delay plot duplicates κ = 2.7", "NRMSE and IPC vs. κ spread for the 5-qubit star", "Medium"),
        ("Old qubit and cavity IPC exceed K", "Rerun at network settings with a χ² significance threshold", "Low"),
        ("Window reset caps memory at 20 steps", "IPC vs. window size, or continuous evolution without reset", "Medium"),
        ("Long-horizon win may be just quadratic terms", "NRMSE vs. delay with an NG-RC baseline (lags + quadratics)", "Low"),
        ("Cavity is a linear system", "IPC vs. Kerr strength, or with quadrature readout", "Medium")]
tbl = s.shapes.add_table(len(rows), 3, Inches(0.5), Inches(1.45), Inches(9.0), Inches(3.5)).table
tbl.columns[0].width = Inches(3.1); tbl.columns[1].width = Inches(4.9); tbl.columns[2].width = Inches(1.0)
for r, row in enumerate(rows):
    for c, val in enumerate(row):
        cell = tbl.cell(r, c); cell.text = ""
        cell.margin_left = cell.margin_right = Inches(0.08); cell.margin_top = cell.margin_bottom = Inches(0.04)
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]; run = p.add_run(); run.text = val
        _run_fmt(run, 13 if r else 13, WHITE if r == 0 else INK, bold=(r == 0 or c == 0))
        cell.fill.solid(); cell.fill.fore_color.rgb = RED if r == 0 else (CARD if r % 2 else WHITE)
tblPr = tbl._tbl.tblPr; tblPr.set("bandRow", "0"); tblPr.set("firstRow", "1")

# =====================================================================
# 18. References
s = new_slide("References", None)
refs = ["H. Jaeger, GMD Report 148 (2001); W. Maass et al., Neural Comput. 14, 2531 (2002).",
        "L. Appeltant et al., Nat. Commun. 2, 468 (2011).",
        "J. Dambre et al., Information processing capacity of dynamical systems, Sci. Rep. 2, 514 (2012).",
        "K. Fujii & K. Nakajima, Phys. Rev. Applied 8, 024030 (2017).",
        "L. C. G. Govia et al., Phys. Rev. Research 3, 013077 (2021).",
        "D. J. Gauthier et al., Next generation reservoir computing, Nat. Commun. 12, 5564 (2021).",
        "R. Martínez-Peña et al., Phys. Rev. Lett. 127, 100502 (2021).",
        "A. Sannia et al., Dissipation as a resource for quantum reservoir computing, Quantum 8, 1291 (2024).",
        "T. Kubota et al., Phys. Rev. Research 3, 043135 (2021).",
        "F. Köster & A. Uchida, Reservoir computing as a language model, arXiv:2507.15779 (2025)."]
text(s, 0.5, 1.4, 9.0, 3.7, refs, size=11, color=INK, space_after=5)

prs.save(OUT)
print("saved", OUT, len(prs.slides._sldIdLst), "slides")

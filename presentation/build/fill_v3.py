"""v2 -> v3: Bloch-sphere figure on the 'Extracted features?' slide, and the image references typed into the list."""
import copy
import os

from PIL import Image
from pptx import Presentation
from pptx.util import Inches

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "QRC_Summary_v2.pptx")
DST = os.path.join(HERE, "..", "QRC_Summary_v3.pptx")

prs = Presentation(SRC)


def slide_titled(title):
    for s in prs.slides:
        if s.shapes.title is not None and s.shapes.title.text_frame.text.strip().startswith(title):
            return s
    raise KeyError(title)


# ---- Extracted features: Bloch sphere showing the dynamics stay on the y-z plane ------------
s = slide_titled("Extracted features")
img = os.path.join(HERE, "figs", "bloch_yz.png")
pw, ph = Image.open(img).size
h = 2.15
w = h * pw / ph
pic = s.shapes.add_picture(img, Inches((10 - w) / 2), Inches(3.35), Inches(w), Inches(h))
pic.name = "Bloch y-z plane figure"

# ---- References: replace the pasted image with entries in the existing format ----------------
s = slide_titled("References")
box = next(sh for sh in s.shapes if sh.has_text_frame and "Dambre" in sh.text_frame.text)
for sh in list(s.shapes):
    if sh.shape_type == 13:                      # the pasted reference image
        sh._element.getparent().remove(sh._element)
new_refs = [
    "B. Carles et al., Experimental quantum reservoir computing with a circuit quantum electrodynamics system, "
    "arXiv:2506.22016 (2025).",
    "J. Dudas et al., Quantum reservoir neural network implementation on coherently coupled quantum oscillators, "
    "arXiv:2209.03221 (2023).",
]
paras = box.text_frame.paragraphs
anchor = next(p for p in paras if "Kubota" in p.text)    # insert after the last journal entry, before the URL
template = anchor._p
for text in reversed(new_refs):
    p = copy.deepcopy(template)
    runs = p.findall("{http://schemas.openxmlformats.org/drawingml/2006/main}r")
    for r in runs[1:]:
        p.remove(r)
    runs[0].find("{http://schemas.openxmlformats.org/drawingml/2006/main}t").text = text
    anchor._p.addnext(p)
box.height = Inches(3.6)

prs.save(DST)
print("saved", os.path.abspath(DST))

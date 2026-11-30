"""Fill the graphics/equation gaps in the hand-edited deck. Reads QRC_Summary.pptx, writes QRC_Summary_v2.pptx."""
import copy
import os
import sys

from PIL import Image
from pptx import Presentation
from pptx.util import Inches

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "QRC_Summary.pptx")
DST = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "QRC_Summary_v2.pptx")
EQ_IN_PER_PX = 2.31 / 1476          # same scale as the equations already in the deck


def find(slide, name=None, text=None):
    for sh in slide.shapes:
        if name and sh.name == name:
            return sh
        if text and sh.has_text_frame and text in sh.text_frame.text:
            return sh
    raise KeyError(name or text)


def delete(shape):
    shape._element.getparent().remove(shape._element)


def picture(slide, path, x, y, w=None, h=None, name=None, center_w=None, max_w=None, max_h=None):
    pw, ph = Image.open(path).size
    if w is None and h is None and max_w and max_h:        # fit inside the max_w x max_h box
        w = min(max_w, max_h * pw / ph)
        h = w * ph / pw
    elif w is None and h is None:
        w, h = pw * EQ_IN_PER_PX, ph * EQ_IN_PER_PX
    elif w is None:
        w = h * pw / ph
    elif h is None:
        h = w * ph / pw
    if max_w and w > max_w:
        w, h = max_w, max_w * ph / pw
    if max_h and h > max_h:
        w, h = max_h * pw / ph, max_h
    if center_w is not None:        # center horizontally inside [x, x + center_w]
        x = x + (center_w - w) / 2
    pic = slide.shapes.add_picture(path, Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        pic.name = name
    return pic


def clone(slide, src_shape, x, y, w=None, h=None, text=None, name=None):
    """Copy a shape (keeps its formatting) onto `slide`, move it, and optionally replace its text."""
    el = copy.deepcopy(src_shape._element)
    slide.shapes._spTree.append(el)
    sh = slide.shapes[-1]
    sh.left, sh.top = Inches(x), Inches(y)
    if w is not None:
        sh.width = Inches(w)
    if h is not None:
        sh.height = Inches(h)
    if text is not None:
        para = sh.text_frame.paragraphs[0]
        for p in sh.text_frame.paragraphs[1:]:
            p._p.getparent().remove(p._p)
        para.runs[0].text = text
        for r in para.runs[1:]:
            r._r.getparent().remove(r._r)
    if name:
        sh.name = name
    return sh


def notes(slide, text):
    """Add to the speaker notes without overwriting what is already there."""
    tf = slide.notes_slide.notes_text_frame
    if tf is None:                  # notes page without a body placeholder (made by hand in PowerPoint)
        print("  skipped notes: no notes body placeholder")
        return
    tf.text = (tf.text.strip() + "\n\n" + text) if tf.text.strip() else text


prs = Presentation(SRC)
S = prs.slides
eq = lambda k: os.path.join(HERE, "eq", k + ".png")
fig = lambda k: os.path.join(HERE, "figs", k + ".png")
card_src = find(S[3], name="Equation card")             # slide 4: grey rounded equation card
label_src = find(S[3], text="Lindblad master equation")  # slide 4: grey bold card label

# ---- Slide 3: Key properties -> one panel per property -------------------------------------
s = S[2]
delete(find(s, text="INSERT IMAGE HERE"))
picture(s, fig("key_properties"), 4.75, 1.5, w=4.85, name="Key properties figure")
notes(s, "Illustrated on a small classical echo-state reservoir. Reproducibility: two different initial "
         "states driven by the same input converge to the same trajectory (echo-state property). Fading memory: "
         "how well a linear readout recovers the input k steps back. Nonlinear mixing: features are nonlinear "
         "functions of the input. High-dimensional state: one scalar input drives many distinct features.")

# ---- Slide 7: Data encoding / extraction -> windowing diagram ------------------------------
s = S[6]
delete(find(s, text="INSERT IMAGE HERE"))
picture(s, fig("windowing"), 4.9, 1.55, w=4.75, name="Windowing diagram")
notes(s, "Each window of W inputs starts from the same initial state rho_0, is applied as W pulses of length "
         "tau, and the expectation values measured at the end give one column of X (plus a constant bias row). "
         "The window then slides forward by one step. Because every window restarts from rho_0, the reservoir "
         "can remember at most W inputs.")

# ---- Slide 10: EP -> effective Hamiltonian, eigenvalues and the EP plot ---------------------
s = S[9]
find(s, text="Driven and lossy qubit").height = Inches(1.0)
clone(s, card_src, 0.5, 2.95, w=4.35, h=2.45, name="EP equation card")
clone(s, label_src, 0.68, 3.03, w=4.0, text="Post-selected (no-jump) qubit")
picture(s, eq("H_eff"), 0.5, 3.36, center_w=4.35)
clone(s, label_src, 0.68, 3.78, w=4.0, text="Eigenvalues")
picture(s, eq("lambda_pm"), 0.5, 4.1, center_w=4.35)
clone(s, label_src, 0.68, 4.55, w=4.0, text="Exceptional point (critical damping)")
picture(s, eq("ep_cond"), 0.5, 4.92, center_w=4.35)
picture(s, fig("ep_eigenvalues"), 5.2, 2.85, h=2.65, name="EP eigenvalue plot")
notes(s, "The g/e block of the transmon, with |e> leaking to |f> at rate gamma and post-selected on no leak, "
         "evolves under a non-Hermitian H_eff. Its eigenvalues have a square-root branch point at gamma = 2 Omega: "
         "below it the two modes oscillate with the same decay (under-damped), at the EP both the eigenvalues and "
         "eigenvectors coalesce (critical damping), and above it the oscillation stops and the decay rates split "
         "(over-damped).")

# ---- Slide 14: Types of reservoirs -> 1D chain card + topology sketches --------------------
s = S[13]
k_src = find(s, text="K = 3n + edges")
f_src = find(s, text="Zⱼ⟩")
picture(s, eq("H_chain_nn"), 3.55, 2.15, center_w=2.85, max_w=2.6, name="Equation H_chain_nn")
picture(s, eq("L_multi"), 3.55, 2.68, center_w=2.85, max_h=0.27, name="Equation L chain")
picture(s, eq("L_multi"), 6.60, 2.68, center_w=2.85, max_h=0.27, name="Equation L full")
clone(s, k_src, 3.70, 3.05, text="K = 3n + (n − 1)")
clone(s, f_src, 3.70, 3.45, text="⟨Xᵢ⟩, ⟨Yᵢ⟩, ⟨Zᵢ⟩ + ⟨ZᵢZᵢ₊₁⟩")
for x0, name in [(0.5, "single"), (3.55, "chain"), (6.6, "full")]:
    picture(s, fig("topo_" + name), x0, 4.45, center_w=2.85, max_w=2.4, max_h=0.9, name=f"Topology {name}")
notes(s, "All three use the same protocol: input u_k drives qubit 1 for one pulse per step, each qubit i decays "
         "at its own rate kappa_i, 20-pulse windows with reset, ridge-regression readout. The chain couples only "
         "nearest neighbours (n - 1 edges); the fully interconnected network couples every pair (n(n-1)/2 edges). "
         "Features are X, Y, Z on every qubit plus a ZZ correlator on every coupled pair.")

prs.save(DST)
print("saved", os.path.abspath(DST))

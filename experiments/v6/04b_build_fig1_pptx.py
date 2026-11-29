"""Generate native editable PowerPoint (.pptx) for Fig. 2 (clean uncrowded 4-stage pipeline, matching muted palette)."""
from pathlib import Path
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

BASE = Path(__file__).resolve().parents[2]
EDIT_DIR = BASE / "paper" / "ieee" / "figs"
EDIT_DIR.mkdir(parents=True, exist_ok=True)

NAVY = RGBColor(0x2B, 0x5C, 0x8F)
TEAL = RGBColor(0x2E, 0x8B, 0x78)
OCHRE = RGBColor(0xC7, 0x93, 0x4B)
TERRA = RGBColor(0xC0, 0x5A, 0x43)
SLATE = RGBColor(0x6F, 0x7D, 0x8C)
BLACK = RGBColor(0x00, 0x00, 0x00)

T_NAVY = RGBColor(0xEE, 0xF3, 0xF8); H_NAVY = RGBColor(0xDC, 0xE7, 0xF2)
T_TEAL = RGBColor(0xEC, 0xF5, 0xF2); H_TEAL = RGBColor(0xD5, 0xEA, 0xE3)
T_OCHR = RGBColor(0xF8, 0xF3, 0xEA); H_OCHR = RGBColor(0xEF, 0xE2, 0xCC)
T_TERR = RGBColor(0xF8, 0xEF, 0xEC); H_TERR = RGBColor(0xEE, 0xDA, 0xD4)
T_GRAY = RGBColor(0xF3, 0xF5, 0xF7); H_GRAY = RGBColor(0xE3, 0xE7, 0xEC)

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(5.0)
slide = prs.slides.add_slide(prs.slide_layouts[6])


def add_pill(x, y, w, h, fc, ec, text, fs=11, bold=True):
    sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid(); sh.fill.fore_color.rgb = fc
    sh.line.color.rgb = ec; sh.line.width = Pt(1.1)
    tf = sh.text_frame; tf.word_wrap = True; tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = text; r.font.name = "Arial"; r.font.size = Pt(fs); r.font.bold = bold; r.font.color.rgb = BLACK


def add_card(x, y, w, h, fc, hfc, ec, title, lines):
    sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid(); sh.fill.fore_color.rgb = fc
    sh.line.color.rgb = ec; sh.line.width = Pt(1.0)
    hdr = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(0.42))
    hdr.fill.solid(); hdr.fill.fore_color.rgb = hfc
    hdr.line.color.rgb = ec; hdr.line.width = Pt(0.9)
    tfh = hdr.text_frame; tfh.vertical_anchor = MSO_ANCHOR.MIDDLE
    ph = tfh.paragraphs[0]; ph.alignment = PP_ALIGN.CENTER
    rh = ph.add_run(); rh.text = title; rh.font.name = "Arial"; rh.font.size = Pt(10.5); rh.font.bold = True; rh.font.color.rgb = BLACK

    tb = slide.shapes.add_textbox(Inches(x + 0.08), Inches(y + 0.48), Inches(w - 0.16), Inches(h - 0.54))
    tf = tb.text_frame; tf.word_wrap = True; tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    for idx, ln in enumerate(lines):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run(); r.text = ln; r.font.name = "Arial"; r.font.size = Pt(9.8); r.font.color.rgb = BLACK


add_pill(0.20, 0.18, 2.85, 0.44, H_NAVY, NAVY, "STAGE I: Ability Simplex")
add_pill(3.35, 0.18, 3.30, 0.44, H_TEAL, TEAL, "STAGE II: Exact SSA Accounting")
add_pill(6.95, 0.18, 2.95, 0.44, H_OCHR, OCHRE, "STAGE III: Exact GRT Transport")
add_pill(10.20, 0.18, 2.93, 0.44, H_TERR, TERRA, "STAGE IV: Multi-Tier Audit")

add_card(0.20, 0.80, 2.85, 1.85, T_NAVY, H_NAVY, NAVY, "O*NET Simplex Data",
         ["774 SOCs x 52 abilities (Delta_51)", "Waves: 24.3, 27.1, 30.3", "v_oa = sum s_doa / sum s_dob"])
add_card(0.20, 2.85, 2.85, 1.90, T_NAVY, H_NAVY, NAVY, "Three AI Regimes",
         ["1. Classic ML AIOE (2021)", "2. LLM-AIOE (2023 GenAI)", "3. IG-AIOE (2023 GenAI)"])

add_card(3.35, 0.80, 3.30, 1.25, T_GRAY, H_GRAY, SLATE, "2a. Scalar Reductionism",
         ["Z_o = (v_o^T alpha - mu_R) / sigma_R", "50-D null space cancels poles"])
add_card(3.35, 2.40, 3.30, 2.35, T_TEAL, H_TEAL, TEAL, "2b. Signed Capability Ledger",
         ["Exact Simplex Identity (Remark 1):", "C_oa = v_oa (alpha_a - mu_R) / sigma_R",
          "Z_o = P_o - N_o = sum_{g=1..10} C_o^(g)", "0 params | O(nK) | Hill N_o^eff"])

add_card(6.95, 0.80, 2.95, 1.90, T_OCHR, H_OCHR, OCHRE, "Exact Metric Geometry",
         ["Base-2 Jensen-Shannon d_JS", "Reduced-Bipartite W_1 LP (Prop. 1)", "<= 676 vars | 4.1 ms | 0 bias", "Geodesics: D^corr & D^nest"])
add_card(6.95, 2.90, 2.95, 1.85, T_OCHR, H_OCHR, OCHRE, "Chronological Yardstick",
         ["O*NET updates: 24.3 -> 27.1 / 30.3", "Near-score pairs > P90:", "LLM: 80.3% (d_JS) | 63.1% (W_1)"])

add_card(10.20, 0.80, 2.93, 1.20, T_TERR, H_TERR, TERRA, "Tier A: Cross-Vendor (3 AI)",
         ["Anthropic + MSFT + OpenAI", "Fair 2-Track Dual-CV (19 models)"])
add_card(10.20, 2.15, 2.93, 1.20, T_TERR, H_TERR, TERRA, "Tier B: ACS PUMS (4.22M)",
         ["Ex-ante O*NET 2020 ledger", "Auto. share & age-cohort check"])
add_card(10.20, 3.50, 2.93, 1.25, T_TERR, H_TERR, TERRA, "Tier C: Skill Turnover",
         ["Longitudinal O*NET stability", "N_o^eff sensitivity: 3.3x-19.5x"])

out_path = EDIT_DIR / "fig1_framework_architecture.pptx"
prs.save(str(out_path))
print(f"Saved clean native PPTX: {out_path}")

"""Render the Markdown sources to PDFs and assemble the demo document folders.

python data_synthesis/render_pdfs.py
"""
import re
import shutil
import subprocess
import sys
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data_synthesis" / "sources"
styles = getSampleStyleSheet()


def md_to_pdf(md: Path, pdf: Path):
    story = []
    for block in re.split(r"\n\s*\n", md.read_text(encoding="utf-8")):
        b = block.strip()
        if not b:
            continue
        if b.startswith("# "):
            story += [Paragraph(b[2:], styles["Title"]), Spacer(1, 6)]
        elif b.startswith("## "):
            story += [Spacer(1, 4), Paragraph(b[3:], styles["Heading2"])]
        else:
            story.append(Paragraph(b.replace("&", "&amp;").replace("\n", " "), styles["BodyText"]))
            story.append(Spacer(1, 4))
    pdf.parent.mkdir(parents=True, exist_ok=True)
    SimpleDocTemplate(str(pdf), pagesize=A4, leftMargin=2.2 * cm, rightMargin=2.2 * cm,
                      topMargin=2 * cm, bottomMargin=2 * cm, title=md.stem).build(story)


def main():
    # demo 1: HR policy (3 PDFs)
    hr = ROOT / "demos" / "hr_policy" / "docs"
    for md in sorted((SRC / "hr_policy").glob("*.md")):
        md_to_pdf(md, hr / f"{md.stem}.pdf")
    # regression variant: leave policy edition 5 (changed numbers), other docs unchanged
    v2 = ROOT / "demos" / "hr_policy" / "docs_v2"
    v2.mkdir(parents=True, exist_ok=True)
    for f in hr.glob("*.pdf"):
        if f.stem != "leave_policy":
            shutil.copy(f, v2 / f.name)
    text = (SRC / "hr_policy" / "leave_policy.md").read_text(encoding="utf-8")
    text = (text.replace("Version 4.1", "Version 5.0").replace("24 days of paid annual leave", "21 days of paid annual leave")
                .replace("accrues at 2 days", "accrues at 1.75 days").replace("maximum of 10 unused", "maximum of 8 unused")
                .replace("balance above 10 days", "balance above 8 days").replace("10 working days of paid paternity", "15 working days of paid paternity"))
    tmp = ROOT / "data_synthesis" / "sources" / "_leave_policy_v2.md"
    tmp.write_text(text, encoding="utf-8")
    md_to_pdf(tmp, v2 / "leave_policy.pdf")
    tmp.unlink()
    # demo 2: ship spares (CSV + 3 PDFs)
    sp = ROOT / "demos" / "ship_spares" / "docs"
    for md in sorted((SRC / "ship_spares").glob("*.md")):
        md_to_pdf(md, sp / f"{md.stem}.pdf")
    subprocess.check_call([sys.executable, str(ROOT / "data_synthesis" / "make_catalogue.py"), str(sp / "spares_catalogue.csv")])
    print("demo folders ready")


if __name__ == "__main__":
    main()

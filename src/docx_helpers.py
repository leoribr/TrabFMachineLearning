"""Funções auxiliares para montar o relatório .docx (figuras e tabelas numeradas)."""
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt, RGBColor


class Report:
    def __init__(self):
        self.doc = Document()
        st = self.doc.styles["Normal"]
        st.font.name = "Calibri"; st.font.size = Pt(10.5)
        st.paragraph_format.space_after = Pt(4)
        st.paragraph_format.line_spacing = 1.15
        for s in self.doc.sections:
            s.top_margin = s.bottom_margin = Cm(2.0)
            s.left_margin = s.right_margin = Cm(2.0)
        self.nfig = 0
        self.ntab = 0

    def h(self, text, level=1):
        p = self.doc.add_heading(text, level=level)
        for r in p.runs:
            r.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)
        return p

    def p(self, text, bold_prefix=None, align_justify=True):
        par = self.doc.add_paragraph()
        if bold_prefix:
            par.add_run(bold_prefix).bold = True
        # suporta **negrito** simples dentro do texto
        parts = text.split("**")
        for i, part in enumerate(parts):
            run = par.add_run(part)
            run.bold = i % 2 == 1
        if align_justify:
            par.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        return par

    def bullets(self, items):
        for it in items:
            par = self.doc.add_paragraph(style="List Bullet")
            parts = it.split("**")
            for i, part in enumerate(parts):
                par.add_run(part).bold = i % 2 == 1

    def fig(self, path, caption, width_cm=15.5):
        self.nfig += 1
        self.doc.add_picture(str(path), width=Cm(width_cm))
        self.doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        c = self.doc.add_paragraph()
        c.add_run(f"Figura {self.nfig}. ").bold = True
        c.add_run(caption).italic = True
        c.alignment = WD_ALIGN_PARAGRAPH.CENTER
        for r in c.runs:
            r.font.size = Pt(9)
        return self.nfig

    def table(self, df, caption, col_widths=None, font=8.5):
        self.ntab += 1
        c = self.doc.add_paragraph()
        c.add_run(f"Tabela {self.ntab}. ").bold = True
        c.add_run(caption).italic = True
        for r in c.runs:
            r.font.size = Pt(9)
        t = self.doc.add_table(rows=1, cols=len(df.columns))
        t.style = "Light Grid Accent 1"
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        for i, col in enumerate(df.columns):
            cell = t.rows[0].cells[i]
            cell.text = str(col)
        for _, row in df.iterrows():
            cells = t.add_row().cells
            for i, v in enumerate(row):
                cells[i].text = "" if v is None or (isinstance(v, float) and v != v) else str(v)
        for row in t.rows:
            for cell in row.cells:
                for par in cell.paragraphs:
                    for r in par.runs:
                        r.font.size = Pt(font)
        if col_widths:
            for row in t.rows:
                for w, cell in zip(col_widths, row.cells):
                    cell.width = Cm(w)
        self.doc.add_paragraph()
        return self.ntab

    def page_break(self):
        self.doc.add_page_break()

    def save(self, path):
        self.doc.save(str(path))


def fmt(x, d=4):
    """Formata número no padrão brasileiro (vírgula decimal)."""
    if x is None or (isinstance(x, float) and x != x):
        return "–"
    return f"{x:.{d}f}".replace(".", ",")


def pct(x, d=1):
    return f"{100 * x:.{d}f}%".replace(".", ",")

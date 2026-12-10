"""Convert ../report.md into sections/*.tex for the FIT-HCMUS LaTeX template.

Handles only the Markdown subset report.md uses: ## / ### headings, paragraphs,
nested bullet / numbered lists, pipe tables, images (optionally followed by an
italic "*Hình ...*" caption line), > blockquotes, ``` code blocks and inline
**bold**, *italic*, `code`. The references section and the internal appendix
are not converted (references live in references.bib).

Run from report_latex/:  python3 md2tex.py
"""
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SKIP_SECTIONS = ("Tài liệu tham khảo", "Phụ lục", "Mục lục")

TEX_SPECIAL = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
               "#": r"\#", "_": r"\_\allowbreak{}", "{": r"\{", "}": r"\}",
               "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}


def escape(text):
    return "".join(TEX_SPECIAL.get(ch, ch) for ch in text)


def code(text):
    # escape() already allows breaks after "_"; also allow them after "/" and "-" for long paths.
    return r"\texttt{" + escape(text).replace("/", r"/\allowbreak{}").replace("-", r"-\allowbreak{}") + "}"


def inline(text):
    # Swap code spans and URLs for placeholders so bold/italic may wrap around them.
    keep = []

    def stash(tex):
        keep.append(tex)
        return f"\x00{len(keep) - 1}\x00"

    text = re.sub(r"`([^`]+)`", lambda m: stash(code(m.group(1))), text)
    text = re.sub(r"https?://[^\s)]+",
                  lambda m: stash(r"\url{" + m.group(0).replace("%", r"\%").replace("#", r"\#") + "}"), text)
    text = escape(text.replace(r"\|", "|")).replace("∈", r"$\in$")
    text = re.sub(r'"([^"]+)"', "\u201c\\1\u201d", text)  # straight quotes -> curly pair
    text = re.sub(r"(?<!\w)([TF]\d{2})(?!\w)", r"\\protect\\hyperlink{\1}{\1}", text)  # mã EDA -> bảng ở Phụ lục A
    text = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", text)
    text = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"\\textit{\1}", text)
    return re.sub("\x00(\\d+)\x00", lambda m: keep[int(m.group(1))], text)


def split_row(line):
    line = line.strip().strip("|")
    cells, cur, i = [], "", 0
    while i < len(line):
        if line[i] == "\\" and i + 1 < len(line) and line[i + 1] == "|":
            cur += r"\|"
            i += 2
            continue
        if line[i] == "|":
            cells.append(cur.strip())
            cur = ""
        else:
            cur += line[i]
        i += 1
    cells.append(cur.strip())
    return cells


def table(lines, caption):
    header = split_row(lines[0])
    aligns = ["r" if c.strip().endswith(":") else "l" for c in split_row(lines[1])]
    rows = [split_row(l) for l in lines[2:]]
    lengths = [max(len(re.sub(r"[`*]", "", r[i])) for r in [header] + rows) for i in range(len(header))]
    wide = sum(lengths) > 70
    code_col = [all(re.fullmatch(r"`[^`]+`", r[i]) for r in rows) for i in range(len(header))]
    spec = []
    for i, a in enumerate(aligns):
        if a == "r":
            if wide and lengths[i] > 14:  # cell dài: để trái, giới hạn bề rộng cột
                spec.append(r">{\raggedright\arraybackslash}p{%.2fcm}" % min(lengths[i] * 0.2 + 0.4, 3.4))
            else:
                spec.append(r">{\raggedleft\arraybackslash}p{%.2fcm}" % (max(lengths[i], len(header[i])) * 0.2 + 0.4)
                            if wide else "r")
        elif wide and lengths[i] > 18 and not code_col[i]:
            spec.append(r">{\raggedright\arraybackslash}X")
        else:
            spec.append("l")
    if wide and "X" not in "".join(spec):
        j = max((i for i in range(len(spec)) if not code_col[i]), key=lambda i: lengths[i])
        spec[j] = r">{\raggedright\arraybackslash}X"
    xs = [i for i, c in enumerate(spec) if c.endswith("X")]
    if len(xs) > 1:  # share the free width in proportion to content length (capped)
        w = {i: min(max(lengths[i], len(header[i])), 40) for i in xs}
        for i in xs:
            spec[i] = r">{\hsize=%.2f\hsize\raggedright\arraybackslash}X" % (w[i] * len(xs) / sum(w.values()))
    head = " & ".join(r"\textbf{" + inline(h) + "}" for h in header) + r" \\"
    # "\\*" forbids a page break after that row, so a split table keeps >= 2 rows on each side.
    body = [" & ".join(inline(c) for c in r) + (r" \\*" if wide and len(rows) > 3 and k in (0, len(rows) - 2) else r" \\")
            for k, r in enumerate(rows)]
    if wide and max(len(re.sub(r"[`*]", "", c)) for r in rows for c in r) > 30:
        # bảng nhiều chữ: kẻ mảnh giữa các dòng cho dễ đọc
        body = [b + (r" \midrule[0.3pt]" if k < len(body) - 1 else "") for k, b in enumerate(body)]
    if wide:  # xltabular lets long tables break across pages instead of leaving a blank gap
        out = [r"\Needspace{8\baselineskip}", r"{\small", r"\begin{xltabular}{\linewidth}{%s}" % " ".join(spec)]
        if caption:
            out.append(r"\caption{" + inline(caption) + r"}\\")
        out += [r"\toprule", head, r"\midrule", r"\endfirsthead", r"\toprule", head, r"\midrule", r"\endhead"]
        out += body + [r"\bottomrule", r"\end{xltabular}", "}"]
        return "\n".join(out)
    out = [r"\begin{table}[H]", r"\centering", r"\small"]
    if caption:
        out.append(r"\caption{" + inline(caption) + "}")
    out += [r"\begin{tabular}{%s}" % " ".join(spec), r"\toprule", head, r"\midrule"]
    out += body + [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(out)


def figure(path, caption):
    if not (ROOT / path).is_file():
        raise FileNotFoundError(path)
    src = "../" + path  # relative to report_latex/, so the folder stays portable
    app = "docs/images/app" in path
    width, height = (r"0.95\linewidth", "0.32") if app else (r"0.78\linewidth", "0.36")
    if "F06_numerical_histograms" in path:  # ảnh nhiều biểu đồ nhỏ: phóng to hết bề ngang
        width, height = r"\linewidth", "0.5"
    return "\n".join([r"\begin{figure}[H]", r"\centering",
                      r"\includegraphics[width=%s,height=%s\textheight,keepaspectratio]{%s}" % (width, height, src),
                      r"\caption{" + inline(caption) + "}", r"\end{figure}"])


def list_block(items):
    """items: (indent, kind, text) with kind 'ul', 'ol', or 'para' (continuation of the item at indent)."""
    out, stack = [], []
    for indent, kind, text in items:
        while stack and indent < stack[-1][0]:
            out.append(r"\end{%s}" % stack.pop()[1])
        if kind == "para":
            out.append(r"\par " + inline(text))
            continue
        if not stack or indent > stack[-1][0]:
            env = "enumerate" if kind == "ol" else "itemize"
            out.append(r"\begin{%s}" % env)
            stack.append((indent, env))
        out.append(r"\item " + inline(text))
    while stack:
        out.append(r"\end{%s}" % stack.pop()[1])
    return "\n".join(out)


LIST_RE = re.compile(r"^(\s*)([-*]|\d+\.)\s+(.*)$")


def convert(lines, section_title):
    out, i, pending_caption, last_heading, lead_label = [], 0, None, None, None
    current_title, used = section_title, set()
    while i < len(lines):
        line = lines[i]
        s = line.strip()
        if not s or s == "---":
            i += 1
            continue
        if s.startswith("**Nhóm đặc trưng từng mô hình dùng**"):  # bỏ khỏi PDF (vẫn còn trong report.md)
            i += 1
            while i < len(lines) and (not lines[i].strip() or lines[i].strip().startswith("|")):
                i += 1
            continue
        if s.startswith("### "):
            title = re.sub(r"^\d+(\.\d+)*\s+", "", s[4:])
            out.append(r"\subsection{" + inline(title) + "}")
            last_heading, current_title, i = title, title, i + 1
            continue
        if s.startswith("```"):
            j = i + 1
            while not lines[j].strip().startswith("```"):
                j += 1
            lang = s[3:].strip()
            out.append(r"\begin{lstlisting}[numbers=none%s]" % (",language=bash" if lang == "bash" else ""))
            out += lines[i + 1:j]
            out.append(r"\end{lstlisting}")
            i = j + 1
            continue
        if s.startswith(">"):
            body = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                body.append(lines[i].strip()[1:].strip())
                i += 1
            text = " ".join(body)
            m = re.match(r"\*\*(.+?):\*\*\s*(.*)", text)
            title, text = (m.group(1), m.group(2)) if m else ("Ghi chú", text)
            out.append(r"\begin{calloutnote}[%s]" % inline(title) + "\n" + inline(text) + "\n" + r"\end{calloutnote}")
            continue
        if s.startswith("!["):
            while i < len(lines) and lines[i].strip().startswith("!["):
                m = re.match(r"!\[(.*?)\]\((.*?)\)", lines[i].strip())
                alt, path = m.groups()
                i += 1
                k = i
                while k < len(lines) and not lines[k].strip():
                    k += 1
                cap = alt
                if k < len(lines) and re.match(r"^\*Hình [\d.]+\.\s", lines[k].strip()):
                    cap = re.sub(r"^\*Hình [\d.]+\.\s*(.*)\*$", r"\1", lines[k].strip())
                    i = k + 1
                out.append(figure(path, cap))
            continue
        if s.startswith("|"):
            j = i
            while j < len(lines) and lines[j].strip().startswith("|"):
                j += 1
            # Only a bold title paragraph directly above the table counts as its caption.
            title_above = pending_caption and pending_caption[0] == len(out) - 1
            cap = pending_caption[1] if title_above else (
                last_heading if out and out[-1].startswith(r"\subsection") else None)
            if title_above:
                out.pop()
            elif not cap and lead_label and lead_label[0] == len(out) - 1:
                cap = lead_label[1]  # paragraph stays; its bold label names the table
            if not cap and current_title not in used:
                cap = current_title  # fallback: name of the enclosing (sub)section
            used.add(cap)
            tex = table(lines[i:j], cap)
            need = r"\Needspace{8\baselineskip}" + "\n"
            if tex.startswith(need) and out and out[-1].startswith(r"\subsection"):
                # move the space check before the heading so the heading never sits alone at a page bottom
                out.insert(len(out) - 1, need.strip())
                tex = tex[len(need):]
            out.append(tex)
            pending_caption, i = None, j
            continue
        if LIST_RE.match(line):
            items = []  # (indent, kind, text); content column = indent + len(marker) + 1
            while i < len(lines):
                m = LIST_RE.match(lines[i])
                if m:
                    items.append((len(m.group(1)), "ol" if m.group(2)[0].isdigit() else "ul", m.group(3)))
                    i += 1
                    continue
                if lines[i].strip():
                    if lines[i].startswith("  ") and items:  # dòng thụt vào ngay dưới mục: câu tiếp theo của mục đó
                        items[-1] = (*items[-1][:2], items[-1][2] + " " + lines[i].strip())
                        i += 1
                        continue
                    break
                k = i
                while k < len(lines) and not lines[k].strip():
                    k += 1
                if k == len(lines):
                    break
                nxt = lines[k]
                cont = len(nxt) - len(nxt.lstrip())
                if LIST_RE.match(nxt) and (cont > 0 or LIST_RE.match(nxt).group(2)[0].isdigit() == (items[0][1] == "ol")):
                    i = k
                    continue
                if cont >= 2 and not LIST_RE.match(nxt):
                    # Attach to the deepest item whose content column is <= this indent.
                    owner = max((it[0] for it in items if it[1] != "para" and it[0] + 2 <= cont), default=0)
                    items.append((owner, "para", nxt.strip()))
                    i = k + 1
                    continue
                break
            out.append(list_block(items))
            continue
        # paragraph
        para = [s]
        i += 1
        while i < len(lines) and lines[i].strip() and not re.match(r"^(#|\||!\[|>|```|---)", lines[i].strip()) \
                and not LIST_RE.match(lines[i]):
            para.append(lines[i].strip())
            i += 1
        text = " ".join(para)
        out.append(inline(text))
        # A bold-only line ending with ':' right before a table becomes its caption.
        m = re.fullmatch(r"\*\*(.+?):?\*\*:?", text)
        pending_caption = (len(out) - 1, m.group(1).rstrip(":")) if m else None
        lead = re.match(r"\*\*(.+?):\*\*.*:$", text)  # "**Label:** ... :" right before a table
        if lead:
            lead_label = (len(out) - 1, lead.group(1))
        last_heading = None
    text = "\n\n".join(out) + "\n"
    # nhãn đậm kết thúc bằng ":" ngay trước danh sách: không để đứng một mình cuối trang
    return re.sub(r"\n\n(\\textbf\{[^\n]*:\})\n\n(\\begin\{(?:itemize|enumerate)\})",
                  r"\n\n\\Needspace{4\\baselineskip}\n\1\n\n\2", text)


def main():
    text = (ROOT / "report.md").read_text(encoding="utf-8")
    chunks = re.split(r"^## ", text, flags=re.M)
    (HERE / "sections").mkdir(exist_ok=True)
    for old in (HERE / "sections").glob("*.tex"):
        old.unlink()
    names = []
    for chunk in chunks[1:]:
        heading, _, body = chunk.partition("\n")
        title = re.sub(r"^\d+\.\s*", "", heading.strip())
        if title.startswith(SKIP_SECTIONS):
            continue
        name = f"{len(names) + 1:02d}"
        tex = r"\section{" + inline(title) + "}\n\n" + convert(body.splitlines(), title)
        (HERE / "sections" / f"{name}.tex").write_text(tex, encoding="utf-8")
        names.append(name)
    print("sections:", names)


if __name__ == "__main__":
    main()

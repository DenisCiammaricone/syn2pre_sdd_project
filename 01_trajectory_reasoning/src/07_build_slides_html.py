"""Convert Progetti/esame/Slides_SDD_Syn2Pre.md into a self-contained, offline-ready
16:9 HTML presentation (Progetti/esame/Slides_SDD_Syn2Pre.html) with keyboard navigation,
fullscreen mode, speaker notes toggle (N), and clean PDF print styling.
"""
import html
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MD_PATH = BASE_DIR / "Slides_SDD_Syn2Pre.md"
HTML_PATH = BASE_DIR / "Slides_SDD_Syn2Pre.html"


def md_inline(s: str) -> str:
    s = html.escape(s)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", s)
    repls = [
        (r"\$\\text\{ADE\}_1/\\text\{FDE\}_1\$", "ADE<sub>1</sub>/FDE<sub>1</sub>"),
        (r"\$\\text\{minADE\}_\{20\}/\\text\{minFDE\}_\{20\}\$", "minADE<sub>20</sub>/minFDE<sub>20</sub>"),
        (r"\$\\text\{ADE\}_1\$", "ADE<sub>1</sub>"),
        (r"\$\\text\{minADE\}_\{20\}\$", "minADE<sub>20</sub>"),
        (r"\$8 \\to 12\$", "8 → 12"),
        (r"\$\\to\$", "→"),
        (r"\$\\implies\$", "⇒"),
        (r"\$\\downarrow\$", "↓"),
        (r"\$\\ge 8\.0\\text\{ s\}\$", "≥ 8.0 s"),
        (r"\$\\Delta t = 0\.4\\text\{ s\}\$", "Δt = 0.4 s"),
        (r"\$\\Delta\\theta\$", "Δθ"),
        (r"\$\\Delta\$", "Δ"),
        (r"\$R\^\+\$", "R<sup>+</sup>"),
        (r"\$R\^-\$", "R<sup>−</sup>"),
        (r"\$d_\+ = 11\$", "d<sub>+</sub> = 11"),
        (r"\$d_- = 116\$", "d<sub>−</sub> = 116"),
        (r"\$w_i\$", "w<sub>i</sub>"),
        (r"\$m_i\$", "m<sub>i</sub>"),
        (r"\$t_7\$", "t<sub>7</sub>"),
        (r"\$t=0\$", "t = 0"),
        (r"\$p_0\$", "p<sub>0</sub>"),
        (r"\$\\theta_0\$", "θ<sub>0</sub>"),
        (r"\$v_t\$", "v<sub>t</sub>"),
        (r"\$w_\{\\text\{bb\}\}=0\.35\$", "w<sub>bb</sub> = 0.35"),
        (r"\$T_0\^\* = 1\.0\$", "T<sub>0</sub>* = 1.0"),
        (r"\$T_\{\\text\{eff\}\} = T_0 \\cdot \|M\|/d\$", "T<sub>eff</sub> = T<sub>0</sub> · |M|/d"),
        (r"\$T\$", "T"),
        (r"\$N_\{\\text\{val\}\} = 3\.272\$", "N<sub>val</sub> = 3.272"),
        (r"\$N=500\$", "N = 500"),
        (r"\$N=16\.019\$", "N = 16.019"),
        (r"\$N=16\\text\{k\}\$", "N = 16k"),
        (r"\$N=57\$", "N = 57"),
        (r"\$N=217\$", "N = 217"),
        (r"\$N\$", "N"),
        (r"\$M\$", "M"),
        (r"\$K=1\$", "K = 1"),
        (r"\$K=20\$", "K = 20"),
        (r"\$C\^0\$", "C<sup>0</sup>"),
        (r"\$O\(N \\cdot d\)\$", "O(N · d)"),
        (r"\$2\.27 \\times 10\^\{-13\}\\text\{ px\}\$", "2.27 × 10<sup>−13</sup> px"),
        (r"\$4\.44 \\times 10\^\{-16\}\$", "4.44 × 10<sup>−16</sup>"),
        (r"\$2\.5 \\times 10\^\{-151\}\$", "2.5 × 10<sup>−151</sup>"),
        (r"\$2\.2 \\times 10\^\{-234\}\$", "2.2 × 10<sup>−234</sup>"),
        (r"\$1\.9 \\times 10\^\{-254\}\$", "1.9 × 10<sup>−254</sup>"),
        (r"\$1\.2 \\times 10\^\{-56\}\$", "1.2 × 10<sup>−56</sup>"),
        (r"\$p &lt; 10\^\{-253\}\$", "p &lt; 10<sup>−253</sup>"),
        (r"\$&lt; 10\^\{-119\}\$", "&lt; 10<sup>−119</sup>"),
        (r"\$&lt; 10\^\{-200\}\$", "&lt; 10<sup>−200</sup>"),
        (r"\$\\le 7\.1 \\times 10\^\{-50\}\$", "≤ 7.1 × 10<sup>−50</sup>"),
        (r"\$0\.0413\$", "0.0413"),
        (r"\$t\$", "t"),
        (r"\$L\$", "L"),
        (r"\$D\$", "D"),
        (r"\$R = D/L\$", "R = D/L"),
        (r"\$L&lt;25\\text\{ px\}, D&lt;20\\text\{ px\}\$", "L &lt; 25 px, D &lt; 20 px"),
        (r"\$\|\\Delta\\theta\|\\ge 120\^\\circ\$", "|Δθ| ≥ 120°"),
        (r"\$R&lt;0\.45\$", "R &lt; 0.45"),
        (r"\$\\Delta\\theta\\le -25\^\\circ\$", "Δθ ≤ −25°"),
        (r"\$\\Delta\\theta\\ge \+25\^\\circ\$", "Δθ ≥ +25°"),
        (r"\$\\Delta p_\{1\.\.19\}\$", "Δp<sub>1..19</sub>"),
        (r"\$\\Delta p_t\$", "Δp<sub>t</sub>"),
        (r"\$v_\{1\.\.19\}\$", "v<sub>1..19</sub>"),
        (r"\$\(w, h\)_\{0\.\.19\}\$", "(w, h)<sub>0..19</sub>"),
        (r"\$\(w_t, h_t\)\$", "(w<sub>t</sub>, h<sub>t</sub>)"),
    ]
    for pat, rep in repls:
        s = re.sub(pat, rep, s)
    return s.replace("$", "")


def render_slide(raw: str, idx: int) -> str:
    notes = re.findall(r"<!--(.*?)-->", raw, flags=re.S)
    note_txt = "\n".join(n.strip() for n in notes if not n.strip().startswith("Guida ai tempi"))
    body = re.sub(r"<!--.*?-->", "", raw, flags=re.S).strip()

    lines = body.splitlines()
    out = []
    i = 0
    in_ul = False
    in_ol = False

    def close_lists():
        nonlocal in_ul, in_ol
        if in_ul:
            out.append("</ul>")
            in_ul = False
        if in_ol:
            out.append("</ol>")
            in_ol = False

    while i < len(lines):
        ln = lines[i].rstrip()
        if not ln.strip():
            close_lists()
            i += 1
            continue
        m_img = re.match(r"!\[[^\]]*\]\(([^)]+)\)", ln.strip())
        if m_img:
            close_lists()
            out.append(f'<div class="fig-wrap"><img src="{m_img.group(1)}" alt="figure"></div>')
            i += 1
            continue
        if ln.strip().startswith("|") and i + 1 < len(lines) and "---" in lines[i + 1]:
            close_lists()
            headers = [c.strip() for c in ln.strip().strip("|").split("|")]
            i += 2
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            out.append(
                "<table><thead><tr>"
                + "".join(f"<th>{md_inline(h)}</th>" for h in headers)
                + "</tr></thead><tbody>"
            )
            for r in rows:
                out.append("<tr>" + "".join(f"<td>{md_inline(c)}</td>" for c in r) + "</tr>")
            out.append("</tbody></table>")
            continue
        if ln.startswith("# "):
            close_lists(); out.append(f"<h1>{md_inline(ln[2:])}</h1>"); i += 1; continue
        if ln.startswith("## "):
            close_lists(); out.append(f"<h2>{md_inline(ln[3:])}</h2>"); i += 1; continue
        if ln.startswith("### "):
            close_lists(); out.append(f"<h3>{md_inline(ln[4:])}</h3>"); i += 1; continue
        if ln.startswith("> "):
            close_lists(); out.append(f"<blockquote>{md_inline(ln[2:])}</blockquote>"); i += 1; continue
        if re.match(r"^\s*-\s+", ln):
            if in_ol:
                out.append("</ol>"); in_ol = False
            if not in_ul:
                out.append("<ul>"); in_ul = True
            out.append(f"<li>{md_inline(re.sub(r'^\s*-\s+', '', ln))}</li>")
            i += 1; continue
        if re.match(r"^\s*\d+\.\s+", ln):
            if in_ul:
                out.append("</ul>"); in_ul = False
            if not in_ol:
                out.append("<ol>"); in_ol = True
            out.append(f"<li>{md_inline(re.sub(r'^\s*\d+\.\s+', '', ln))}</li>")
            i += 1; continue
        close_lists()
        out.append(f"<p>{md_inline(ln)}</p>")
        i += 1

    close_lists()
    cls = "slide title-slide" if idx == 0 else "slide"
    note_html = f'<div class="notes"><strong>Note relatore:</strong> {html.escape(note_txt)}</div>' if note_txt else ""
    return f'<section class="{cls}" data-idx="{idx}"><div class="slide-inner">{"".join(out)}</div>{note_html}</section>'


def main():
    text = MD_PATH.read_text(encoding="utf-8")
    text = re.sub(r"^---\n.*?\n---\n", "", text, count=1, flags=re.S)
    raw_slides = [s.strip() for s in re.split(r"\n---\n", text) if s.strip()]
    slides_html = "\n".join(render_slide(s, idx) for idx, s in enumerate(raw_slides))

    doc = f"""<!DOCTYPE html>
<html lang="it">
<head>
<meta charset="utf-8">
<title>SDD Trajectory Recognition &amp; Completion — Syn²Pre</title>
<style>
  :root {{
    --bg: #0f172a; --card: #ffffff; --ink: #0f172a; --muted: #475569;
    --accent: #2563eb; --accent2: #059669; --border: #e2e8f0;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; background: var(--bg); color: var(--ink);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    overflow: hidden;
  }}
  .deck {{ width: 100vw; height: 100vh; display: flex; align-items: center; justify-content: center; }}
  .slide {{
    display: none; width: min(96vw, 1340px); height: min(92vh, 780px);
    background: var(--card); border-radius: 14px; box-shadow: 0 24px 60px rgba(0,0,0,0.45);
    padding: 28px 42px 40px; position: relative; flex-direction: column; overflow: hidden;
  }}
  .slide.active {{ display: flex; }}
  .slide-inner {{ flex: 1; display: flex; flex-direction: column; justify-content: flex-start; overflow: hidden; }}
  .title-slide {{
    background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 60%, #1d4ed8 100%);
    color: #f8fafc; justify-content: center;
  }}
  .title-slide .slide-inner {{ justify-content: center; }}
  .title-slide h1 {{ font-size: 2.3rem; line-height: 1.18; margin: 0 0 14px; color: #fff; }}
  .title-slide h2 {{ font-size: 1.3rem; font-weight: 500; color: #bfdbfe; border: none; padding: 0; margin: 0 0 26px; }}
  .title-slide p {{ color: #e2e8f0; font-size: 1.02rem; margin: 6px 0; }}
  .title-slide code {{ background: rgba(255,255,255,0.16); color: #fff; }}
  h2 {{
    font-size: 1.5rem; color: #0f172a; margin: 0 0 10px; padding-bottom: 6px;
    border-bottom: 3px solid var(--accent); letter-spacing: -0.01em;
  }}
  h3 {{ font-size: 1.02rem; color: var(--accent); margin: 9px 0 5px; }}
  p {{ margin: 4px 0; font-size: 0.92rem; line-height: 1.36; }}
  ul, ol {{ margin: 4px 0 7px 20px; padding: 0; font-size: 0.89rem; line-height: 1.36; }}
  li {{ margin-bottom: 4px; }}
  code {{
    background: #f1f5f9; color: #0f172a; padding: 1px 5px; border-radius: 4px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.86em;
  }}
  blockquote {{
    margin: 7px 0; padding: 7px 14px; background: #eff6ff; border-left: 4px solid var(--accent);
    border-radius: 4px; font-size: 0.86rem; color: #1e3a8a;
  }}
  table {{ width: 100%; border-collapse: collapse; margin: 7px 0; font-size: 0.77rem; }}
  th, td {{ border: 1px solid var(--border); padding: 4px 7px; text-align: left; }}
  th {{ background: #f8fafc; font-weight: 700; color: #1e293b; }}
  tr:nth-child(even) td {{ background: #fbfdff; }}
  .fig-wrap {{
    flex: 1; min-height: 0; display: flex; align-items: center; justify-content: center; margin-top: 6px;
  }}
  .fig-wrap img {{ max-width: 100%; max-height: 100%; object-fit: contain; border-radius: 6px; }}
  .notes {{
    display: none; position: absolute; left: 0; right: 0; bottom: 0;
    background: rgba(15, 23, 42, 0.94); color: #e2e8f0; padding: 10px 20px;
    font-size: 0.82rem; line-height: 1.35; border-top: 2px solid var(--accent);
  }}
  body.show-notes .notes {{ display: block; }}
  .hud {{
    position: fixed; bottom: 10px; right: 20px; color: #cbd5e1; font-size: 0.82rem;
    display: flex; gap: 12px; align-items: center; z-index: 20;
    background: rgba(15,23,42,0.75); padding: 5px 12px; border-radius: 999px;
  }}
  .hud button {{
    background: transparent; color: #e2e8f0; border: 1px solid #475569; border-radius: 6px;
    padding: 2px 8px; cursor: pointer; font-size: 0.78rem;
  }}
  .hud button:hover {{ background: #1e293b; }}
  .progress {{
    position: fixed; top: 0; left: 0; height: 4px; background: #3b82f6;
    transition: width 0.2s ease; z-index: 30;
  }}
  @media print {{
    body {{ background: #fff; overflow: visible; }}
    .deck {{ display: block; height: auto; }}
    .slide {{ display: flex !important; width: 100%; height: 100vh; box-shadow: none; border-radius: 0; page-break-after: always; }}
    .hud, .progress, .notes {{ display: none !important; }}
  }}
</style>
</head>
<body>
<div class="progress" id="prog"></div>
<div class="deck">{slides_html}</div>
<div class="hud">
  <button onclick="go(-1)">← Prec</button>
  <span id="counter">1 / {len(raw_slides)}</span>
  <button onclick="go(1)">Succ →</button>
  <button onclick="document.body.classList.toggle('show-notes')">Note (N)</button>
  <button onclick="toggleFS()">Fullscreen (F)</button>
</div>
<script>
  const slides = Array.from(document.querySelectorAll(".slide"));
  let cur = 0;
  function show(i) {{
    cur = Math.max(0, Math.min(slides.length - 1, i));
    slides.forEach((s, k) => s.classList.toggle("active", k === cur));
    document.getElementById("counter").textContent = (cur + 1) + " / " + slides.length;
    document.getElementById("prog").style.width = ((cur + 1) / slides.length * 100) + "%";
  }}
  function go(d) {{ show(cur + d); }}
  function toggleFS() {{
    if (!document.fullscreenElement) document.documentElement.requestFullscreen();
    else document.exitFullscreen();
  }}
  document.addEventListener("keydown", e => {{
    if (["ArrowRight", "PageDown", " "].includes(e.key)) {{ e.preventDefault(); go(1); }}
    if (["ArrowLeft", "PageUp"].includes(e.key)) {{ e.preventDefault(); go(-1); }}
    if (e.key.toLowerCase() === "n") document.body.classList.toggle("show-notes");
    if (e.key.toLowerCase() === "f") toggleFS();
    if (e.key === "Home") show(0);
    if (e.key === "End") show(slides.length - 1);
  }});
  show(0);
</script>
</body>
</html>
"""
    HTML_PATH.write_text(doc, encoding="utf-8")
    print(f"Generated {HTML_PATH} with {len(raw_slides)} slides.")


if __name__ == "__main__":
    main()

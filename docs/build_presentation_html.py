"""Build a polished, self-contained 16:9 HTML presentation from PRESENTAZIONE_4_5_MIN.md.

Features:
- Modern academic-editorial visual design (high contrast, crisp typography, KPI highlights)
- Keyboard navigation (Left/Right/Space/Home/End), mouse click controls, progress bar
- Speaker notes drawer (press N) with per-slide timing cues
- Built-in 4:30 rehearsal countdown timer (press T to start/pause, R to reset)
- Fullscreen toggle (press F) and clean 16:9 print-to-PDF layout (Ctrl+P)
"""
from __future__ import annotations

import argparse
import html
import re
from pathlib import Path

DOCS_DIR = Path(__file__).resolve().parent
MD_PATH = DOCS_DIR / "PRESENTAZIONE_4_5_MIN.md"
HTML_PATH = DOCS_DIR / "PRESENTAZIONE_4_5_MIN.html"


def md_inline(text: str) -> str:
    s = html.escape(text)
    # Protect inline code spans first so asterisks inside `...` are never parsed as emphasis
    code_spans: list[str] = []

    def _stash_code(m: re.Match) -> str:
        code_spans.append(f"<code>{m.group(1)}</code>")
        return f"\x00CODE{len(code_spans) - 1}\x00"

    s = re.sub(r"`([^`]+)`", _stash_code, s)
    # Parse ***bold+italic*** first, then **bold** (allowing nested *italic*), then *italic*
    s = re.sub(r"\*\*\*(.+?)\*\*\*", r"<strong><em>\1</em></strong>", s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"(?<!\*)\*(?!\s)(.+?)(?<!\s)\*(?!\*)", r"<em>\1</em>", s)
    # Restore code spans
    for i, c in enumerate(code_spans):
        s = s.replace(f"\x00CODE{i}\x00", c)
    s = s.replace("$m_i$", "<em>m</em><sub>i</sub>")
    s = s.replace("$T$", "<em>T</em>")
    return s


def render_slide_body(raw: str, idx: int) -> tuple[str, str, str]:
    notes = re.findall(r"<!--(.*?)-->", raw, flags=re.S)
    note_txt = "\n".join(
        n.strip() for n in notes if not n.strip().startswith("Guida ai tempi")
    )
    time_match = re.search(r"\[(\d+:\d+)\]", note_txt)
    slide_time = time_match.group(1) if time_match else ""

    body = re.sub(r"<!--.*?-->", "", raw, flags=re.S).strip()
    lines = body.splitlines()

    text_blocks: list[str] = []
    fig_blocks: list[str] = []
    header_blocks: list[str] = []

    i = 0
    list_stack: list[tuple[str, int]] = []  # (tag, indent)

    def close_lists_to(min_indent: int = -1) -> None:
        while list_stack and list_stack[-1][1] >= min_indent:
            tag, _ = list_stack.pop()
            text_blocks.append(f"</{tag}>")

    def open_or_switch_list(tag: str, indent: int) -> None:
        if not list_stack or indent > list_stack[-1][1]:
            text_blocks.append(f"<{tag}>")
            list_stack.append((tag, indent))
            return
        while list_stack and indent < list_stack[-1][1]:
            t, _ = list_stack.pop()
            text_blocks.append(f"</{t}>")
        if not list_stack or list_stack[-1][0] != tag:
            if list_stack:
                t, _ = list_stack.pop()
                text_blocks.append(f"</{t}>")
            text_blocks.append(f"<{tag}>")
            list_stack.append((tag, indent))

    def close_lists() -> None:
        close_lists_to(-1)

    while i < len(lines):
        ln = lines[i].rstrip()
        if not ln.strip():
            close_lists()
            i += 1
            continue

        m_img = re.match(r"!\[[^\]]*\]\(([^)]+)\)", ln.strip())
        if m_img:
            close_lists()
            fig_blocks.append(
                f'<div class="fig-card"><img src="{html.escape(m_img.group(1))}" alt="Figure"></div>'
            )
            i += 1
            continue

        if ln.startswith("# "):
            close_lists()
            header_blocks.append(f"<h1>{md_inline(ln[2:].strip())}</h1>")
            i += 1
            continue
        if ln.startswith("## "):
            close_lists()
            header_blocks.append(f"<h2>{md_inline(ln[3:].strip())}</h2>")
            i += 1
            continue
        if ln.startswith("### "):
            close_lists()
            text_blocks.append(f"<h3>{md_inline(ln[4:].strip())}</h3>")
            i += 1
            continue

        if ln.startswith("> "):
            close_lists()
            text_blocks.append(
                f'<div class="callout">{md_inline(ln[2:].strip())}</div>'
            )
            i += 1
            continue

        if ln.startswith("|"):
            close_lists()
            tbl = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                tbl.append(lines[i].strip())
                i += 1
            if len(tbl) >= 2:
                headers = [c.strip() for c in tbl[0].strip("|").split("|")]
                rows = [
                    [c.strip() for c in r.strip("|").split("|")]
                    for r in tbl[2:]
                    if r.strip()
                ]
                parts = ['<div class="table-wrap"><table><thead><tr>']
                for h in headers:
                    parts.append(f"<th>{md_inline(h)}</th>")
                parts.append("</tr></thead><tbody>")
                for row in rows:
                    parts.append("<tr>")
                    for cell in row:
                        parts.append(f"<td>{md_inline(cell)}</td>")
                    parts.append("</tr>")
                parts.append("</tbody></table></div>")
                text_blocks.append("".join(parts))
            continue

        m_ul = re.match(r"^(\s*)[-*]\s+(.*)$", ln)
        if m_ul:
            indent = len(m_ul.group(1).replace("\t", "  "))
            open_or_switch_list("ul", indent)
            text_blocks.append(f"<li>{md_inline(m_ul.group(2).strip())}</li>")
            i += 1
            continue

        m_ol = re.match(r"^(\s*)\d+\.\s+(.*)$", ln)
        if m_ol:
            indent = len(m_ol.group(1).replace("\t", "  "))
            open_or_switch_list("ol", indent)
            text_blocks.append(f"<li>{md_inline(m_ol.group(2).strip())}</li>")
            i += 1
            continue

        close_lists()
        text_blocks.append(f"<p>{md_inline(ln.strip())}</p>")
        i += 1

    close_lists()

    if idx == 0:
        inner = (
            '<div class="cover-badge">PROGETTO UNIFICATO · STANFORD DRONE DATASET · PITCH 4–5 MIN</div>'
            + "".join(header_blocks)
            + '<div class="cover-body">'
            + "".join(text_blocks)
            + "</div>"
        )
        return inner, note_txt, slide_time

    if fig_blocks:
        # All our scientific figures are wide/landscape (often 2-3 panels side by side).
        # Stacking text/table neatly on top + full-width figure below keeps both crisp & legible!
        has_table = any('<div class="table-wrap">' in b for b in text_blocks)
        layout_cls = "stack-with-fig has-table" if has_table else "stack-with-fig"
        inner = (
            '<div class="slide-head">'
            + "".join(header_blocks)
            + "</div>"
            + f'<div class="{layout_cls}">'
            + '<div class="text-top">'
            + "".join(text_blocks)
            + "</div>"
            + '<div class="fig-bottom">'
            + "".join(fig_blocks)
            + "</div>"
            + "</div>"
        )
    else:
        inner = (
            '<div class="slide-head">'
            + "".join(header_blocks)
            + "</div>"
            + '<div class="single-col">'
            + "".join(text_blocks)
            + "</div>"
        )

    return inner, note_txt, slide_time


def build_html(
    md_path: Path = MD_PATH,
    html_path: Path = HTML_PATH,
    title: str = "Syn²Pre su SDD — Presentazione 4–5 Minuti",
    badge_text: str = "PROGETTO UNIFICATO · STANFORD DRONE DATASET · PITCH 4–5 MIN",
    minutes: float = 4.5,
) -> None:
    md_text = md_path.read_text(encoding="utf-8")
    total_sec = int(round(minutes * 60))
    timer_mm = f"{total_sec // 60:02d}:{total_sec % 60:02d}"
    warn_sec = max(30, int(total_sec * 0.16))
    # Strip YAML frontmatter
    md_body = re.sub(r"^---\s*\n.*?\n---\s*\n", "", md_text, count=1, flags=re.S)
    raw_slides = [s.strip() for s in re.split(r"\n---\s*\n", md_body) if s.strip()]

    slide_sections: list[str] = []
    notes_list: list[str] = []

    for idx, raw in enumerate(raw_slides):
        inner, note_txt, slide_time = render_slide_body(raw, idx)
        if idx == 0:
            inner = inner.replace(
                "PROGETTO UNIFICATO · STANFORD DRONE DATASET · PITCH 4–5 MIN",
                html.escape(badge_text),
            )
        notes_list.append(note_txt)
        cls = "slide cover" if idx == 0 else "slide"
        badge = f'<span class="time-pill">⏱ {html.escape(slide_time)}</span>' if slide_time else ""
        slide_sections.append(
            f"""
            <section class="{cls}" data-index="{idx}">
              <div class="slide-inner">
                {inner}
              </div>
              <footer class="slide-footer">
                <span>Syn²Pre · Stanford Drone Dataset · Progetto Unificato</span>
                <span class="footer-right">{badge}<span>{idx + 1} / {len(raw_slides)}</span></span>
              </footer>
            </section>
            """
        )

    notes_js = "[" + ",".join(
        '"' + n.replace("\\", "\\\\").replace('"', '\\"').replace("\r", "").replace("\n", "\\n") + '"'
        for n in notes_list
    ) + "]"

    page = f"""<!DOCTYPE html>
<html lang="it">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>{html.escape(title)}</title>
<style>
  :root {{
    --bg: #0b1020;
    --surface: #ffffff;
    --surface-soft: #f5f7fb;
    --ink: #0f172a;
    --muted: #475569;
    --accent: #1d4ed8;
    --accent-soft: #dbeafe;
    --accent-2: #0f766e;
    --warn: #b91c1c;
    --border: #e2e8f0;
  }}
  * {{ box-sizing: border-box; }}
  html, body {{
    margin: 0; padding: 0; width: 100%; height: 100%;
    background: var(--bg); color: var(--ink);
    font-family: "Segoe UI", system-ui, -apple-system, Roboto, Helvetica, Arial, sans-serif;
    overflow: hidden;
  }}
  #stage {{
    width: 100vw; height: 100vh;
    display: flex; align-items: center; justify-content: center;
    padding: 16px 16px 56px 16px;
  }}
  .slide {{
    display: none;
    width: min(1280px, 96vw);
    aspect-ratio: 16 / 9;
    max-height: calc(100vh - 72px);
    background: var(--surface);
    border-radius: 16px;
    box-shadow: 0 24px 64px rgba(0, 0, 0, 0.45);
    padding: 26px 38px 14px 38px;
    flex-direction: column;
    justify-content: space-between;
    position: relative;
    overflow: hidden;
  }}
  .slide.active {{ display: flex; }}
  .slide.cover {{
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 55%, #1d4ed8 100%);
    color: #f8fafc;
    padding: 48px 58px 24px 58px;
  }}
  .slide.cover .slide-footer {{ color: rgba(248, 250, 252, 0.72); border-top-color: rgba(255,255,255,0.16); }}
  .cover-badge {{
    display: inline-block;
    background: rgba(255, 255, 255, 0.14);
    border: 1px solid rgba(255, 255, 255, 0.25);
    color: #bfdbfe;
    font-size: 12px; font-weight: 700; letter-spacing: 0.08em;
    padding: 6px 14px; border-radius: 999px; margin-bottom: 18px;
  }}
  .slide.cover h1 {{
    font-size: 42px; line-height: 1.12; margin: 0 0 10px 0; color: #ffffff;
  }}
  .slide.cover h2 {{
    font-size: 21px; font-weight: 400; line-height: 1.35; margin: 0 0 24px 0; color: #cbd5e1;
  }}
  .slide.cover p {{ font-size: 16px; color: #e2e8f0; margin: 0 0 14px 0; }}
  .slide.cover ul {{ margin: 8px 0 0 0; padding-left: 22px; }}
  .slide.cover li {{ font-size: 17px; line-height: 1.55; margin-bottom: 9px; color: #f1f5f9; }}
  .slide.cover code {{ background: rgba(255,255,255,0.14); color: #93c5fd; padding: 2px 6px; border-radius: 5px; font-size: 0.9em; }}

  .slide-inner {{ flex: 1; display: flex; flex-direction: column; min-height: 0; overflow: hidden; }}
  .slide-head {{ flex-shrink: 0; }}
  .slide-head h2 {{
    font-size: 22px; line-height: 1.2; margin: 0 0 10px 0;
    color: var(--ink);
    border-left: 5px solid var(--accent);
    padding-left: 12px;
  }}
  h3 {{
    font-size: 15.5px; margin: 10px 0 5px 0; color: var(--accent);
    text-transform: uppercase; letter-spacing: 0.03em;
  }}
  p {{ font-size: 14.5px; line-height: 1.4; margin: 3px 0 7px 0; color: var(--ink); }}
  ul, ol {{ margin: 3px 0 7px 0; padding-left: 20px; }}
  ul ul, ol ul, ul ol, ol ol {{ margin: 2px 0 3px 0; padding-left: 18px; }}
  li {{ font-size: 14px; line-height: 1.38; margin-bottom: 5px; color: var(--ink); }}
  code {{
    background: #eef2ff; color: #1e3a8a;
    padding: 1px 5px; border-radius: 4px; font-size: 0.9em;
    font-family: Consolas, "Cascadia Code", monospace;
  }}
  strong {{ color: #0b132b; }}
  .slide.cover strong {{ color: #ffffff; }}

  .stack-with-fig {{
    flex: 1; display: flex; flex-direction: column;
    gap: 10px; min-height: 0; overflow: hidden;
  }}
  .text-top {{ flex-shrink: 0; }}
  .fig-bottom {{
    flex: 1; min-height: 150px; display: flex; align-items: center; justify-content: center;
    overflow: hidden;
  }}
  .stack-with-fig.has-table .text-top p,
  .stack-with-fig.has-table .text-top li {{ font-size: 12.6px; line-height: 1.3; margin-bottom: 3px; }}
  .stack-with-fig.has-table .text-top table {{ font-size: 11.8px; }}
  .stack-with-fig.has-table .text-top th,
  .stack-with-fig.has-table .text-top td {{ padding: 4px 7px; }}
  .stack-with-fig.has-table .fig-bottom {{ min-height: 165px; }}
  .single-col {{
    flex: 1; display: flex; flex-direction: column; justify-content: center;
    min-height: 0; overflow: hidden;
  }}
  .single-col p {{ font-size: 15px; line-height: 1.44; margin: 4px 0 8px 0; }}
  .single-col li {{ font-size: 14.5px; line-height: 1.42; margin-bottom: 6px; }}
  .fig-card {{
    width: 100%; height: 100%;
    background: var(--surface-soft); border: 1px solid var(--border);
    border-radius: 10px; padding: 6px;
    display: flex; align-items: center; justify-content: center;
    overflow: hidden;
  }}
  .fig-card img {{
    max-width: 100%; max-height: 100%; width: auto; height: auto;
    object-fit: contain; border-radius: 5px;
  }}
  .table-wrap {{ margin: 4px 0 7px 0; overflow-x: auto; }}
  table {{
    width: 100%; border-collapse: collapse; font-size: 13px;
    border-radius: 8px; overflow: hidden; border: 1px solid var(--border);
  }}
  th {{
    background: #0f172a; color: #ffffff; text-align: left;
    padding: 6px 8px; font-weight: 600;
  }}
  td {{
    padding: 5px 8px; border-top: 1px solid var(--border); color: var(--ink);
  }}
  tbody tr:nth-child(even) {{ background: #f8fafc; }}
  .callout {{
    background: #eff6ff; border-left: 4px solid var(--accent);
    padding: 8px 12px; border-radius: 0 8px 8px 0;
    font-size: 14px; margin-top: 6px; color: #1e3a8a;
  }}
  .slide-footer {{
    display: flex; justify-content: space-between; align-items: center;
    border-top: 1px solid var(--border);
    padding-top: 8px; margin-top: 10px;
    font-size: 12px; color: var(--muted);
  }}
  .footer-right {{ display: flex; align-items: center; gap: 10px; font-weight: 600; }}
  .time-pill {{
    background: var(--accent-soft); color: var(--accent);
    padding: 2px 8px; border-radius: 999px; font-size: 11.5px;
  }}
  .slide.cover .time-pill {{ background: rgba(255,255,255,0.16); color: #e0f2fe; }}

  /* Bottom HUD toolbar */
  #hud {{
    position: fixed; bottom: 0; left: 0; right: 0; height: 48px;
    background: rgba(15, 23, 42, 0.94); border-top: 1px solid rgba(255,255,255,0.1);
    display: flex; align-items: center; justify-content: space-between;
    padding: 0 20px; color: #cbd5e1; font-size: 13px; z-index: 30;
  }}
  .hud-group {{ display: flex; align-items: center; gap: 8px; }}
  .hud-btn {{
    background: rgba(255,255,255,0.1); color: #f8fafc;
    border: 1px solid rgba(255,255,255,0.16); border-radius: 7px;
    padding: 5px 11px; cursor: pointer; font-size: 12.5px; font-weight: 600;
  }}
  .hud-btn:hover {{ background: rgba(59,130,246,0.35); }}
  #progress {{
    position: fixed; bottom: 48px; left: 0; height: 3px;
    background: #3b82f6; transition: width 0.25s ease; z-index: 31;
  }}
  #timer {{
    font-family: Consolas, monospace; font-size: 14px; font-weight: 700;
    color: #34d399; padding: 3px 9px; border-radius: 6px;
    background: rgba(16, 185, 129, 0.14);
  }}
  #timer.warn {{ color: #fbbf24; background: rgba(245, 158, 11, 0.18); }}
  #timer.over {{ color: #f87171; background: rgba(239, 68, 68, 0.2); }}

  /* Speaker notes drawer */
  #notes-panel {{
    position: fixed; bottom: 56px; right: 20px; width: min(560px, 92vw);
    background: rgba(15, 23, 42, 0.96); color: #e2e8f0;
    border: 1px solid rgba(148, 163, 184, 0.35); border-radius: 12px;
    padding: 14px 18px; box-shadow: 0 18px 40px rgba(0,0,0,0.5);
    display: none; z-index: 40;
  }}
  #notes-panel.open {{ display: block; }}
  #notes-panel h4 {{ margin: 0 0 6px 0; font-size: 12px; text-transform: uppercase; color: #93c5fd; letter-spacing: 0.06em; }}
  #notes-text {{ margin: 0; font-size: 14px; line-height: 1.5; white-space: pre-wrap; }}

  @media print {{
    html, body {{ overflow: visible; background: #fff; }}
    #hud, #progress, #notes-panel {{ display: none !important; }}
    #stage {{ display: block; padding: 0; width: auto; height: auto; }}
    .slide {{
      display: flex !important; width: 100%; height: 100vh; max-height: none;
      border-radius: 0; box-shadow: none; page-break-after: always;
    }}
  }}
</style>
</head>
<body>
  <div id="stage">
    {''.join(slide_sections)}
  </div>
  <div id="progress"></div>
  <div id="notes-panel">
    <h4>Note del Relatore (premi N per chiudere)</h4>
    <p id="notes-text"></p>
  </div>
  <div id="hud">
    <div class="hud-group">
      <button class="hud-btn" onclick="prevSlide()">← Prec</button>
      <button class="hud-btn" onclick="nextSlide()">Succ →</button>
      <span id="counter">1 / {len(raw_slides)}</span>
    </div>
    <div class="hud-group">
      <span id="timer" title="Timer prova {timer_mm} (T: avvia/pausa, R: reset)">{timer_mm}</span>
      <button class="hud-btn" onclick="toggleTimer()">Timer (T)</button>
      <button class="hud-btn" onclick="toggleNotes()">Note (N)</button>
      <button class="hud-btn" onclick="toggleFS()">Schermo Intero (F)</button>
      <button class="hud-btn" onclick="window.print()">Stampa PDF</button>
    </div>
  </div>
<script>
  const slides = Array.from(document.querySelectorAll('.slide'));
  const notes = {notes_js};
  let cur = 0;

  function autoFitSlide(slide) {{
    // Gently scale text down if a slide's inner content ever overflows on a smaller viewport
    const inner = slide.querySelector('.slide-inner');
    if (!inner) return;
    inner.style.fontSize = '';
    const textTop = slide.querySelector('.text-top');
    const singleCol = slide.querySelector('.single-col');
    const target = textTop || singleCol;
    if (!target) return;
    target.style.transform = '';
    target.style.zoom = '';
    let z = 1.0;
    while (inner.scrollHeight > inner.clientHeight + 2 && z > 0.72) {{
      z -= 0.03;
      target.style.zoom = z.toFixed(2);
    }}
  }}
  function showSlide(i) {{
    cur = Math.max(0, Math.min(slides.length - 1, i));
    slides.forEach((s, idx) => s.classList.toggle('active', idx === cur));
    autoFitSlide(slides[cur]);
    document.getElementById('counter').textContent = (cur + 1) + ' / ' + slides.length;
    document.getElementById('progress').style.width = ((cur + 1) / slides.length * 100) + '%';
    document.getElementById('notes-text').textContent = notes[cur] || '(Nessuna nota per questa slide)';
  }}
  window.addEventListener('resize', () => autoFitSlide(slides[cur]));
  function nextSlide() {{ showSlide(cur + 1); }}
  function prevSlide() {{ showSlide(cur - 1); }}
  function toggleNotes() {{ document.getElementById('notes-panel').classList.toggle('open'); }}
  function toggleFS() {{
    if (!document.fullscreenElement) document.documentElement.requestFullscreen();
    else document.exitFullscreen();
  }}

  // {timer_mm} countdown rehearsal timer
  const initialRemaining = {total_sec};
  let remaining = initialRemaining;
  let timerId = null;
  function renderTimer() {{
    const el = document.getElementById('timer');
    const neg = remaining < 0;
    const abs = Math.abs(remaining);
    const m = String(Math.floor(abs / 60)).padStart(2, '0');
    const s = String(abs % 60).padStart(2, '0');
    el.textContent = (neg ? '-' : '') + m + ':' + s;
    el.className = neg ? 'over' : (remaining <= {warn_sec} ? 'warn' : '');
  }}
  function toggleTimer() {{
    if (timerId) {{ clearInterval(timerId); timerId = null; }}
    else {{ timerId = setInterval(() => {{ remaining--; renderTimer(); }}, 1000); }}
  }}
  function resetTimer() {{
    if (timerId) {{ clearInterval(timerId); timerId = null; }}
    remaining = initialRemaining; renderTimer();
  }}

  document.addEventListener('keydown', (e) => {{
    if (e.key === 'ArrowRight' || e.key === ' ' || e.key === 'PageDown') {{ e.preventDefault(); nextSlide(); }}
    else if (e.key === 'ArrowLeft' || e.key === 'PageUp') {{ e.preventDefault(); prevSlide(); }}
    else if (e.key === 'Home') showSlide(0);
    else if (e.key === 'End') showSlide(slides.length - 1);
    else if (e.key.toLowerCase() === 'n') toggleNotes();
    else if (e.key.toLowerCase() === 'f') toggleFS();
    else if (e.key.toLowerCase() === 't') toggleTimer();
    else if (e.key.toLowerCase() === 'r') resetTimer();
  }});

  showSlide(0);
  renderTimer();
</script>
</body>
</html>
"""
    html_path.write_text(page, encoding="utf-8")
    print(f"Generated {html_path} ({len(raw_slides)} slides, {html_path.stat().st_size:,} bytes)")


def main() -> None:
    p = argparse.ArgumentParser(description="Build self-contained 16:9 HTML slides from Markdown.")
    p.add_argument("--input", type=Path, default=MD_PATH)
    p.add_argument("--output", type=Path, default=HTML_PATH)
    p.add_argument("--title", type=str, default="Syn²Pre su SDD — Presentazione 4–5 Minuti")
    p.add_argument("--badge", type=str, default="PROGETTO UNIFICATO · STANFORD DRONE DATASET · PITCH 4–5 MIN")
    p.add_argument("--minutes", type=float, default=4.5)
    args = p.parse_args()
    build_html(
        md_path=args.input,
        html_path=args.output,
        title=args.title,
        badge_text=args.badge,
        minutes=args.minutes,
    )


if __name__ == "__main__":
    main()

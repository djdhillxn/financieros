"""Standalone Zero-Server Interactive Forecast Inspector (`interactive_readthrough_inspector.html`).

Generates a self-contained single-file HTML research & interview demonstration (Proposal Page 10,
Deliverable 6) where a reader or interviewer can:
  1. Filter and select any historical target company-quarter event by Calendar Quarter, SIC2 industry,
     attribution regime (`D Shared Demand`, `C Competition`, `F Firm-Specific`, `Offsetting Driver`),
     or ticker search.
  2. Inspect the 4-timestamp Point-in-Time Event Clock (`Quarter Close -> Source 8-K -> Next EDGAR
     Business Day Cutoff tau -> Target Actual Reveal`).
  3. Review the frozen 10-K peer relationship (`cosine`, top shared Item 1 bigrams) and separate
     source reported growth `g_j` from model-relative surprise `s_j = g_j - b_j`.
  4. Read the exact verbatim `[char_start:char_end]` supporting evidence passages from the early
     peer's earnings release alongside `D, C, F` attribution scores and offsetting-driver flags.
  5. Inspect the full cumulative forecast waterfall (`P -> O -> N -> N_GBT -> A -> G` vs. Actual `g_i`)
     and the exact paired error reduction `|e_A| - |e_G|`.
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any


def _prepare_inspector_events(
    scored_rows: list[dict[str, Any]],
    max_events: int = 400,
) -> list[dict[str, Any]]:
    actionable = [
        r
        for r in scored_rows
        if (not r.get("is_warmup_quarter", False)) and int(r.get("num_announced_tnic_peers", 0)) >= 1
    ]
    if not actionable:
        actionable = list(scored_rows)

    events: list[dict[str, Any]] = []
    for idx, r in enumerate(actionable[:max_events]):
        y_act = float(r.get("y_target_pp", 0.0))
        b_t = float(r.get("b_target_pp", r.get("y_lag1_pp", r.get("pred_p_pp", r.get("pred_m1_pp", 0.0)))))
        p_p = float(r.get("pred_p_pp", b_t))
        p_o = float(r.get("pred_o_pp", r.get("pred_m1_pp", p_p)))
        p_n = float(r.get("pred_n_pp", r.get("pred_m3_pp", p_o)))
        p_ngbt = float(r.get("pred_n_gbt_pp", p_n))

        has_language = ("pred_g_pp" in r and "pred_a_pp" in r) or ("pred_m5_pp" in r and "pred_m4_pp" in r)
        if has_language:
            p_a = float(r.get("pred_a_pp", r.get("pred_m4_pp", p_n)))
            p_adict = float(r.get("pred_a_dict_pp", p_a))
            p_gcap = float(r.get("pred_g_capacity_pp", p_a))
            p_gdict = float(r.get("pred_g_dict_pp", r.get("pred_m5_dict_pp", p_a)))
            p_g = float(r.get("pred_g_pp", r.get("pred_m5_pp", p_a)))
            gain_g_vs_a = abs(y_act - p_a) - abs(y_act - p_g)
            gain_g_vs_n = abs(y_act - p_n) - abs(y_act - p_g)
        else:
            p_a = p_adict = p_gcap = p_gdict = p_g = None
            gain_g_vs_a = 0.0
            gain_g_vs_n = abs(y_act - p_o) - abs(y_act - p_n)

        peers = r.get("announced_peers") or []
        p0 = peers[0] if peers else {}
        src_tkr = str(r.get("primary_source_ticker") or p0.get("peer_ticker") or r.get("primary_source_cik", "PEER"))
        src_cik = str(r.get("primary_source_cik") or p0.get("peer_cik") or "")
        src_yoy = float(r.get("primary_source_yoy_pp", p0.get("peer_as_announced_yoy_pp", 0.0)))
        src_b = float(r.get("primary_source_b_pp", p0.get("peer_m1_expectation_pp", 0.0)))
        src_s = float(r.get("primary_source_surprise_pp", src_yoy - src_b))
        src_cos = float(r.get("primary_source_cosine", p0.get("w_tnic", 0.0)))
        shared_terms = str(r.get("primary_source_shared_terms") or p0.get("shared_top_terms") or "")

        d_sc = float(r.get("source_D_score", 0.0))
        c_sc = float(r.get("source_C_score", 0.0))
        f_sc = float(r.get("source_F_score", 0.0))
        if d_sc == 0.0 and c_sc == 0.0 and f_sc == 0.0 and p0.get("deacs_scores"):
            ds = list(p0["deacs_scores"])
            d_sc = abs(float(ds[0])) if len(ds) > 0 else 0.0
            c_sc = abs(float(ds[2])) if len(ds) > 2 else 0.0
            f_sc = abs(float(ds[5])) if len(ds) > 5 else 0.0

        sic_val = int(r.get("sic", 0) or 0)
        sic2_val = int(r.get("sic2", sic_val // 100 if sic_val else 0))

        events.append(
            {
                "id": str(r.get("row_id") or f"ev_{idx}"),
                "quarter": str(r.get("calendar_quarter", "")),
                "split": str(r.get("split_name", "")),
                "sector": str(r.get("sector", f"sic_{sic2_val}")),
                "sic": sic_val,
                "sic2": sic2_val,
                "target_ticker": str(r.get("ticker", r.get("cik", "TGT"))),
                "target_cik": str(r.get("cik", "")),
                "period_end": str(r.get("period_end", ""))[:10],
                "source_avail_et": str(
                    r.get("primary_source_available_et") or p0.get("peer_available_et") or ""
                ),
                "forecast_tau_et": str(r.get("forecast_tau_et", "")),
                "target_reveal_et": str(r.get("target_earliest_reveal_et", "")),
                "source_ticker": src_tkr,
                "source_cik": src_cik,
                "source_accn": str(r.get("primary_source_8k_accession") or p0.get("peer_8k_accession") or ""),
                "source_cosine": round(src_cos, 4),
                "shared_terms": shared_terms,
                "source_yoy_pp": round(src_yoy, 2),
                "source_b_pp": round(src_b, 2),
                "source_s_pp": round(src_s, 2),
                "sign_divergent": bool((src_yoy > 0 and src_s < 0) or (src_yoy < 0 and src_s > 0)),
                "basis_differs": bool(int(r.get("primary_source_basis_differs", 0)) > 0),
                "mixed_segment_scope": bool(int(r.get("source_has_mixed_segment_scope", 0)) > 0),
                "is_recast": bool(int(r.get("is_recast_denominator", 0)) or int(r.get("primary_source_is_recast", 0))),
                "other_sic2_count": int(r.get("other_early_sic2_count", 0)),
                "D_score": round(d_sc, 3),
                "C_score": round(c_sc, 3),
                "F_score": round(f_sc, 3),
                "has_offsetting": bool(int(r.get("source_has_offsetting_driver", 0)) > 0),
                "lm_tone": round(float(r.get("source_lm_net_tone", 0.0)), 3),
                "D_span": str(r.get("source_D_span_text", "")),
                "C_span": str(r.get("source_C_span_text", "")),
                "F_span": str(r.get("source_F_span_text", "")),
                "offsetting_span": str(r.get("source_offsetting_span_text", "")),
                "has_language": has_language,
                "actual_pp": round(y_act, 2),
                "b_target_pp": round(b_t, 2),
                "pred_P": round(p_p, 2),
                "pred_O": round(p_o, 2),
                "pred_N": round(p_n, 2),
                "pred_N_GBT": round(p_ngbt, 2),
                "pred_A_dict": round(p_adict, 2) if p_adict is not None else None,
                "pred_A": round(p_a, 2) if p_a is not None else None,
                "pred_G_capacity": round(p_gcap, 2) if p_gcap is not None else None,
                "pred_G_dict": round(p_gdict, 2) if p_gdict is not None else None,
                "pred_G": round(p_g, 2) if p_g is not None else None,
                "gain_G_vs_A": round(gain_g_vs_a, 3),
                "gain_G_vs_N": round(gain_g_vs_n, 3),
            }
        )

    events.sort(key=lambda e: (e["quarter"], -abs(e["gain_G_vs_A"])), reverse=True)
    return events


def _safe_script_json(payload: Any) -> str:
    """Serialize JSON safely for inline `<script>` embedding (escapes `</`, U+2028, and U+2029)."""
    return (
        json.dumps(payload)
        .replace("</", "<\\/")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def export_interactive_forecast_inspector(
    scored_rows: list[dict[str, Any]],
    out_html_path: str | Path,
    *,
    title: str = "Learning to Read Across Firms — Interactive Point-in-Time Forecast Inspector",
    summary_metadata: dict[str, Any] | None = None,
    max_events: int = 400,
) -> Path:
    """Render standalone single-file HTML inspector with zero external network dependencies."""
    events = _prepare_inspector_events(scored_rows, max_events=max_events)
    meta = summary_metadata or {}
    safe_title = html.escape(title)
    events_json = _safe_script_json(events)
    meta_json = _safe_script_json(meta)

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{safe_title}</title>
<style>
  :root {{
    --bg: #f8fafc;
    --panel: #ffffff;
    --ink: #0f172a;
    --muted: #475569;
    --border: #e2e8f0;
    --teal: #0f766e;
    --teal-soft: #ccfbf1;
    --amber: #b45309;
    --amber-soft: #fef3c7;
    --crimson: #be123c;
    --crimson-soft: #ffe4e6;
    --blue: #0369a1;
    --blue-soft: #e0f2fe;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    background: var(--bg);
    color: var(--ink);
  }}
  header {{
    background: #0f172a;
    color: #f8fafc;
    padding: 16px 24px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 12px;
  }}
  header h1 {{ margin: 0; font-size: 18px; font-weight: 650; }}
  header .sub {{ font-size: 12.5px; color: #cbd5e1; margin-top: 3px; }}
  .kpi-strip {{ display: flex; gap: 14px; flex-wrap: wrap; }}
  .kpi-pill {{
    background: #1e293b;
    border: 1px solid #334155;
    padding: 6px 12px;
    border-radius: 8px;
    font-size: 12px;
  }}
  .kpi-pill strong {{ color: #5eead4; font-size: 13.5px; }}
  .layout {{
    display: grid;
    grid-template-columns: 350px 1fr;
    min-height: calc(100vh - 68px);
  }}
  @media (max-width: 960px) {{
    .layout {{ grid-template-columns: 1fr; }}
  }}
  .sidebar {{
    background: var(--panel);
    border-right: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    max-height: calc(100vh - 68px);
  }}
  .filters {{
    padding: 12px;
    border-bottom: 1px solid var(--border);
    display: grid;
    gap: 8px;
  }}
  .filters input, .filters select {{
    width: 100%;
    padding: 7px 9px;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    font-size: 12.5px;
  }}
  .filter-row {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }}
  .event-list {{ overflow-y: auto; flex: 1; }}
  .event-item {{
    padding: 11px 14px;
    border-bottom: 1px solid var(--border);
    cursor: pointer;
    transition: background 0.12s;
  }}
  .event-item:hover {{ background: #f1f5f9; }}
  .event-item.active {{ background: #f0fdfa; border-left: 4px solid var(--teal); }}
  .ev-top {{ display: flex; justify-content: space-between; font-weight: 600; font-size: 13px; }}
  .ev-sub {{ font-size: 11.5px; color: var(--muted); margin-top: 4px; display: flex; gap: 6px; flex-wrap: wrap; }}
  .badge {{
    display: inline-block;
    padding: 2px 7px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 600;
  }}
  .b-d {{ background: var(--teal-soft); color: var(--teal); }}
  .b-c {{ background: var(--crimson-soft); color: var(--crimson); }}
  .b-f {{ background: #e2e8f0; color: #334155; }}
  .b-warn {{ background: var(--amber-soft); color: var(--amber); }}
  .b-pos {{ color: var(--teal); font-weight: 700; }}
  .b-neg {{ color: var(--crimson); font-weight: 700; }}
  .main {{ padding: 20px 24px; overflow-y: auto; display: grid; gap: 18px; align-content: start; }}
  .card {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 16px 18px;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
  }}
  .card h2 {{ margin: 0 0 12px 0; font-size: 14.5px; color: #0f172a; }}
  .clock-grid {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 10px;
  }}
  @media (max-width: 780px) {{ .clock-grid {{ grid-template-columns: 1fr 1fr; }} }}
  .clock-step {{
    background: #f8fafc;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 12px;
  }}
  .clock-step .lbl {{ font-size: 11px; text-transform: uppercase; color: var(--muted); font-weight: 600; }}
  .clock-step .val {{ font-size: 13px; font-weight: 650; margin-top: 4px; font-family: ui-monospace, monospace; }}
  .two-col {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
  @media (max-width: 900px) {{ .two-col {{ grid-template-columns: 1fr; }} }}
  .kv-table {{ width: 100%; border-collapse: collapse; font-size: 12.8px; }}
  .kv-table td {{ padding: 6px 4px; border-bottom: 1px solid #f1f5f9; }}
  .kv-table td:last-child {{ text-align: right; font-weight: 600; font-family: ui-monospace, monospace; }}
  .quote-box {{
    padding: 10px 12px;
    border-radius: 8px;
    font-size: 12.8px;
    line-height: 1.48;
    margin-bottom: 9px;
    border-left: 4px solid #94a3b8;
    background: #f8fafc;
  }}
  .quote-d {{ border-left-color: var(--teal); background: #f0fdfa; }}
  .quote-c {{ border-left-color: var(--crimson); background: #fff1f2; }}
  .quote-f {{ border-left-color: #475569; background: #f8fafc; }}
  .quote-off {{ border-left-color: var(--amber); background: #fffbeb; }}
  .wf-row {{
    display: grid;
    grid-template-columns: 155px 1fr 86px 86px;
    align-items: center;
    gap: 10px;
    padding: 6px 0;
    border-bottom: 1px solid #f1f5f9;
    font-size: 12.5px;
  }}
  .wf-track {{
    position: relative;
    height: 18px;
    background: #f1f5f9;
    border-radius: 4px;
    overflow: hidden;
  }}
  .wf-bar {{
    position: absolute;
    top: 2px;
    bottom: 2px;
    border-radius: 3px;
  }}
  .wf-zero {{
    position: absolute;
    top: 0;
    bottom: 0;
    width: 1.5px;
    background: #475569;
  }}
</style>
</head>
<body>
<header>
  <div>
    <h1>{safe_title}</h1>
    <div class="sub">Reconstructs each earnings season strictly at forecast cutoff &tau; (zero future information)</div>
  </div>
  <div class="kpi-strip" id="kpiStrip"></div>
</header>
<div class="layout">
  <aside class="sidebar">
    <div class="filters">
      <input type="text" id="searchBox" placeholder="Filter by target/source ticker or quarter..." />
      <div class="filter-row">
        <select id="regimeFilter">
          <option value="all">All Regimes</option>
          <option value="D">Shared Demand (D &gt; 0)</option>
          <option value="C">Competition (C &gt; 0)</option>
          <option value="F">Firm-Specific (F &gt; 0)</option>
          <option value="offset">Offsetting Drivers</option>
          <option value="divergent">Growth vs Surprise Sign Split</option>
        </select>
        <select id="sicFilter">
          <option value="all">All Industries</option>
        </select>
      </div>
    </div>
    <div class="event-list" id="eventList"></div>
  </aside>
  <main class="main" id="detailPane"></main>
</div>

<script>
const EVENTS = {events_json};
const META = {meta_json};

function esc(s) {{
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}}

function fmtPP(v) {{
  const n = Number(v || 0);
  return (n >= 0 ? "+" : "") + n.toFixed(2) + " pp";
}}

function computeQuarterEqualGain(evList) {{
  if (!evList.length) return 0;
  const byQ = new Map();
  evList.forEach(e => {{
    const q = e.quarter || "ALL";
    if (!byQ.has(q)) byQ.set(q, []);
    byQ.get(q).push(Number(e.gain_G_vs_A || 0));
  }});
  let qSum = 0;
  byQ.forEach(arr => {{
    qSum += arr.reduce((a, b) => a + b, 0) / arr.length;
  }});
  return qSum / byQ.size;
}}

function initFilters() {{
  const sicSet = Array.from(new Set(EVENTS.map(e => e.sector || ("SIC " + e.sic2)))).sort();
  const sel = document.getElementById("sicFilter");
  sicSet.forEach(s => {{
    const opt = document.createElement("option");
    opt.value = s;
    opt.textContent = s;
    sel.appendChild(opt);
  }});

  const strip = document.getElementById("kpiStrip");
  const nEv = EVENTS.length;
  const hasLangAny = EVENTS.some(e => e.has_language);
  const qEqGain = computeQuarterEqualGain(EVENTS);
  const pooledGain = nEv ? (EVENTS.reduce((a, e) => a + e.gain_G_vs_A, 0) / nEv) : 0;
  strip.innerHTML = `
    <div class="kpi-pill">Events: <strong>${{nEv}}</strong></div>
    ${{hasLangAny
      ? `<div class="kpi-pill">Q-Equal &Delta;(G vs A): <strong>${{fmtPP(qEqGain)}}</strong></div>
         <div class="kpi-pill">Pooled &Delta;(G vs A): <strong>${{fmtPP(pooledGain)}}</strong></div>`
      : `<div class="kpi-pill">Mode: <strong>Numerical &amp; Extraction Only (Gate 3)</strong></div>`}}
    ${{META.protocol_id ? `<div class="kpi-pill">Protocol: <strong>${{esc(META.protocol_id)}}</strong></div>` : ""}}
  `;
}}

let filteredEvents = EVENTS.slice();
let activeId = EVENTS.length ? EVENTS[0].id : null;

function applyFilters() {{
  const q = document.getElementById("searchBox").value.trim().toLowerCase();
  const reg = document.getElementById("regimeFilter").value;
  const sic = document.getElementById("sicFilter").value;

  filteredEvents = EVENTS.filter(e => {{
    if (q && !(
      e.target_ticker.toLowerCase().includes(q) ||
      e.source_ticker.toLowerCase().includes(q) ||
      e.quarter.toLowerCase().includes(q) ||
      e.target_cik.includes(q)
    )) return false;
    if (sic !== "all" && (e.sector || ("SIC " + e.sic2)) !== sic) return false;
    if (reg === "D" && !(e.D_score > 0)) return false;
    if (reg === "C" && !(e.C_score > 0)) return false;
    if (reg === "F" && !(e.F_score > 0)) return false;
    if (reg === "offset" && !e.has_offsetting) return false;
    if (reg === "divergent" && !e.sign_divergent) return false;
    return true;
  }});

  if (!filteredEvents.some(e => e.id === activeId)) {{
    activeId = filteredEvents.length ? filteredEvents[0].id : null;
  }}
  renderList();
  renderDetail();
}}

function renderList() {{
  const container = document.getElementById("eventList");
  if (!filteredEvents.length) {{
    container.innerHTML = '<div style="padding:18px;color:#64748b;font-size:13px;">No matching company-quarter events.</div>';
    return;
  }}
  container.innerHTML = filteredEvents.map((e, idx) => {{
    const metricVal = e.has_language ? e.gain_G_vs_A : e.gain_G_vs_N;
    const gainCls = metricVal >= 0 ? "b-pos" : "b-neg";
    return `
      <div class="event-item ${{e.id === activeId ? 'active' : ''}}" data-event-idx="${{idx}}" data-event-id="${{esc(e.id)}}">
        <div class="ev-top">
          <span>${{esc(e.source_ticker)}} &rarr; ${{esc(e.target_ticker)}} (${{esc(e.quarter)}})</span>
          <span class="${{gainCls}}">${{metricVal >= 0 ? '+' : ''}}${{metricVal.toFixed(2)}} pp</span>
        </div>
        <div class="ev-sub">
          <span>s = ${{fmtPP(e.source_s_pp)}}</span>
          ${{e.D_score > 0 ? `<span class="badge b-d">D ${{e.D_score.toFixed(2)}}</span>` : ''}}
          ${{e.C_score > 0 ? `<span class="badge b-c">C ${{e.C_score.toFixed(2)}}</span>` : ''}}
          ${{e.F_score > 0 ? `<span class="badge b-f">F ${{e.F_score.toFixed(2)}}</span>` : ''}}
          ${{e.has_offsetting ? `<span class="badge b-warn">Offsetting</span>` : ''}}
          ${{e.basis_differs ? `<span class="badge b-warn">Adj Basis</span>` : ''}}
        </div>
      </div>`;
  }}).join("");
}}

function selectEvent(id) {{
  activeId = id;
  renderList();
  renderDetail();
}}

function renderDetail() {{
  const pane = document.getElementById("detailPane");
  const ev = filteredEvents.find(e => e.id === activeId);
  if (!ev) {{
    pane.innerHTML = '<div class="card">Select a historical company-quarter event from the left panel.</div>';
    return;
  }}

  const models = [
    ["Actual Disclosed Growth (g)", ev.actual_pp, "#0f172a", true],
    ["P — Persistence (b = g_{{q-1}})", ev.pred_P, "#94a3b8", false],
    ["O — Own Firm + USD Guidance", ev.pred_O, "#64748b", false],
    ["N — Numerical Peers (Linear)", ev.pred_N, "#475569", false],
    ["N_GBT — Depth-3 Huber Trees", ev.pred_N_GBT, "#334155", false]
  ];
  if (ev.has_language) {{
    if (ev.pred_A_dict !== null && ev.pred_A_dict !== undefined) {{
      models.push(["A_dict — Phrase-Rule Additive", ev.pred_A_dict, "#38bdf8", false]);
    }}
    models.push(["A — Additive Language + Tone", ev.pred_A, "#0284c7", false]);
    if (ev.pred_G_capacity !== null && ev.pred_G_capacity !== undefined) {{
      models.push(["G_capacity — Matched-DOF Control", ev.pred_G_capacity, "#6366f1", false]);
    }}
    models.push(["G_dict — Phrase-Rule Conditional", ev.pred_G_dict, "#0d9488", false]);
    models.push(["G — Conditional Language (s*D, s*C)", ev.pred_G, "#0f766e", false]);
  }}
  const maxAbs = Math.max(10, ...models.map(m => Math.abs(m[1]))) * 1.15;

  const wfHtml = models.map(([label, val, color, isActual]) => {{
    const zeroPct = 50;
    const widthPct = Math.min(49, (Math.abs(val) / maxAbs) * 50);
    const leftPct = val >= 0 ? zeroPct : (zeroPct - widthPct);
    const err = Math.abs(ev.actual_pp - val);
    return `
      <div class="wf-row" style="${{isActual ? 'font-weight:700;background:#f8fafc;' : ''}}">
        <div>${{esc(label)}}</div>
        <div class="wf-track">
          <div class="wf-zero" style="left:50%"></div>
          <div class="wf-bar" style="left:${{leftPct}}%;width:${{widthPct}}%;background:${{color}};"></div>
        </div>
        <div style="text-align:right;font-family:ui-monospace,monospace;">${{fmtPP(val)}}</div>
        <div style="text-align:right;font-family:ui-monospace,monospace;color:#475569;">
          ${{isActual ? 'Target' : ('|e|=' + err.toFixed(2))}}
        </div>
      </div>`;
  }}).join("");

  let quotesHtml = "";
  if (ev.D_span) quotesHtml += `<div class="quote-box quote-d"><strong>Shared Demand Evidence (D = ${{ev.D_score}}):</strong><br/>"${{esc(ev.D_span)}}"</div>`;
  if (ev.C_span) quotesHtml += `<div class="quote-box quote-c"><strong>Competitive Attribution Evidence (C = ${{ev.C_score}}):</strong><br/>"${{esc(ev.C_span)}}"</div>`;
  if (ev.F_span) quotesHtml += `<div class="quote-box quote-f"><strong>Firm-Specific Evidence (F = ${{ev.F_score}}):</strong><br/>"${{esc(ev.F_span)}}"</div>`;
  if (ev.offsetting_span) quotesHtml += `<div class="quote-box quote-off"><strong>Offsetting Secondary Clause Detected:</strong><br/>"${{esc(ev.offsetting_span)}}"</div>`;
  if (!quotesHtml) quotesHtml = `<div class="quote-box">No explicit current-quarter top-line driver window passed scope thresholds (scored as unattributed/neutral numerical surprise).</div>`;

  pane.innerHTML = `
    <div class="card">
      <h2>1. Point-in-Time Event Clock &amp; Timing Guarantee — ${{esc(ev.source_ticker)}} &rarr; ${{esc(ev.target_ticker)}} (${{esc(ev.quarter)}}, Split: ${{esc(ev.split)}})</h2>
      <div class="clock-grid">
        <div class="clock-step">
          <div class="lbl">1. Quarter Close (10-K Frozen)</div>
          <div class="val">${{esc(ev.period_end)}}</div>
        </div>
        <div class="clock-step">
          <div class="lbl">2. Source 8-K Disseminated</div>
          <div class="val">${{esc(ev.source_avail_et ? ev.source_avail_et.slice(0, 19) : 'Pre-Cutoff')}}</div>
        </div>
        <div class="clock-step">
          <div class="lbl">3. Forecast Cutoff (&tau;)</div>
          <div class="val">${{esc(ev.forecast_tau_et.slice(0, 19))}}</div>
        </div>
        <div class="clock-step">
          <div class="lbl">4. Target Earliest Reveal</div>
          <div class="val">${{esc(ev.target_reveal_et.slice(0, 19))}}</div>
        </div>
      </div>
    </div>

    <div class="two-col">
      <div class="card">
        <h2>2. Peer Relationship &amp; Three-Quantity Accounting Separation</h2>
        <table class="kv-table">
          <tr><td>Target Company</td><td>${{esc(ev.target_ticker)}} (CIK ${{esc(ev.target_cik)}}, SIC ${{ev.sic}})</td></tr>
          <tr><td>Primary Early Reporter (j*)</td><td>${{esc(ev.source_ticker)}} (CIK ${{esc(ev.source_cik)}})</td></tr>
          <tr><td>Frozen 10-K Item 1 Cosine (w_ij*)</td><td>${{ev.source_cosine.toFixed(4)}}</td></tr>
          <tr><td>Shared Item 1 Product Terms</td><td>${{esc(ev.shared_terms || 'Same SIC2 peer network')}}</td></tr>
          <tr><td>1. Source Reported YoY Growth (g_j*)</td><td>${{fmtPP(ev.source_yoy_pp)}}</td></tr>
          <tr><td>2. Source Pre-Season Baseline (b_j*)</td><td>${{fmtPP(ev.source_b_pp)}}</td></tr>
          <tr><td>3. Source Growth Surprise (s_j* = g_j* - b_j*)</td><td>${{fmtPP(ev.source_s_pp)}} ${{ev.sign_divergent ? '<span class="badge b-warn">Sign Divergent</span>' : ''}}</td></tr>
          <tr><td>Other Early SIC2 Reporters by &tau;</td><td>${{ev.other_sic2_count}}</td></tr>
          <tr><td>Commentary vs. GAAP Basis</td><td>${{ev.basis_differs ? '<span class="badge b-warn">Adjusted/Organic Commentary</span>' : 'GAAP Aligned'}}</td></tr>
          <tr><td>Denominator Recast Flag</td><td>${{ev.is_recast ? '<span class="badge b-warn">Recast Flagged</span>' : 'Clean First-Filed'}}</td></tr>
        </table>
      </div>

      <div class="card">
        <h2>3. Scoped Sentence-Window Attribution (${{esc(ev.source_accn || 'EX-99.1')}})</h2>
        <div style="margin-bottom:10px;display:flex;gap:8px;flex-wrap:wrap;">
          <span class="badge b-d">D (Shared Demand): ${{ev.D_score.toFixed(2)}}</span>
          <span class="badge b-c">C (Competition): ${{ev.C_score.toFixed(2)}}</span>
          <span class="badge b-f">F (Firm-Specific): ${{ev.F_score.toFixed(2)}}</span>
          <span class="badge b-f">LM Net Tone: ${{ev.lm_tone.toFixed(2)}}</span>
          ${{ev.mixed_segment_scope ? '<span class="badge b-warn">Multi-Segment Scope</span>' : ''}}
        </div>
        ${{quotesHtml}}
      </div>
    </div>

    <div class="card">
      <h2>4. Cumulative Forecast Revision Ladder (Target Baseline b_i = ${{fmtPP(ev.b_target_pp)}} | ${{ev.has_language ? ('Conditional Gain &Delta;(G vs A) = ' + fmtPP(ev.gain_G_vs_A)) : ('Numerical Peer Gain &Delta;(N vs O) = ' + fmtPP(ev.gain_G_vs_N))}})</h2>
      ${{wfHtml}}
    </div>
  `;
}}

document.getElementById("eventList").addEventListener("click", (evt) => {{
  const item = evt.target.closest(".event-item");
  if (!item) return;
  const idx = Number(item.getAttribute("data-event-idx"));
  if (!Number.isNaN(idx) && filteredEvents[idx]) {{
    selectEvent(filteredEvents[idx].id);
  }}
}});
document.getElementById("searchBox").addEventListener("input", applyFilters);
document.getElementById("regimeFilter").addEventListener("change", applyFilters);
document.getElementById("sicFilter").addEventListener("change", applyFilters);

initFilters();
applyFilters();
</script>
</body>
</html>
"""
    out_p = Path(out_html_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(html_doc, encoding="utf-8")
    return out_p

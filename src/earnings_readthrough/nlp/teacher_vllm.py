"""Checkpointed Colab GPU Teacher Extractor (`Qwen2.5-32B-Instruct-AWQ` via `vLLM`).

Annotates entity- and date-neutered peer earnings press releases into the 7-channel DEACS
economic schema with mandatory verbatim quote verification:
  - Frozen weights uploaded Sept 17, 2024 (`Apache-2.0`, ungated, zero pretraining access to
    our 2025Q1-2026Q3 post-cutoff holdout; entity/date neutering blocks identity recall on
    historical training years per Engelberg, He, Lv, Manela et al., Dec 2026).
  - Never sees Target i's identity or future outcome `y_{i,t}`: annotates Peer j's document
    strictly in isolation.
  - Enforces `validate_span_faithfulness`: any non-zero channel without a verbatim character
    substring >= 15 chars inside the release is automatically zeroed.
  - Checkpoints Parquet shards every 250 filings to Google Drive for instant Colab resume.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import re
from typing import Any

from earnings_readthrough.deacs_schema import (
    DEACS_CHANNELS,
    ChannelAttribution,
    ReleaseAttributionBundle,
)
from earnings_readthrough.entity_neuterer import (
    UniverseEntityGazetteer,
    build_universe_gazetteer,
    neuter_release_text,
)


def build_deacs_guided_json_schema() -> dict[str, Any]:
    """Strict JSON Schema for vLLM guided decoding (guarantees 100% valid JSON structure)."""
    ch_obj = {
        "type": "object",
        "properties": {
            "direction": {"type": "integer", "enum": [-1, 0, 1]},
            "prominence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
            "evidence_quote": {"type": "string"},
        },
        "required": ["direction", "prominence", "evidence_quote"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {
            "channels": {
                "type": "object",
                "properties": {c: ch_obj for c in DEACS_CHANNELS},
                "required": list(DEACS_CHANNELS),
                "additionalProperties": False,
            }
        },
        "required": ["channels"],
        "additionalProperties": False,
    }

TEACHER_SYSTEM_PROMPT = """You are a precise financial economics annotation engine.
Read the de-identified quarterly earnings press release excerpt below and extract ONLY explicit,
evidence-backed explanations management gives for its revenue/sales performance across 7 economic channels.

Rules:
1. Do NOT guess company identity or rely on external knowledge. Judge strictly from the text.
2. For each channel, assign:
   - "direction": +1 (positive tailwind / gain / acceleration), -1 (negative headwind / loss / slowdown), or 0 (not explicitly cited or immaterial).
   - "prominence": float in [0.0, 1.0] measuring how central this explanation is to overall sales performance (0.0 if direction is 0).
   - "evidence_quote": an EXACT verbatim substring (15 to 220 characters) copied directly from the text supporting any non-zero direction (empty string "" if direction is 0).
3. Distinguish carefully:
   - c1_shared_end_market_demand: broad customer spending, industry traffic/bookings, macro demand cycle.
   - c2_industry_pricing_capacity: unit pricing (ASP/TRASM), promotional discounting, industry capacity/inventory glut.
   - c3_competitive_share_shift: EXPLICIT market-share gains/losses or customer switching against rivals (do NOT label generic "great execution" praise as c3!).
   - c4_supply_chain_input_shock: component/material shortages, logistics bottlenecks, tariff/input disruptions.
   - c5_idiosyncratic_operational: firm-specific outage, plant fire, strike, product recall, FDA action, single contract event.
   - c6_inorganic_accounting_wedge: M&A acquisition, divestiture, foreign-exchange translation, 53rd week, non-core subsidiary (direction +1 if it boosted GAAP sales, -1 if it dragged GAAP sales).
   - c7_forward_run_rate_inflection: explicit intra-quarter exit-rate acceleration/deceleration or next-quarter revenue outlook shift.

Return ONLY valid JSON matching the schema:
{
  "channels": {
    "c1_shared_end_market_demand": {"direction": 0, "prominence": 0.0, "evidence_quote": ""},
    "c2_industry_pricing_capacity": {"direction": 0, "prominence": 0.0, "evidence_quote": ""},
    "c3_competitive_share_shift": {"direction": 0, "prominence": 0.0, "evidence_quote": ""},
    "c4_supply_chain_input_shock": {"direction": 0, "prominence": 0.0, "evidence_quote": ""},
    "c5_idiosyncratic_operational": {"direction": 0, "prominence": 0.0, "evidence_quote": ""},
    "c6_inorganic_accounting_wedge": {"direction": 0, "prominence": 0.0, "evidence_quote": ""},
    "c7_forward_run_rate_inflection": {"direction": 0, "prominence": 0.0, "evidence_quote": ""}
  }
}"""


def prepare_teacher_input_text(
    clean_narrative: str,
    entity_name: str = "",
    ticker: str = "",
    neuter_entities: bool = True,
    max_chars: int = 14000,
    peer_gazetteer: UniverseEntityGazetteer | None = None,
    historical_names: tuple[str, ...] = (),
) -> str:
    """Prepare narrative excerpt for the Teacher (de-identifying company/peers/execs/cities/dates while preserving directional prose)."""
    clipped = (clean_narrative or "")[:max_chars]
    # Trim boilerplate Forward-Looking Statements / Safe Harbor tail if it starts early
    m_safe = re.search(
        r"\n\s*(?:Forward[- ]Looking\s+Statements|Safe\s+Harbor\s+Statement|Cautionary\s+Note)\b",
        clipped,
        re.IGNORECASE,
    )
    if m_safe and m_safe.start() > 1200:
        clipped = clipped[: m_safe.start()]

    if not neuter_entities:
        return clipped
    # Mask company identifiers, peers, execs, wire cities & calendar dates so Teacher cannot recall
    # historical firm outcomes; retain directional prose & numbers so verbatim quotes match cleanly!
    return neuter_release_text(
        clipped,
        entity_name=entity_name,
        ticker=ticker,
        entity_aliases=historical_names,
        header_sample=clipped[:2000],
        peer_gazetteer=peer_gazetteer,
        mask_numbers=False,
    )


def parse_and_verify_teacher_json(
    raw_output: str,
    source_text: str,
    cik: str,
    accession: str,
) -> dict[str, Any]:
    """Parse LLM JSON response and enforce verbatim span verification on every channel."""
    parsed_channels: dict[str, ChannelAttribution] = {
        c: ChannelAttribution(c, 0, 0.0, None) for c in DEACS_CHANNELS
    }
    json_ok = False

    # Extract outermost {...} JSON block cleanly even if wrapped in markdown code fences
    start_b = raw_output.find("{")
    end_b = raw_output.rfind("}")
    if 0 <= start_b < end_b:
        try:
            obj = json.loads(raw_output[start_b : end_b + 1])
            ch_map = obj.get("channels", obj)
            if isinstance(ch_map, dict):
                json_ok = True
                for cname in DEACS_CHANNELS:
                    item = ch_map.get(cname)
                    if not isinstance(item, dict):
                        continue
                    d_raw = int(item.get("direction", 0))
                    d_clamped = 1 if d_raw > 0 else (-1 if d_raw < 0 else 0)
                    p_raw = float(item.get("prominence", 0.0))
                    p_clamped = min(max(p_raw, 0.0), 1.0) if d_clamped != 0 else 0.0
                    quote = str(item.get("evidence_quote") or "").strip()
                    parsed_channels[cname] = ChannelAttribution(
                        cname, d_clamped, p_clamped, quote if quote else None
                    )
        except (ValueError, TypeError, json.JSONDecodeError):
            json_ok = False

    raw_non_zero = sum(1 for a in parsed_channels.values() if a.direction != 0)
    verified_bundle = ReleaseAttributionBundle(
        cik=cik,
        accession=accession,
        channels=parsed_channels,
    ).validate_span_faithfulness(source_text)
    verified_non_zero = sum(1 for a in verified_bundle.channels.values() if a.direction != 0)

    flat: dict[str, Any] = {
        "cik": cik,
        "accession_number": accession,
        "teacher_json_valid": json_ok,
        "raw_nonzero_channels": raw_non_zero,
        "verified_nonzero_channels": verified_non_zero,
        "rejected_unfaithful_spans": raw_non_zero - verified_non_zero,
    }
    quotes_dict: dict[str, str] = {}
    for cname in DEACS_CHANNELS:
        attr = verified_bundle.channels[cname]
        flat[f"{cname}_dir"] = attr.direction
        flat[f"{cname}_prom"] = round(attr.prominence, 4)
        flat[f"{cname}_score"] = round(attr.signed_score, 4)
        if attr.evidence_quote:
            quotes_dict[cname] = attr.evidence_quote
    flat["verified_quotes_json"] = json.dumps(quotes_dict)
    return flat


def export_blind_human_audit_csv(
    releases_rows: list[dict[str, Any]],
    out_csv_path: str | Path,
    sample_size: int = 250,
    seed: int = 42,
) -> Path:
    """Export a stratified, de-identified press-release audit sheet (zero company names or future outcomes)."""
    import random

    rng = random.Random(seed)
    eligible = [r for r in releases_rows if r.get("clean_narrative") and len(str(r["clean_narrative"])) > 600]
    rng.shuffle(eligible)
    picked = eligible[: min(sample_size, len(eligible))]

    out_p = Path(out_csv_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "blind_audit_id",
        "accession_sha12",
        "neutered_excerpt",
        *[f"human_{c}_dir" for c in DEACS_CHANNELS],
        "human_evidence_quote",
        "notes",
    ]
    with out_p.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for idx, r in enumerate(picked, start=1):
            hist_names: tuple[str, ...] = ()
            raw_hist = r.get("all_historical_names_json")
            if raw_hist and isinstance(raw_hist, str):
                try:
                    hist_names = tuple(str(x) for x in json.loads(raw_hist) if x)
                except json.JSONDecodeError:
                    hist_names = ()
            txt = prepare_teacher_input_text(
                str(r["clean_narrative"]),
                entity_name=str(r.get("entity_name") or ""),
                ticker=str(r.get("ticker") or ""),
                neuter_entities=True,
                max_chars=4500,
                historical_names=hist_names,
            )
            writer.writerow(
                {
                    "blind_audit_id": f"BLIND_{idx:04d}",
                    "accession_sha12": str(r.get("ex99_sha256") or r["accession_number"])[:12],
                    "neutered_excerpt": txt,
                    **{f"human_{c}_dir": "" for c in DEACS_CHANNELS},
                    "human_evidence_quote": "",
                    "notes": "",
                }
            )
    return out_p


def run_teacher_annotation_colab(
    releases_parquet: str | Path,
    drive_dir: str | Path,
    model_name: str = "Qwen/Qwen2.5-32B-Instruct-AWQ",
    max_model_len: int = 8192,
    gpu_memory_utilization: float = 0.88,
    batch_size: int = 250,
    neuter_entities: bool = True,
    output_tag: str = "neutered",
) -> Path:
    """Run batched vLLM (or HF Transformers fallback) teacher extraction on Colab GPU with Drive checkpointing."""
    import pandas as pd

    drive = Path(drive_dir)
    shard_dir = drive / "checkpoints" / f"teacher_{output_tag}_shards"
    out_path = drive / "nlp" / f"teacher_annotations_{output_tag}.parquet"
    shard_dir.mkdir(parents=True, exist_ok=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df_rel = pd.read_parquet(releases_parquet)
    if "fetch_status" in df_rel.columns:
        df_rel = df_rel[df_rel["fetch_status"] != "http_transient_error"]
    df_rel = df_rel[df_rel["clean_narrative"].notna()].copy()
    peer_gazetteer = (
        build_universe_gazetteer(
            (str(r.get("entity_name") or ""), str(r.get("ticker") or ""))
            for r in df_rel[["entity_name", "ticker"]].drop_duplicates().to_dict("records")
        )
        if neuter_entities
        else None
    )

    done_accns: set[str] = set()
    existing_shards = sorted(shard_dir.glob("shard_*.parquet"))
    for sp in existing_shards:
        done_accns.update(pd.read_parquet(sp, columns=["accession_number"])["accession_number"].astype(str))
    shard_idx = len(existing_shards)

    pending = [r for r in df_rel.to_dict("records") if str(r["accession_number"]) not in done_accns]
    print(f"[teacher:{output_tag}] Done: {len(done_accns):,} | Remaining: {len(pending):,}")

    if not pending and out_path.exists():
        return out_path

    if pending:
        try:
            from vllm import LLM, SamplingParams  # type: ignore[import-not-found]

            llm = LLM(
                model=model_name,
                max_model_len=max_model_len,
                gpu_memory_utilization=gpu_memory_utilization,
                trust_remote_code=False,
            )
            tokenizer = llm.get_tokenizer()
            try:
                from vllm.sampling_params import GuidedDecodingParams  # type: ignore[import-not-found]

                guided = GuidedDecodingParams(json=build_deacs_guided_json_schema())
                sampling_params = SamplingParams(temperature=0.0, max_tokens=650, guided_decoding=guided)
            except Exception:
                sampling_params = SamplingParams(temperature=0.0, max_tokens=650)
            use_vllm = True
        except ImportError:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            print("[teacher] vLLM not installed; falling back to HuggingFace Transformers batched generation.")
            tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            hf_model = AutoModelForCausalLM.from_pretrained(
                model_name,
                device_map="auto",
                torch_dtype=torch.bfloat16,
            )
            hf_model.eval()
            use_vllm = False

        for start in range(0, len(pending), batch_size):
            chunk = pending[start : start + batch_size]
            prep_texts: list[str] = []
            prompts: list[str] = []

            for r in chunk:
                hist_names: tuple[str, ...] = ()
                raw_hist = r.get("all_historical_names_json")
                if raw_hist and isinstance(raw_hist, str):
                    try:
                        hist_names = tuple(str(x) for x in json.loads(raw_hist) if x)
                    except json.JSONDecodeError:
                        hist_names = ()
                src_txt = prepare_teacher_input_text(
                    str(r["clean_narrative"]),
                    entity_name=str(r.get("entity_name") or ""),
                    ticker=str(r.get("ticker") or ""),
                    neuter_entities=neuter_entities,
                    peer_gazetteer=peer_gazetteer,
                    historical_names=hist_names,
                )
                prep_texts.append(src_txt)
                msgs = [
                    {"role": "system", "content": TEACHER_SYSTEM_PROMPT},
                    {"role": "user", "content": f"EARNINGS RELEASE EXCERPT:\n{src_txt}"},
                ]
                prompts.append(
                    tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                )

            if use_vllm:
                outputs = llm.generate(prompts, sampling_params)
                raw_generations = [o.outputs[0].text for o in outputs]
            else:
                import torch

                raw_generations = []
                mini_bs = 8
                for m_start in range(0, len(prompts), mini_bs):
                    sub_p = prompts[m_start : m_start + mini_bs]
                    enc = tokenizer(
                        sub_p, return_tensors="pt", padding=True, truncation=True, max_length=max_model_len - 700
                    ).to(hf_model.device)
                    with torch.no_grad():
                        gen_ids = hf_model.generate(
                            **enc, max_new_tokens=650, do_sample=False, pad_token_id=tokenizer.pad_token_id
                        )
                    in_len = enc["input_ids"].shape[1]
                    for g in gen_ids:
                        raw_generations.append(tokenizer.decode(g[in_len:], skip_special_tokens=True))

            verified_rows = [
                parse_and_verify_teacher_json(
                    raw_out,
                    src_txt,
                    cik=str(r["cik"]),
                    accession=str(r["accession_number"]),
                )
                for r, src_txt, raw_out in zip(chunk, prep_texts, raw_generations)
            ]
            shard_file = shard_dir / f"shard_{shard_idx:05d}.parquet"
            pd.DataFrame(verified_rows).to_parquet(shard_file, compression="zstd", index=False)
            shard_idx += 1
            print(f"[teacher:{output_tag}] Saved shard {shard_idx} ({start + len(chunk):,}/{len(pending):,})")

    all_shards = sorted(shard_dir.glob("shard_*.parquet"))
    full_df = pd.concat([pd.read_parquet(s) for s in all_shards], ignore_index=True).drop_duplicates(
        subset=["accession_number"], keep="last"
    )
    full_df.to_parquet(out_path, compression="zstd", index=False)
    print(f"[teacher:{output_tag}] Consolidated {len(full_df):,} verified teacher rows -> {out_path}")
    return out_path

"""Annual Rolling Vintage `ChronoBERT-{Y-1}1231` Multi-Channel Student Extractor.

Eliminates pretraining AND distillation look-ahead leakage:
  - To predict on earnings releases published in calendar year `Y` (e.g. Y = 2018..2026),
    initializes strictly from `manelalab/chrono-bert-v1-{min(Y-1, 2024)}1231` (`ModernBERT`,
    149M params, 8,192 max context window, MIT license).
  - Trains exclusively on entity- and number-neutered press releases (`[FIRM]`, `[DATE]`,
    `[AMT]`, `[PCT]`) filed on or before `Dec 31 of year Y-1`.
  - Exports calibrated 7-channel attribution vectors `z_{j,t}`, overall document tone (`M4`),
    driver-quote embeddings (for `M6` segment routing), and 768-d release embeddings `h_{j,t}`
    (for `M6` null-space nuisance projection).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from earnings_readthrough.deacs_schema import DEACS_CHANNELS


def build_chronobert_student_module(repo_id: str, num_channels: int = 7) -> Any:
    """Construct PyTorch multi-head ModernBERT student module (lazy-imports torch/transformers)."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import AutoModel

    class ChronoBertDeacsStudent(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = AutoModel.from_pretrained(
                repo_id,
                torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
                attn_implementation="sdpa",
            )
            hidden = int(self.encoder.config.hidden_size)
            self.dropout = nn.Dropout(0.15)
            # 3-way direction logits {-1, 0, +1} mapped to indices {0, 1, 2} for each of the 7 channels
            self.dir_head = nn.Linear(hidden, num_channels * 3)
            self.prom_head = nn.Linear(hidden, num_channels)
            self.tone_head = nn.Linear(hidden, 1)

        def forward(self, input_ids: Any, attention_mask: Any) -> dict[str, Any]:
            out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
            last_h = out.last_hidden_state
            mask = attention_mask.unsqueeze(-1).to(last_h.dtype)
            pooled = (last_h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
            pooled_f32 = pooled.float()
            h_drop = self.dropout(pooled_f32)

            dir_logits = self.dir_head(h_drop).view(-1, num_channels, 3)
            prom_pred = torch.sigmoid(self.prom_head(h_drop))
            tone_pred = torch.tanh(self.tone_head(h_drop)).squeeze(-1)
            emb_norm = F.normalize(pooled_f32, p=2, dim=-1)
            return {
                "dir_logits": dir_logits,
                "prom_pred": prom_pred,
                "tone_pred": tone_pred,
                "embedding": emb_norm,
            }

    return ChronoBertDeacsStudent()


def compute_calibrated_channel_scores(
    dir_probs: list[list[float]],
    prom_vals: list[float],
    abstain_threshold: float = 0.35,
) -> list[float]:
    """Convert 3-class probabilities [P(-1), P(0), P(+1)] and prominence into signed scores in [-1, +1]."""
    scores: list[float] = []
    for probs, prom in zip(dir_probs, prom_vals):
        p_neg, p_zero, p_pos = probs[0], probs[1], probs[2]
        active_conf = 1.0 - p_zero
        if active_conf < abstain_threshold:
            scores.append(0.0)
        else:
            expected_dir = p_pos - p_neg
            scores.append(round(expected_dir * min(max(prom, 0.0), 1.0), 5))
    return scores


def train_and_infer_rolling_chronobert_colab(
    releases_parquet: str | Path,
    teacher_parquet: str | Path,
    drive_dir: str | Path,
    chronobert_template: str = "manelalab/chrono-bert-v1-{prev_year}1231",
    eval_start_year: int = 2018,
    max_length: int = 3072,
    batch_size: int = 8,
    grad_accum_steps: int = 4,
    epochs: int = 2,
    lr: float = 2e-5,
    abstain_threshold: float = 0.35,
    use_neutered_input: bool = True,
    output_tag: str = "masked",
) -> Path:
    """Rolling annual ChronoBERT training (strictly <= Y-1) & out-of-sample inference for year Y."""
    import numpy as np
    import pandas as pd
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoTokenizer

    drive = Path(drive_dir)
    ckpt_dir = drive / "checkpoints" / f"chronobert_{output_tag}_yearly"
    out_path = drive / "nlp" / f"student_predictions_{output_tag}.parquet"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df_rel = pd.read_parquet(releases_parquet)
    df_tch = pd.read_parquet(teacher_parquet)
    df = df_rel.merge(df_tch, on=["cik", "accession_number"], how="inner")
    text_col = "neutered_narrative" if use_neutered_input else "clean_narrative"
    df = df[df[text_col].notna()].copy()
    df["filing_year"] = df["filing_date"].str.slice(0, 4).astype(int)

    class ReleaseDataset(Dataset):
        def __init__(self, rows: list[dict[str, Any]]) -> None:
            self.rows = rows

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, idx: int) -> dict[str, Any]:
            r = self.rows[idx]
            dirs = [int(r[f"{c}_dir"]) + 1 for c in DEACS_CHANNELS]  # {-1,0,+1} -> {0,1,2}
            proms = [float(r[f"{c}_prom"]) for c in DEACS_CHANNELS]
            # Target tone proxy for M4 head: mean signed channel direction clamped to [-1, 1]
            net_tone = max(min(sum(int(r[f"{c}_dir"]) for c in DEACS_CHANNELS) / 3.0, 1.0), -1.0)
            return {
                "accession_number": str(r["accession_number"]),
                "cik": str(r["cik"]),
                "text": str(r[text_col]),
                "quotes_json": str(r.get("verified_quotes_json") or "{}"),
                "dirs": dirs,
                "proms": proms,
                "tone": net_tone,
            }

    device = "cuda" if torch.cuda.is_available() else "cpu"
    distinct_eval_years = sorted(y for y in df["filing_year"].unique() if int(y) >= eval_start_year)

    # Group 2025 and 2026 together under ChronoBERT-20241231 trained strictly on <= 2024!
    year_groups: list[tuple[int, list[int]]] = []
    post_2025 = [int(y) for y in distinct_eval_years if int(y) >= 2025]
    for y in distinct_eval_years:
        if int(y) < 2025:
            year_groups.append((int(y) - 1, [int(y)]))
    if post_2025:
        year_groups.append((2024, post_2025))

    for cutoff_yr, target_years in year_groups:
        yr_tag = f"cutoff{cutoff_yr}_eval{'_'.join(map(str, target_years))}"
        shard_out = ckpt_dir / f"preds_{yr_tag}.parquet"
        if shard_out.exists():
            print(f"[student] Skipping already-completed fold {yr_tag}")
            continue

        train_df = df[df["filing_year"] <= cutoff_yr]
        infer_df = df[df["filing_year"].isin(target_years)]
        if train_df.empty or infer_df.empty:
            continue

        repo_id = chronobert_template.format(prev_year=min(max(cutoff_yr, 1999), 2024))
        print(
            f"[student] Fold {yr_tag}: training {repo_id} on {len(train_df):,} pre-{cutoff_yr+1} releases "
            f"-> inferring on {len(infer_df):,} releases ..."
        )
        tokenizer = AutoTokenizer.from_pretrained(repo_id)
        model = build_chronobert_student_module(repo_id, num_channels=len(DEACS_CHANNELS)).to(device)

        def collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
            enc = tokenizer(
                [b["text"] for b in batch],
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            return {
                "accession_numbers": [b["accession_number"] for b in batch],
                "ciks": [b["cik"] for b in batch],
                "quotes_jsons": [b["quotes_json"] for b in batch],
                "input_ids": enc["input_ids"],
                "attention_mask": enc["attention_mask"],
                "dirs": torch.tensor([b["dirs"] for b in batch], dtype=torch.long),
                "proms": torch.tensor([b["proms"] for b in batch], dtype=torch.float32),
                "tone": torch.tensor([b["tone"] for b in batch], dtype=torch.float32),
            }

        train_rows = train_df.sort_values("filing_date").to_dict("records")
        # Hold out final 12% of pre-cutoff filings chronologically for temperature scaling
        n_cal = max(min(int(0.12 * len(train_rows)), 600), 1)
        fit_rows = train_rows[:-n_cal] if len(train_rows) > 20 else train_rows
        cal_rows = train_rows[-n_cal:]

        fit_loader = DataLoader(ReleaseDataset(fit_rows), batch_size=batch_size, shuffle=True, collate_fn=collate)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

        model.train()
        optimizer.zero_grad()
        for ep in range(epochs):
            total_loss = 0.0
            for step, batch in enumerate(fit_loader, start=1):
                ids = batch["input_ids"].to(device)
                mask = batch["attention_mask"].to(device)
                y_dir = batch["dirs"].to(device)
                y_prom = batch["proms"].to(device)
                y_tone = batch["tone"].to(device)

                out = model(ids, mask)
                loss_dir = F.cross_entropy(out["dir_logits"].reshape(-1, 3), y_dir.reshape(-1))
                loss_prom = F.mse_loss(out["prom_pred"], y_prom)
                loss_tone = F.mse_loss(out["tone_pred"], y_tone)
                loss = (loss_dir + 0.5 * loss_prom + 0.25 * loss_tone) / grad_accum_steps
                loss.backward()
                total_loss += float(loss.item()) * grad_accum_steps

                if step % grad_accum_steps == 0 or step == len(fit_loader):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    optimizer.zero_grad()
            print(f"  [student:{yr_tag}] epoch {ep+1}/{epochs} avg_loss={total_loss / max(len(fit_loader), 1):.4f}")

        # Temperature calibration on chronological pre-cutoff validation tail
        model.eval()
        temperature = 1.0
        if len(cal_rows) >= 10:
            cal_loader = DataLoader(ReleaseDataset(cal_rows), batch_size=batch_size * 2, collate_fn=collate)
            cal_logits_list, cal_targets_list = [], []
            with torch.no_grad():
                for cb in cal_loader:
                    co = model(cb["input_ids"].to(device), cb["attention_mask"].to(device))
                    cal_logits_list.append(co["dir_logits"].cpu())
                    cal_targets_list.append(cb["dirs"])
            all_l = torch.cat(cal_logits_list, dim=0).reshape(-1, 3)
            all_t = torch.cat(cal_targets_list, dim=0).reshape(-1)
            best_t, best_nll = 1.0, float("inf")
            for cand_t in (0.7, 0.85, 1.0, 1.15, 1.35, 1.6, 2.0):
                nll = float(F.cross_entropy(all_l / cand_t, all_t).item())
                if nll < best_nll:
                    best_nll, best_t = nll, cand_t
            temperature = best_t

        # Out-of-sample inference on target_years
        infer_loader = DataLoader(
            ReleaseDataset(infer_df.to_dict("records")), batch_size=batch_size * 2, collate_fn=collate
        )
        pred_records: list[dict[str, Any]] = []
        with torch.no_grad():
            for ib in infer_loader:
                io = model(ib["input_ids"].to(device), ib["attention_mask"].to(device))
                probs = torch.softmax(io["dir_logits"] / temperature, dim=-1).cpu().numpy()
                proms = io["prom_pred"].cpu().numpy()
                tones = io["tone_pred"].cpu().numpy()
                embs = io["embedding"].cpu().numpy()

                # Also encode concatenated active driver quotes for M6 segment routing
                quote_texts: list[str] = []
                has_q_flags: list[bool] = []
                for qj in ib["quotes_jsons"]:
                    qmap = json.loads(qj)
                    joined_q = " ".join(str(v) for v in qmap.values()).strip()
                    has_q_flags.append(bool(joined_q))
                    quote_texts.append(joined_q if joined_q else "no driver cited")
                q_enc = tokenizer(
                    quote_texts, padding=True, truncation=True, max_length=384, return_tensors="pt"
                ).to(device)
                q_out = model.encoder(**q_enc)
                q_mask = q_enc["attention_mask"].unsqueeze(-1).to(q_out.last_hidden_state.dtype)
                q_pool = (q_out.last_hidden_state * q_mask).sum(dim=1) / q_mask.sum(dim=1).clamp(min=1e-6)
                q_embs = F.normalize(q_pool.float(), p=2, dim=-1).cpu().numpy()

                for k, accn in enumerate(ib["accession_numbers"]):
                    ch_scores = compute_calibrated_channel_scores(
                        probs[k].tolist(), proms[k].tolist(), abstain_threshold=abstain_threshold
                    )
                    rec: dict[str, Any] = {
                        "accession_number": accn,
                        "cik": ib["ciks"][k],
                        "chronobert_repo": repo_id,
                        "temperature": temperature,
                        "student_tone": round(float(tones[k]), 5),
                        "release_embedding": np.round(embs[k], 5).tolist(),
                        "driver_span_embedding": np.round(q_embs[k], 5).tolist() if has_q_flags[k] else None,
                    }
                    for c_idx, cname in enumerate(DEACS_CHANNELS):
                        rec[f"stu_{cname}_score"] = ch_scores[c_idx]
                        rec[f"stu_{cname}_p_active"] = round(float(1.0 - probs[k][c_idx][1]), 5)
                    pred_records.append(rec)

        pd.DataFrame(pred_records).to_parquet(shard_out, compression="zstd", index=False)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    shards = sorted(ckpt_dir.glob("preds_*.parquet"))
    if shards:
        full_preds = pd.concat([pd.read_parquet(s) for s in shards], ignore_index=True).drop_duplicates(
            subset=["accession_number"], keep="last"
        )
        full_preds.to_parquet(out_path, compression="zstd", index=False)
        print(f"[student] Consolidated {len(full_preds):,} out-of-sample ChronoBERT predictions -> {out_path}")
    return out_path

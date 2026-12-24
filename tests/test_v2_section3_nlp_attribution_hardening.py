"""Round 3 (Section 3) Regression Suite: Scoped Window Attribution, De-Identification, Blind Annotation & Frozen Pre-2022 NLP.

Verifies every item `S3-01` through `S3-10` from the Round 3 surgical hardening plan:
  1. `S3-01`: HTML `<P>line1\\nline2</P>` soft-wrap collapsing (preserving `<pre>` and tagless plain text)
     and plain-text continuation line unwrapping with 100% exact `prose[char_start:char_end] == center_sentence`.
  2. `S3-02`: 5-way scope filtering (blocking third-person firm-named guidance, full-year & prior-year
     flashbacks, Non-GAAP methodology definitions, margin-% of Net Sales lines, pure adjusted-only revenue
     lines, and bare verb-less section headers while retaining realized backward-looking guidance comparisons).
  3. `S3-03`: Pre-2022 Track A encoder vintage guard (`validate_track_a_encoder_vintage`), clause-targeted
     polarity invariance on Caterpillar Q3 2019 in `MultiLabelDCFWindowHeads`, optional learned polarity heads
     (`train_dirs_dcf`), and content-token mean pooling excluding `[CLS]`, `[SEP]`, and `[PAD]`.
  4. `S3-04`: WordPiece-clean `[YEAR]` and `[AMT]` spacing, broadened executive attribution masking (`Haviv Ilan`,
     `Dr. Lisa Su`), `[PRODUCT]` trademark masking (`Instinct™`, `EPYC™`, `Ensure®`, `da Vinci`, `FreeStyle Libre`),
     and `historical_names` forwarding in `prepare_teacher_input_text`.
  5. `S3-05` & `S3-07`: Aspirational `C` blocking (`onsemi`), 6-token non-event negation (`ISRG`), `Allison Transmission`
     Q2 2019 `D + C` coexistence + intra-sentence `On-Highway` vs. `Off-Highway` `has_mixed_segment_scope`,
     and `Terex` Q3 2019 softening industrial demand capture.
  6. `S3-06`: Era-availability-aware disjoint CIK splits (`0` overlap across train/dev/audit), CSV/JSON
     annotation sheet loading (`load_annotated_window_sheet`), full de-identified release context in
     `audit_100_releases_blind.csv`, and release-level Gate-3 `P/R/F1/kappa` scoring (`evaluate_blind_100_release_audit`).
  7. `S3-08` & `S3-09`: Full-document `commentary_basis_differs_from_gaap` detection (`Delta`), Non-GAAP
     methodology tail stripping + 3-word negation in Loughran-McDonald sentiment, and `primary_source_basis_differs`
     propagation into `attach_v2_attribution_signals_to_panel` and `TrainingFoldPreprocessor`.
"""

from __future__ import annotations

import csv
from datetime import date
import json
from pathlib import Path
import tempfile
import unittest

from earnings_readthrough.entity_neuterer import build_universe_gazetteer, neuter_release_text
from earnings_readthrough.ex99_parser import parse_complete_8k_release, parse_html_document_structured
from earnings_readthrough.models.revision_ladder import (
    TrainingFoldPreprocessor,
    attach_v2_attribution_signals_to_panel,
)
from earnings_readthrough.nlp.annotation_workflow import (
    build_outcome_blind_annotation_bundles,
    evaluate_blind_100_release_audit,
    export_annotation_csv_sheets,
    load_annotated_window_sheet,
)
from earnings_readthrough.nlp.dictionary_attribution import extract_release_attribution_dictionary_v2
from earnings_readthrough.nlp.dictionary_deacs import score_dictionary_deacs_map
from earnings_readthrough.nlp.frozen_encoder_window import (
    MultiLabelDCFWindowHeads,
    mean_pool_content_tokens_exclude_special,
    validate_track_a_encoder_vintage,
)
from earnings_readthrough.nlp.sentiment_lm import (
    score_loughran_mcdonald_sentiment,
    strip_non_gaap_methodology_tail,
)
from earnings_readthrough.nlp.teacher_vllm import prepare_teacher_input_text
from earnings_readthrough.nlp.window_segmenter import (
    build_release_evidence_windows,
    split_sentences_with_offsets,
)


class TestV2Section3NLPAttributionHardening(unittest.TestCase):
    def test_s3_01_html_soft_wrap_and_plain_text_unwrapping_preserve_exact_offsets(self) -> None:
        raw_alsn_html = """
        <html><body>
        <P STYLE="font-size:10pt">INDIANAPOLIS, July&nbsp;31, 2019 &#150; Allison Transmission Holdings Inc. (NYSE: ALSN),
        the largest global provider of commercial duty\nfully-automatic transmissions, today reported net sales for the second
        quarter of $737&nbsp;million, a 4&nbsp;percent increase from the same period in 2018. The increase in net sales was
        principally driven by higher demand in the North\nAmerica <FONT STYLE="white-space:nowrap">On-Highway</FONT> and
        Outside North America <FONT STYLE="white-space:nowrap">Off-Highway</FONT> end markets partially offset by lower demand
        in the North America\n<FONT STYLE="white-space:nowrap">Off-Highway</FONT> and Service Parts end markets.</P>
        <PRE>Line A preserved\nLine B preserved</PRE>
        </body></html>
        """
        doc = parse_html_document_structured(raw_alsn_html)
        self.assertIn("Line A preserved\nLine B preserved", doc.prose_narrative)

        wins = build_release_evidence_windows(
            doc.prose_narrative,
            accession_number="0001411207-19-000033",
            entity_name="Allison Transmission Holdings Inc.",
            ticker="ALSN",
            period_end=date(2019, 6, 30),
        )
        elig = [w for w in wins if w.is_eligible_sales_window]
        self.assertTrue(
            any("principally driven by higher demand" in w.center_sentence and "partially offset by lower demand" in w.center_sentence for w in elig),
            f"Expected intact wrapped sentence in {[w.center_sentence for w in elig]}",
        )
        for w in wins:
            self.assertEqual(doc.prose_narrative[w.char_start : w.char_end], w.center_sentence)

        # Tagless plain-text soft-wrap unwrapping must also preserve exact slice equality
        plain_wrapped = (
            "Second quarter 2024 net sales increased 11 percent to $1.4 billion,\n"
            "driven by stronger customer demand across industrial end markets.\n\n"
            "Operating cash flow was $320 million for the quarter."
        )
        spans = split_sentences_with_offsets(plain_wrapped)
        self.assertEqual(len(spans), 2)
        for s_idx, e_idx, sent in spans:
            self.assertEqual(plain_wrapped[s_idx:e_idx], sent)
        self.assertIn("driven by stronger customer demand", spans[0][2])

    def test_s3_02_five_way_scope_leak_exclusions_and_realized_guidance_retention(self) -> None:
        prose = "\n".join(
            [
                "Third Quarter 2024 Revenue Summary",
                "Consistent with our guidance, we generated record second quarter 2024 revenue of $5.4 billion, up 8% year-over-year on strong customer demand.",
                "Reported net sales increased 8.2%, or 9.6% on an organic basis, driven by higher hospital procedure volumes.",
                "Abbott projects full-year 2025 organic sales growth of 7.5% to 8.5%.",
                "For the third quarter of 2024, AMD expects revenue to be approximately $6.7 billion, plus or minus $300 million.",
                "Forecasting third quarter 2024 net sales in the range of $4.1 billion to $4.3 billion.",
                "During the first quarter of 2023, customer procedure volume increased 12% in Europe.",
                "Full-year 2024 net sales increased 9% to $42.0 billion.",
                "2In the full-year 2024, total worldwide sales were $41.950 billion.",
                "In addition, non- GAAP revenue is an important component of management's internal performance measurement.",
                "Such factors include, but are not limited to: weakening of economic conditions, or the anticipation thereof, that could adversely affect the level of demand for our products.",
                "Adjusted EBITDA of $308 million, 42% of Net Sales, increased 6% year-over-year.",
                "Adjusted operating revenue excluding third-party refinery sales was $15.4 billion.",
                "Adjusted net sales exclude the impact of foreign currency translation and acquisition amortization.",
                "About onsemi",
                "With a focus on automotive and industrial end-markets, the company is accelerating change in megatrends such as vehicle electrification and is a Fortune 500 company.",
            ]
        )
        wins = build_release_evidence_windows(
            prose,
            accession_number="0000001800-24-000099",
            entity_name="Abbott Laboratories",
            ticker="ABT",
            historical_names=("Advanced Micro Devices, Inc.", "AMD"),
            period_end=date(2024, 6, 30),
        )
        by_text = {w.center_sentence: w for w in wins}

        # Bare header excluded
        self.assertFalse(by_text["Third Quarter 2024 Revenue Summary"].is_eligible_sales_window)

        # Realized backward-looking guidance comparison & dual-basis operational sales retained
        w_realized = by_text[
            "Consistent with our guidance, we generated record second quarter 2024 revenue of $5.4 billion, up 8% year-over-year on strong customer demand."
        ]
        self.assertTrue(w_realized.is_eligible_sales_window)
        self.assertEqual(w_realized.period_scope, "current_quarter")

        w_dual = by_text[
            "Reported net sales increased 8.2%, or 9.6% on an organic basis, driven by higher hospital procedure volumes."
        ]
        self.assertTrue(w_dual.is_eligible_sales_window)

        # All forward guidance, historical/FY flashbacks, margin-% of Net Sales, pure adjusted-only, and Non-GAAP definitions excluded
        for blocked_sent, expected_period in (
            ("Abbott projects full-year 2025 organic sales growth of 7.5% to 8.5%.", "forward_outlook"),
            ("For the third quarter of 2024, AMD expects revenue to be approximately $6.7 billion, plus or minus $300 million.", "forward_outlook"),
            ("Forecasting third quarter 2024 net sales in the range of $4.1 billion to $4.3 billion.", "forward_outlook"),
            ("During the first quarter of 2023, customer procedure volume increased 12% in Europe.", "ytd_or_full_year"),
            ("Full-year 2024 net sales increased 9% to $42.0 billion.", "ytd_or_full_year"),
        ):
            self.assertFalse(by_text[blocked_sent].is_eligible_sales_window, blocked_sent)
            self.assertEqual(by_text[blocked_sent].period_scope, expected_period)

        for blocked_metric_sent, expected_metric in (
            ("Adjusted EBITDA of $308 million, 42% of Net Sales, increased 6% year-over-year.", "non_sales"),
            ("Adjusted operating revenue excluding third-party refinery sales was $15.4 billion.", "adjusted_or_organic_sales"),
            ("Adjusted net sales exclude the impact of foreign currency translation and acquisition amortization.", "non_sales"),
            ("In addition, non- GAAP revenue is an important component of management's internal performance measurement.", "non_sales"),
            ("With a focus on automotive and industrial end-markets, the company is accelerating change in megatrends such as vehicle electrification and is a Fortune 500 company.", "non_sales"),
            ("Such factors include, but are not limited to: weakening of economic conditions, or the anticipation thereof, that could adversely affect the level of demand for our products.", "non_sales"),
        ):
            self.assertFalse(by_text[blocked_metric_sent].is_eligible_sales_window, blocked_metric_sent)
            self.assertEqual(by_text[blocked_metric_sent].metric_scope, expected_metric)
        self.assertFalse(by_text["2In the full-year 2024, total worldwide sales were $41.950 billion."].is_eligible_sales_window)

        rel = extract_release_attribution_dictionary_v2(
            prose,
            cik="0000001800",
            accession_number="0000001800-24-000099",
            headline_yoy_growth_pp=8.2,
            entity_name="Abbott Laboratories",
            ticker="ABT",
            period_end=date(2024, 6, 30),
        )
        self.assertEqual(rel.has_adjusted_basis_attribution, 1)
        self.assertGreater(rel.D_score, 0.0)

    def test_s3_03_frozen_encoder_vintage_guard_clause_polarity_learned_dir_heads_and_content_pooling(self) -> None:
        # 1. Track A pre-2022 vintage guard
        validate_track_a_encoder_vintage("yiyanghkust/finbert-pretrain", "5b0dae1")
        validate_track_a_encoder_vintage("manelalab/chrono-bert-v1-20201231", None)
        with self.assertRaises(ValueError):
            validate_track_a_encoder_vintage("manelalab/chrono-bert-v1-20231231", None)
        with self.assertRaises(ValueError):
            validate_track_a_encoder_vintage("Qwen/Qwen2.5-32B-Instruct-AWQ", None)
        with self.assertRaises(ValueError):
            validate_track_a_encoder_vintage("yiyanghkust/finbert-pretrain", "main")

        # 2. Caterpillar Q3 2019 polarity invariance inside MultiLabelDCFWindowHeads
        cat_prose = (
            "Third-quarter 2019 sales and revenues declined 6% to $12.8 billion as dealers reduced inventories "
            "by $400 million, while end-user demand increased across construction industries."
        )
        cat_wins = build_release_evidence_windows(
            cat_prose,
            accession_number="0000018230-19-000266",
            entity_name="Caterpillar Inc.",
            ticker="CAT",
            period_end=date(2019, 9, 30),
        )
        # Train synthetic 4-d embeddings where dim 0 triggers D and dim 2 triggers F, plus learned polarity heads
        tr_embs = [
            [2.0, -1.0, -1.0, 1.0],
            [2.2, -1.0, -1.0, 1.2],
            [1.9, -1.0, -1.0, -1.2],
            [2.1, -1.0, -1.0, -1.4],
            [-1.0, 2.0, -1.0, 1.0],
            [-1.0, -1.0, 2.0, -1.0],
        ]
        tr_lbls = [(1, 0, 0), (1, 0, 0), (1, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
        tr_dirs = [(1, 0, 0), (1, 0, 0), (-1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, 0, -1)]
        heads = MultiLabelDCFWindowHeads(l2_penalty=0.1).fit_and_calibrate(
            tr_embs,
            tr_lbls,
            tr_embs,
            tr_lbls,
            train_dirs_dcf=tr_dirs,
        )
        self.assertIsNotNone(heads.dir_head_D)

        elig_cat = [w for w in cat_wins if w.is_eligible_sales_window]
        self.assertEqual(len(elig_cat), 1)
        rel_cat = heads.score_release_from_window_embeddings(
            cik="0000018230",
            accession_number="0000018230-19-000266",
            all_windows=cat_wins,
            elig_window_embs=[[2.5, -1.5, -1.5, -1.5]],
            headline_yoy_growth_pp=-5.6,
        )
        # Positive end-user demand (+1) on negative headline sales (-5.6%) MUST be offsetting, NOT concordant D_score!
        self.assertEqual(rel_cat.D_score, 0.0)
        self.assertEqual(rel_cat.has_offsetting_driver, 1)
        self.assertGreater(rel_cat.offsetting_D_score, 0.0)
        self.assertEqual(rel_cat.offsetting_span_text, elig_cat[0].center_sentence)

        # Neutral-verb sentence falls back cleanly to learned dir_head_D
        neutral_prose = "Second-quarter net sales of $420 million reflected regional customer account patterns."
        neutral_wins = build_release_evidence_windows(neutral_prose, accession_number="acc_neut")
        self.assertEqual(sum(1 for w in neutral_wins if w.is_eligible_sales_window), 1)
        rel_pos_dir = heads.score_release_from_window_embeddings(
            cik="0001",
            accession_number="acc_neut",
            all_windows=neutral_wins,
            elig_window_embs=[[2.5, -1.0, -1.0, 2.5]],
            headline_yoy_growth_pp=4.0,
        )
        self.assertGreater(rel_pos_dir.D_score, 0.0)

        # 3. Content-token mean pooling excludes [CLS], [SEP], and [PAD] when torch is installed
        try:
            import torch

            # Sequence of 4 tokens: [CLS] (huge sentinel 999), tok1 ([1, 0]), tok2 ([1, 0]), [SEP] (huge sentinel -999)
            hidden = torch.tensor([[[999.0, 999.0], [3.0, 4.0], [3.0, 4.0], [-999.0, -999.0]]])
            attn = torch.tensor([[1, 1, 1, 1]])
            spec = torch.tensor([[1, 0, 0, 1]])
            pooled = mean_pool_content_tokens_exclude_special(hidden, attn, spec)
            self.assertAlmostEqual(float(pooled[0, 0]), 0.6, places=5)
            self.assertAlmostEqual(float(pooled[0, 1]), 0.8, places=5)
        except ImportError:
            pass

    def test_s3_04_wordpiece_clean_neutering_exec_titles_and_product_trademarks(self) -> None:
        gaz = build_universe_gazetteer(
            [
                ("Texas Instruments Incorporated", "TXN"),
                ("Advanced Micro Devices, Inc.", "AMD"),
                ("Abbott Laboratories", "ABT"),
                ("Intuitive Surgical, Inc.", "ISRG"),
            ]
        )
        sample = (
            "WESTPORT, Conn., Oct. 30, 2019 -- Texas Instruments Incorporated (NASDAQ: TXN) today announced "
            "third quarter 2019 income of $82.4 million, or $1.14 per share, on net sales of $1,024.6 million. "
            "Regarding performance, Haviv Ilan, TI's president and CEO, made the following comments: "
            "\"We saw strong adoption of AMD Instinct™ GPUs, EPYC™ processors, Ensure®, FreeStyle Libre, and da Vinci surgical systems,\" "
            "said AMD Chair and CEO Dr. Lisa Su."
        )
        neutered = neuter_release_text(
            sample,
            entity_name="Texas Instruments Incorporated",
            ticker="TXN",
            entity_aliases=("TI",),
            header_sample=sample,
            peer_gazetteer=gaz,
            mask_numbers=True,
        )
        self.assertIn("third quarter [YEAR] income", neutered)
        self.assertIn("or [AMT] per share", neutered)
        self.assertNotIn("quarter[YEAR]", neutered)
        self.assertNotIn("[AMT]per", neutered)
        for forbidden in ("Haviv", "Ilan", "Lisa Su", "Instinct", "EPYC", "Ensure", "FreeStyle Libre", "da Vinci"):
            self.assertNotIn(forbidden, neutered)
        # Generic product/economic nouns remain unmasked
        for preserved in ("GPUs", "processors", "surgical systems"):
            self.assertIn(preserved, neutered)

        # Teacher input text also masks historical entity aliases cleanly while preserving numbers
        tch_txt = prepare_teacher_input_text(
            "Becton, Dickinson and Company reported Q2 2024 revenue growth of 5.2% driven by hospital demand.",
            entity_name="BECTON DICKINSON & CO",
            ticker="BDX",
            historical_names=("Becton, Dickinson and Company",),
        )
        self.assertNotIn("Becton", tch_txt)
        self.assertNotIn("Dickinson", tch_txt)
        self.assertIn("5.2%", tch_txt)

    def test_s3_05_and_s3_07_industrial_attribution_aspirational_c_block_negation_and_alsn_coexistence(self) -> None:
        # 1. onsemi Q2 2024 aspirational market-share strategy must NOT fire realized C_score
        on_prose = (
            "Second quarter 2024 revenue was $1,735.2 million, down 17 percent year-over-year. "
            "As reflected by our recent supply agreement, we remain dedicated to driving growth through market share gains "
            "and doubling down on strategic investments across automotive silicon carbide."
        )
        on_rel = extract_release_attribution_dictionary_v2(
            on_prose,
            cik="0001097864",
            accession_number="0001097864-24-000100",
            headline_yoy_growth_pp=-17.1,
            entity_name="ON Semiconductor Corporation",
            ticker="ON",
            period_end=date(2024, 6, 30),
        )
        self.assertEqual(on_rel.C_score, 0.0)

        # 2. ISRG Q2 2024 6-token non-event negation ("did not reflect any noticeable procedure volume disruptions")
        isrg_prose = (
            "Second quarter 2024 revenue increased 14% to $2.01 billion driven by higher procedure volume. "
            "Second quarter 2024 revenue growth did not reflect any noticeable procedure volume disruptions or supply shortages."
        )
        isrg_rel = extract_release_attribution_dictionary_v2(
            isrg_prose,
            cik="0001035267",
            accession_number="0001035267-24-000050",
            headline_yoy_growth_pp=14.5,
            entity_name="Intuitive Surgical, Inc.",
            ticker="ISRG",
            period_end=date(2024, 6, 30),
        )
        self.assertGreater(isrg_rel.D_score, 0.0)
        self.assertEqual(isrg_rel.F_score, 0.0)

        # 3. Allison Transmission Q2 2019 multi-label D + C coexistence + intra-sentence On-Highway vs Off-Highway contrast
        alsn_prose = (
            "Allison Transmission today reported net sales for the second quarter of $737 million, a 4 percent increase from the same period in 2018. "
            "The increase in net sales was principally driven by higher demand in the North America On-Highway and Outside North America Off-Highway end markets "
            "partially offset by lower demand in the North America Off-Highway end market. "
            "North America On-Highway net sales increased 10 percent from the same period in 2018 principally driven by market share gains in Class 4/5 trucks."
        )
        alsn_rel = extract_release_attribution_dictionary_v2(
            alsn_prose,
            cik="0001411207",
            accession_number="0001411207-19-000033",
            headline_yoy_growth_pp=3.66,
            entity_name="Allison Transmission Holdings Inc.",
            ticker="ALSN",
            period_end=date(2019, 6, 30),
        )
        self.assertGreater(alsn_rel.D_score, 0.0)
        self.assertGreater(alsn_rel.C_score, 0.0)
        self.assertEqual(alsn_rel.has_offsetting_driver, 1)
        self.assertGreater(alsn_rel.offsetting_D_score, 0.0)
        self.assertEqual(alsn_rel.has_mixed_segment_scope, 1)
        self.assertEqual(
            alsn_prose[alsn_rel.offsetting_char_range[0] : alsn_rel.offsetting_char_range[1]],
            alsn_rel.offsetting_span_text,
        )

        # 4. Terex Q3 2019 softening industrial demand capture
        tex_prose = (
            "Global net sales of $1,024.6 million decreased 6.8% compared to Q3 2018 as we operate in a softening "
            "environment for industrial equipment and lower demand across major markets."
        )
        tex_rel = extract_release_attribution_dictionary_v2(
            tex_prose,
            cik="0000097216",
            accession_number="0000097216-19-000220",
            headline_yoy_growth_pp=-6.75,
            entity_name="Terex Corporation",
            ticker="TEX",
            period_end=date(2019, 9, 30),
        )
        self.assertGreater(tex_rel.D_score, 0.0)

    def test_s3_06_era_aware_disjoint_splits_csv_loader_and_blind_100_release_gate3_scorer(self) -> None:
        # Build synthetic corpus where CIKs 100..119 only have 2020-2021 filings (ineligible for 2011-2019 annotation!)
        # while CIKs 200..214 have 2016-2017 & 2018-2019 filings.
        rows = []
        for idx in range(100, 120):
            rows.append(
                {
                    "cik": f"0000000{idx}",
                    "ticker": f"LATE{idx}",
                    "entity_name": f"Late Era Corp {idx}",
                    "accession_number": f"acc-late-{idx}",
                    "filing_date": "2021-05-01",
                    "matched_period_end": "2021-03-31",
                    "clean_narrative": "First quarter 2021 revenue increased 12% driven by strong customer demand across industrial markets.",
                }
            )
        for idx in range(200, 218):
            for yr, pe in (("2016-08-01", "2016-06-30"), ("2017-08-01", "2017-06-30"), ("2018-08-01", "2018-06-30")):
                rows.append(
                    {
                        "cik": f"0000000{idx}",
                        "ticker": f"HIST{idx}",
                        "entity_name": f"Hist Machinery {idx}",
                        "accession_number": f"acc-hist-{idx}-{yr[:4]}",
                        "filing_date": yr,
                        "matched_period_end": pe,
                        "clean_narrative": (
                            "Second quarter net sales increased 9% to $650 million driven by strong customer demand "
                            "and market share gains against competing manufacturers. "
                            "Non-GAAP Financial Measures: Adjusted EBITDA excludes restructuring, impairment, and litigation losses."
                        ),
                    }
                )

        bundle = build_outcome_blind_annotation_bundles(
            rows, train_window_budget=6, dev_window_budget=2, audit_release_budget=3
        )
        self.assertGreater(len(bundle["train_windows"]), 0)
        self.assertGreater(len(bundle["dev_windows"]), 0)
        self.assertEqual(len(bundle["audit_releases"]), 3)
        for ar in bundle["audit_releases"]:
            self.assertTrue(ar["neutered_full_release_text"])
            self.assertNotIn("Hist Machinery", ar["neutered_full_release_text"])

        with tempfile.TemporaryDirectory() as tmpd:
            tmp_p = Path(tmpd)
            exported = export_annotation_csv_sheets(bundle, tmp_p)

            # Fill human labels in train_1200_windows_blind.csv and verify load_annotated_window_sheet
            tr_csv = exported["train_windows"]
            with tr_csv.open("r", newline="", encoding="utf-8") as f:
                tr_rows = list(csv.DictReader(f))
            for r in tr_rows:
                r["label_D_0_1"] = "1"
                r["label_D_dir_neg1_0_pos1"] = "1"
                r["label_C_0_1"] = "1"
                r["label_C_dir_neg1_0_pos1"] = "1"
                r["label_F_0_1"] = "0"
                r["label_F_dir_neg1_0_pos1"] = "0"
            with tr_csv.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(tr_rows[0].keys()))
                writer.writeheader()
                writer.writerows(tr_rows)

            loaded_tr = load_annotated_window_sheet(tr_csv)
            self.assertEqual(len(loaded_tr), len(tr_rows))
            self.assertEqual(loaded_tr[0]["D_label"], 1)
            self.assertEqual(loaded_tr[0]["D_dir"], 1)

            # Fill audit_100_releases_blind.csv and audit_20_second_reader_blind.csv and score Gate 3
            au_csv = exported["audit_releases"]
            r2_csv = exported["audit_second_reader"]
            key_map = json.loads(exported["blind_audit_key"].read_text(encoding="utf-8"))

            with au_csv.open("r", newline="", encoding="utf-8") as f:
                au_rows = list(csv.DictReader(f))
            for i, r in enumerate(au_rows):
                r["release_D_0_1"] = "1"
                r["release_C_0_1"] = "1" if i < 2 else "0"
                r["release_F_0_1"] = "0"
                r["exact_supporting_window_id"] = "w001"
                r["missed_evidence_in_full_release_0_1"] = "0"
            with au_csv.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(au_rows[0].keys()))
                writer.writeheader()
                writer.writerows(au_rows)

            with r2_csv.open("r", newline="", encoding="utf-8") as f:
                r2_rows = list(csv.DictReader(f))
            for r in r2_rows:
                r["release_D_0_1"] = "1"
                r["release_C_0_1"] = "1"
                r["release_F_0_1"] = "0"
            if r2_rows:
                with r2_csv.open("w", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=list(r2_rows[0].keys()))
                    writer.writeheader()
                    writer.writerows(r2_rows)

            preds_by_acc = {
                acc: {
                    "enc_D_raw_max": 0.85,
                    "enc_C_raw_max": 0.80 if idx < 2 else 0.0,
                    "enc_F_raw_max": 0.0,
                    "dict_D_raw_max": 0.75,
                    "dict_C_raw_max": 0.70 if idx < 2 else 0.0,
                    "dict_F_raw_max": 0.0,
                }
                for idx, acc in enumerate(key_map.values())
            }
            rep = evaluate_blind_100_release_audit(
                au_csv,
                preds_by_acc,
                key_map,
                dict_predictions_by_accession=preds_by_acc,
                second_reader_csv_path=r2_csv,
            )
            self.assertEqual(rep["releases_audited"], 3)
            self.assertEqual(rep["primary_model_release_metrics"]["D"]["f1"], 1.0)
            self.assertEqual(rep["primary_model_release_metrics"]["C"]["f1"], 1.0)
            self.assertEqual(rep["missed_evidence_rate"], 0.0)
            self.assertEqual(rep["gate3_ready_counts"]["blind_audit_D_tp"], 3)

    def test_s3_08_and_s3_09_footnote_clean_lm_tone_and_basis_differs_propagation(self) -> None:
        # 1. Late-document Delta-style Non-GAAP adjustment disclosure beyond char 8,000 sets commentary_basis_differs_from_gaap
        filler = "Strong summer travel demand and record premium revenue growth across domestic hubs. " * 115
        dal_html = (
            f"<html><body><p>ATLANTA, July 11, 2024 -- {filler}</p>"
            "<p>June quarter results have been adjusted primarily for the third-party refinery sales.</p>"
            "</body></html>"
        )
        parsed = parse_complete_8k_release(dal_html, period_end=date(2024, 6, 30), entity_name="Delta Air Lines, Inc.", ticker="DAL")
        self.assertTrue(parsed.commentary_basis_differs_from_gaap)

        # 2. Non-GAAP reconciliation footnote stripping prevents negative accounting terms from inverting positive operational tone
        pos_release_with_heavy_non_gaap_tail = (
            "Second quarter net sales achieved strong growth and improved profitability across global markets, "
            "and operations were not adversely affected by regional weather.\n\n"
            "Non-GAAP Financial Measures\n"
            "Management supplements GAAP results with non-GAAP measures that exclude impairment, restructuring, "
            "litigation, penalties, losses, write-downs, defaults, claims, termination, and adverse tax charges."
        )
        stripped = strip_non_gaap_methodology_tail(pos_release_with_heavy_non_gaap_tail)
        self.assertNotIn("write-downs", stripped)
        sent = score_loughran_mcdonald_sentiment(pos_release_with_heavy_non_gaap_tail)
        self.assertGreater(sent["lm_net_sentiment"], 0.0)
        self.assertEqual(sent["lm_neg_pct"], 0.0)

        deacs_map = score_dictionary_deacs_map(pos_release_with_heavy_non_gaap_tail)
        self.assertEqual(deacs_map["dict_c6_inorganic_accounting_wedge_score"], 0.0)

        # 3. primary_source_basis_differs propagates cleanly through attach_v2_attribution_signals_to_panel -> TrainingFoldPreprocessor
        panel_rows = [
            {
                "row_id": "T1_2024Q2",
                "cik": "0001",
                "sic2": 36,
                "sic3": 367,
                "calendar_quarter": "2024Q2",
                "period_end": "2024-06-30",
                "b_target_pp": 5.0,
                "y_target_pp": 7.0,
                "r_target_revision_pp": 2.0,
                "primary_source_8k_accession": "acc-src-1",
                "primary_source_yoy_pp": 6.9,
                "primary_source_surprise_pp": -0.8,
                "primary_source_cosine": 0.42,
                "primary_source_basis_differs": 0,
            }
        ]
        nlp_map = {
            "acc-src-1": {
                "commentary_basis_differs_from_gaap": 1,
                "D_score": 0.72,
                "C_score": 0.0,
                "F_score": 0.0,
                "lm_net_sentiment": 0.02,
            }
        }
        enriched = attach_v2_attribution_signals_to_panel(panel_rows, nlp_map)
        self.assertEqual(enriched[0]["primary_source_basis_differs"], 1)

        prep = TrainingFoldPreprocessor().fit(enriched)
        vecs = prep.build_model_vectors(enriched[0])
        # Verify the binary basis-differs indicator (slot len(x_n) + 5) is active inside Model A and Model G
        basis_slot = len(vecs["n"]) + 5
        self.assertEqual(vecs["a"][basis_slot], 1.0)
        self.assertEqual(vecs["g"][basis_slot], 1.0)


if __name__ == "__main__":
    unittest.main()

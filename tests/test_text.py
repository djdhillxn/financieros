"""Hiding names, finding the stated reasons, the review sets and the trained text model."""

import csv
from datetime import date
import json
from pathlib import Path
import random
import tempfile
from unittest import mock
import unittest

from earnings_readthrough import text_models
from earnings_readthrough.annotation import (
    build_outcome_blind_annotation_bundles, evaluate_blind_100_release_audit, export_annotation_csv_sheets,
    load_annotated_window_sheet,
)
from earnings_readthrough.evidence import (
    _load_v2_nlp_map, attach_v2_attribution_signals_to_panel, build_release_evidence_windows,
    extract_release_attribution_dictionary_v2, score_dictionary_deacs_channels, score_dictionary_deacs_map,
    score_loughran_mcdonald_sentiment, split_sentences_with_offsets, strip_non_gaap_methodology_tail,
)
from earnings_readthrough.filings import parse_html_document_structured
from earnings_readthrough.masking import build_universe_gazetteer, neuter_release_text
from earnings_readthrough.models import TrainingFoldPreprocessor
from earnings_readthrough.revenue import parse_complete_8k_release
from earnings_readthrough.text_models import (
    MultiLabelDCFWindowHeads, build_deacs_guided_json_schema, build_length_sorted_batch_indices,
    compute_calibrated_channel_scores, compute_per_channel_class_weights,
    mean_pool_content_tokens_exclude_special, parse_and_verify_teacher_json, prepare_teacher_input_text,
    validate_track_a_encoder_vintage,
)


class MaskingTests(unittest.TestCase):
    def test_brands_tickers_people_cities_and_peers(self):
        """`United Airlines` is hidden but `United States` is not, and the tickers ON and NOW never touch ordinary words."""
        gaz = build_universe_gazetteer(
            [
                ("MICROSOFT CORP", "MSFT"),
                ("DELTA AIR LINES, INC.", "DAL"),
                ("CHIPOTLE MEXICAN GRILL INC", "CMG"),
            ]
        )
        # 1) United Airlines masks "United" & "United Airlines" while keeping "United States" intact
        ual_txt = (
            "CHICAGO, July 17, 2024 -- United Airlines (UAL) reported strong demand across the United States "
            "after a CrowdStrike outage impacted rival Delta Air Lines, said CEO Scott Kirby. "
            "Contact media.relations@united.com or visit ir.united.com."
        )
        n_ual = neuter_release_text(
            ual_txt,
            entity_name="United Airlines Holdings, Inc.",
            ticker="UAL",
            peer_gazetteer=gaz,
            mask_numbers=True,
        )
        self.assertIn("United States", n_ual)
        self.assertNotIn("United Airlines", n_ual)
        self.assertNotIn("UAL", n_ual)
        self.assertNotIn("Delta", n_ual)
        self.assertNotIn("CrowdStrike", n_ual)
        self.assertNotIn("Scott Kirby", n_ual)
        self.assertNotIn("CHICAGO", n_ual)
        self.assertNotIn("united.com", n_ual)
        self.assertIn("[OTHER_FIRM]", n_ual)
        self.assertIn("[EXEC]", n_ual)
        self.assertIn("[CITY]", n_ual)

        # 2) Ambiguous English-word tickers ("ON", "NOW") never corrupt lowercase/uppercase prose words
        on_txt = (
            "SCOTTSDALE, Ariz., – July 29, 2024 – onsemi (the “Company”) (Nasdaq: ON) reported results "
            "on a GAAP basis. We now expect demand to stabilize on improved inventory."
        )
        n_on = neuter_release_text(on_txt, entity_name="ON SEMICONDUCTOR CORP", ticker="ON")
        self.assertNotIn("onsemi", n_on.lower())
        self.assertNotIn("Nasdaq: ON", n_on)
        self.assertIn("on a GAAP basis", n_on)
        self.assertIn("We now expect", n_on)

        # 3) SEC apostrophe-stripped names ("MCDONALDS CORP") match "McDonald's" and "McDonald’s"
        mcd_txt = "McDonald's and McDonald’s reported global results."
        n_mcd = neuter_release_text(mcd_txt, entity_name="MCDONALDS CORP", ticker="MCD")
        self.assertNotIn("McDonald", n_mcd)

    def test_mask_spacing_officers_and_trademarks(self):
        """Ordinary nouns stay."""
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


class ReasonTests(unittest.TestCase):
    def test_outlook_buybacks_fuel_and_legal_text_are_not_reasons(self):
        prose = (
            "Second quarter revenue increased 14% driven by strong construction activity and customer demand across North America. "
            "During the quarter, we executed a $750 million accelerated share repurchase program and paid dividends. "
            "Adjusted fuel price of $2.64 per gallon included a 5 cent refinery benefit. "
            "As we move into 2025, we expect third quarter revenue growth of 8% to 10%. "
            "• Market demand that differs from forecasts;"
        )
        wins = build_release_evidence_windows(prose, accession_number="acc-scope", ticker="TEST")
        self.assertEqual(len(wins), 5)
        for w in wins:
            self.assertEqual(prose[w.char_start : w.char_end], w.center_sentence)

        # Only sentence 0 is an eligible current-quarter top-line sales window!
        self.assertTrue(wins[0].is_eligible_sales_window)
        self.assertFalse(wins[1].is_eligible_sales_window)  # Buyback / ASR blocked
        self.assertFalse(wins[2].is_eligible_sales_window)  # Fuel expense blocked
        self.assertFalse(wins[3].is_eligible_sales_window)  # Forward guidance blocked
        self.assertFalse(wins[4].is_eligible_sales_window)  # Risk bullet blocked

    def test_broken_lines_are_joined_without_moving_any_position(self):
        """Every sentence must equal the slice of the release it points to."""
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

    def test_only_sentences_about_this_quarters_sales_count(self):
        """Guidance, earlier periods, margins, adjusted-only figures and definitions are out. A comparison with earlier
        guidance stays in.
        """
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

    def test_a_cause_that_points_against_the_headline_is_kept_apart(self):
        """Caterpillar, third quarter of 2019: demand from users rose while sales fell 5.6%. Also: a rise in own orders
        is not demand, and a new product is not competition.
        """
        # 1) Exact Caterpillar Q3 2019 CEO Jim Umpleby structure (-5.57% headline sales decline)
        cat_prose = (
            "Third-quarter 2019 sales and revenues were $12.8 billion, down 6% from the third quarter of 2018. "
            "Our volumes declined as dealers reduced their inventories, and end-user demand, while positive, "
            "was lower than our expectations."
        )
        cat_attr = extract_release_attribution_dictionary_v2(
            cat_prose, cik="0000018230", accession_number="cat-19q3", headline_yoy_growth_pp=-5.57
        )
        self.assertEqual(cat_attr.D_score, 0.0)  # Positive demand MUST NOT amplify negative surprise!
        self.assertEqual(cat_attr.has_offsetting_driver, 1)
        self.assertGreater(cat_attr.offsetting_D_score, 0.70)
        self.assertEqual(cat_attr.has_channel_inventory, 1)

        # 2) Proposal Page 6 "DO NOT INFER" boundaries:
        #    - Own sales/orders rising alone without end-market demand cue != D
        #    - Generic "new product launch drove strong growth" without market-share/displacement != C
        no_infer_prose = (
            "Quarterly net sales rose 12% and backlog increased sequentially. "
            "Our new product portfolio delivered strong growth and industry-leading margins."
        )
        ni_attr = extract_release_attribution_dictionary_v2(
            no_infer_prose, accession_number="no-infer", headline_yoy_growth_pp=12.0
        )
        self.assertEqual(ni_attr.D_score, 0.0)
        self.assertEqual(ni_attr.C_score, 0.0)
        self.assertEqual(ni_attr.no_driver_evidence_distinct_from_error, 1)
        self.assertEqual(ni_attr.document_missing_or_corrupt, 0)

    def test_slogans_negations_and_mixed_causes(self):
        """onsemi's aim to win share is not a win, and `did not reflect any disruptions` is not a disruption (Intuitive
        Surgical). Allison names two causes in one quarter. Terex's softer demand is caught.
        """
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

    def test_accounting_appendices_do_not_change_the_tone(self):
        """Lists of excluded charges read like bad news. Releases that comment on adjusted figures carry a flag that
        must reach the models.
        """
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

    def test_language_model_labels_need_a_real_quote(self):
        """Also checks tone, and that an unsure model scores zero."""
        src = "Peak summer travel demand remains strong across hubs, while market share shift among road warriors accelerated."
        prep = prepare_teacher_input_text(src, entity_name="United Airlines, Inc.", ticker="UAL")
        raw_llm = """```json
        {
          "channels": {
            "c1_shared_end_market_demand": {"direction": 1, "prominence": 0.85, "evidence_quote": "Peak summer travel demand remains strong"},
            "c3_competitive_share_shift": {"direction": 1, "prominence": 0.9, "evidence_quote": "Fabricated quote not in document"}
          }
        }
        ```"""
        verified = parse_and_verify_teacher_json(raw_llm, prep, cik="0002", accession="acc2")
        self.assertTrue(verified["teacher_json_valid"])
        self.assertEqual(verified["c1_shared_end_market_demand_dir"], 1)
        self.assertEqual(verified["c3_competitive_share_shift_dir"], 0)
        self.assertEqual(verified["rejected_unfaithful_spans"], 1)

        sent = score_loughran_mcdonald_sentiment("Strong growth and exceptional momentum offset minor headwinds.")
        self.assertGreater(sent["lm_net_sentiment"], 0.0)

        cal_scores = compute_calibrated_channel_scores([[0.05, 0.80, 0.15], [0.10, 0.10, 0.80]], [0.9, 0.8])
        self.assertEqual(cal_scores[0], 0.0)  # Abstained (1 - 0.80 = 0.20 < 0.35)
        self.assertGreater(cal_scores[1], 0.5)

    def test_seven_cause_word_rules_class_weights_and_batches(self):
        # 1) Zero-LLM dictionary rule baseline detects signed channels & handles negation
        prose = (
            "Broad-based end-market demand and customer spending accelerated strongly across regions. "
            "However, component shortages in our supply chain created a temporary headwind. "
            "We did not gain market share in legacy hardware."
        )
        d_scores = score_dictionary_deacs_channels(prose)
        self.assertEqual(len(d_scores), 7)
        self.assertGreater(d_scores[0], 0.25)  # c1 shared demand > 0
        self.assertLess(d_scores[3], -0.20)  # c4 supply chain < 0
        self.assertLessEqual(d_scores[2], 0.0)  # negated "did not gain market share" <= 0

        # 2) Per-channel smoothed inverse-frequency class weights boost rare classes without exploding
        # Channel 0 balanced; Channel 2 (c3) 92% zero (label=1), 4% neg (0), 4% pos (2)
        labels = []
        for i in range(100):
            c0 = i % 3
            c2 = 0 if i < 4 else (2 if i < 8 else 1)
            labels.append([c0, 1, c2, 1, 1, 1, 1])
        ch_w = compute_per_channel_class_weights(labels, num_channels=7)
        self.assertEqual(len(ch_w), 7)
        self.assertAlmostEqual(sum(ch_w[2]) / 3.0, 1.0, places=3)
        self.assertGreater(ch_w[2][0], ch_w[2][1] * 2.0)  # rare -1 weighted > 2x majority 0
        self.assertGreater(ch_w[2][2], ch_w[2][1] * 2.0)  # rare +1 weighted > 2x majority 0

        # 3) Length-bucketed mini-batching covers 100% of indices without duplicates and cuts padding spread
        rng = random.Random(99)
        lengths = [rng.choice([400, 450, 900, 950, 1900, 2000]) for _ in range(96)]
        batches_shuf = build_length_sorted_batch_indices(lengths, batch_size=8, shuffle=True, seed=11)
        flat_ids = [i for b in batches_shuf for i in b]
        self.assertEqual(sorted(flat_ids), list(range(96)))
        avg_within_spread = sum(max(lengths[i] for i in b) - min(lengths[i] for i in b) for b in batches_shuf) / len(
            batches_shuf
        )
        naive_batches = [list(range(s, s + 8)) for s in range(0, 96, 8)]
        naive_spread = sum(max(lengths[i] for i in b) - min(lengths[i] for i in b) for b in naive_batches) / len(
            naive_batches
        )
        self.assertLess(avg_within_spread, naive_spread * 0.5)

        batches_eval = build_length_sorted_batch_indices(lengths, batch_size=8, shuffle=False)
        eval_lens = [lengths[i] for b in batches_eval for i in b]
        self.assertEqual(eval_lens, sorted(eval_lens, reverse=True))

        # 4) Guided JSON schema covers all 7 DEACS channels
        schema = build_deacs_guided_json_schema()
        self.assertEqual(len(schema["properties"]["channels"]["properties"]), 7)


class LabelAndEncoderTests(unittest.TestCase):
    def test_review_sets_share_no_company_and_heads_learn_from_them(self):
        releases = []
        for idx, (cik, yr) in enumerate(
            [
                ("0001", 2014),
                ("0002", 2015),
                ("0003", 2016),
                ("0004", 2016),
                ("0005", 2017),
                ("0006", 2019),
            ]
        ):
            releases.append(
                {
                    "cik": cik,
                    "ticker": f"TK{idx}",
                    "entity_name": f"Firm {idx} Corp",
                    "accession_number": f"acc-{cik}-{yr}",
                    "matched_period_end": f"{yr}-06-30",
                    "clean_narrative": (
                        "Quarterly revenue grew 11% due to stronger end-market demand across industrial customers. "
                        "We gained market share by displacing competing legacy systems."
                    ),
                }
            )
        bundle = build_outcome_blind_annotation_bundles(
            releases, train_window_budget=10, dev_window_budget=4, audit_release_budget=2
        )
        tr_ciks = {w["cik"] for w in bundle["train_windows"]}
        dv_ciks = {w["cik"] for w in bundle["dev_windows"]}
        au_ciks = {r["cik"] for r in bundle["audit_releases"]}
        self.assertFalse(tr_ciks & dv_ciks)
        self.assertFalse(tr_ciks & au_ciks)
        self.assertFalse(dv_ciks & au_ciks)

        with tempfile.TemporaryDirectory() as tmpd:
            paths = export_annotation_csv_sheets(bundle, tmpd)
            self.assertTrue(paths["train_windows"].exists())
            self.assertTrue(paths["audit_releases"].exists())

        # Fit frozen-encoder multi-label logistic heads + threshold calibration in pure Python
        rng = random.Random(17)
        tr_embs, tr_lbls = [], []
        dv_embs, dv_lbls = [], []
        for split_i in range(90):
            d_y = 1 if split_i % 3 == 0 else 0
            c_y = 1 if split_i % 3 == 1 else 0
            f_y = 1 if split_i % 3 == 2 else 0
            vec = [
                1.8 * d_y + rng.gauss(0, 0.3),
                1.8 * c_y + rng.gauss(0, 0.3),
                1.8 * f_y + rng.gauss(0, 0.3),
                rng.gauss(0, 0.5),
            ]
            if split_i < 60:
                tr_embs.append(vec)
                tr_lbls.append((d_y, c_y, f_y))
            else:
                dv_embs.append(vec)
                dv_lbls.append((d_y, c_y, f_y))

        heads = MultiLabelDCFWindowHeads(l2_penalty=0.1).fit_and_calibrate(tr_embs, tr_lbls, dv_embs, dv_lbls)
        assert heads.dev_metrics_ is not None
        self.assertGreater(heads.dev_metrics_["D"]["f1"], 0.85)
        self.assertGreater(heads.dev_metrics_["C"]["f1"], 0.85)

    def test_review_sets_respect_their_years_and_are_scored_correctly(self):
        """Companies with filings only after 2019 cannot be sampled."""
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

    def test_encoder_dates_directions_and_averaging(self):
        """Encoders from after 2021 are refused, a cause against the headline stays apart, and special tokens are left
        out of the average.
        """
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

    def test_saved_encoder_scores_are_read_back_for_the_same_release(self):
        """What `train-v2-window-encoder` saves must load in `evaluate-v2-qc-gates` and reach the models."""
        accession = "0000000001-20-000001"
        releases = [
            {
                "cik": "0000000001",
                "accession_number": accession,
                "entity_name": "Acme Corp",
                "ticker": "ACME",
                "matched_period_end": "2020-06-30",
                "ex99_table_yoy_pp": 6.0,
                "clean_narrative": (
                    "Net sales were $106.0 million for the quarter, an increase of 6.0%.\n\n"
                    "Stronger end-market demand increased net sales across North America and Europe."
                ),
            }
        ]
        # Every window gets the same vector, and the heads learn that this vector means "demand".
        yes, no = [1.0, 0.0], [0.0, 1.0]
        heads = MultiLabelDCFWindowHeads(l2_penalty=0.001).fit_and_calibrate(
            [yes, yes, no, no], [(1, 0, 0), (1, 0, 0), (0, 1, 1), (0, 1, 1)]
        )
        with mock.patch.object(
            text_models,
            "encode_windows_with_frozen_finbert_colab",
            lambda texts, **kwargs: [yes for _ in texts],
        ):
            saved = text_models.score_corpus_with_frozen_window_heads_colab(releases, heads)
        self.assertGreater(saved[0]["enc_D_score"], 0.5)

        with tempfile.TemporaryDirectory() as tmp:
            nlp_dir = Path(tmp) / "nlp_v2"
            nlp_dir.mkdir()
            (nlp_dir / "v2_window_encoder_predictions.json").write_text(json.dumps(saved), encoding="utf-8")
            loaded = _load_v2_nlp_map(Path(tmp), releases)

        self.assertEqual(loaded[accession]["enc_D_score"], saved[0]["enc_D_score"])
        enriched = attach_v2_attribution_signals_to_panel(
            [{"cik": "0000000002", "primary_source_8k_accession": accession, "primary_source_yoy_pp": 6.0}], loaded
        )
        self.assertEqual(enriched[0]["source_D_score"], round(saved[0]["enc_D_score"], 5))


if __name__ == "__main__":
    unittest.main()

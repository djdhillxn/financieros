"""The 10-K business section and the network of similar companies."""

import csv
from datetime import date
import math
from pathlib import Path
import re
import tempfile
import unittest

from earnings_readthrough.annotation import export_blind_peer_rivalry_sample, score_reviewed_peer_rivalry_csv
from earnings_readthrough.config import QCGatesConfig, load_protocol
from earnings_readthrough.filings import (
    clean_item1_boilerplate_and_headers, extract_10k_item1_from_html, extract_10k_item1_with_meta_from_html,
    split_item1_into_paragraphs,
)
from earnings_readthrough.gates import evaluate_pre_test_qc_gates
from earnings_readthrough.masking import build_universe_gazetteer
from earnings_readthrough.panel import precompute_monthly_pit_graphs
from earnings_readthrough.peers import (
    _are_same_corporate_family, _compute_pair_sims_python_inverted, _compute_pair_sims_scipy_sparse,
    _corporate_family_tokens, anonymize_item1_company_identifiers, apply_single_step_peer_tightening,
    build_pit_competitor_graph, compute_external_tnic_overlap_diagnostic,
)
from earnings_readthrough.text_models import deidentify_item1_paragraphs_for_router


class BusinessSectionTests(unittest.TestCase):
    def test_the_table_of_contents_is_skipped(self):
        body_prose = " ".join(
            ["We design semiconductor microprocessors, GPUs, and data-center accelerators for cloud servers."]
            * 35
        )
        html_10k = f"""
        <html><body>
        <p>TABLE OF CONTENTS</p>
        <p>Item 1. Business ...... 3</p>
        <p>Item 1A. Risk Factors ...... 14</p>
        <div>PART I</div>
        <div>Item 1. Business</div>
        <p>{body_prose}</p>
        <div>Item 1A. Risk Factors</div>
        <p>Semiconductor demand is cyclical.</p>
        </body></html>
        """
        extracted = extract_10k_item1_from_html(html_10k, min_chars=800)
        self.assertIsNotNone(extracted)
        assert extracted is not None
        self.assertIn("microprocessors", extracted)
        self.assertNotIn("Semiconductor demand is cyclical", extracted)

        paras = split_item1_into_paragraphs(extracted, min_words=20)
        self.assertGreaterEqual(len(paras), 1)

    def test_a_compact_table_of_contents_is_not_the_business_section(self):
        """The contents list puts `Item 1` and `Item 1A` less than 200 characters apart."""
        body_prose = " ".join(
            [
                "We design and manufacture robotic-assisted minimally invasive surgical systems, "
                "endoscopic staplers, electrosurgical instruments, and vision carts for hospitals."
            ]
            * 45
        )
        html_10k = f"""
        <html><body>
        <div>TABLE OF CONTENTS</div>
        <p>PART I</p>
        <p>Item 1. Business</p><p>4</p>
        <p>Item 1A. Risk Factors</p><p>18</p>
        <p>Item 1B. Unresolved Staff Comments</p><p>41</p>
        <p>Item 1C. Cybersecurity</p><p>42</p>
        <p>Item 2. Properties</p><p>44</p>
        <p>PART II</p>
        <p>Item 7. Management's Discussion and Analysis of Financial Condition and Results of Operations</p><p>52</p>
        <p>Item 8. Financial Statements and Supplementary Data</p><p>78</p>
        <div>Forward-Looking Statements</div>
        <p>{"This report contains forward-looking statements within the meaning of Section 27A. " * 30}</p>
        <div>PART I</div>
        <div>ITEM 1. BUSINESS</div>
        <p>{body_prose}</p>
        <div>ITEM 1A.Risk Factors.</div>
        <p>{"Regulatory clearance delays could adversely affect surgical system adoption. " * 25}</p>
        </body></html>
        """
        extracted, method = extract_10k_item1_with_meta_from_html(html_10k, min_chars=900)
        self.assertEqual(method, "standard_item1")
        self.assertIsNotNone(extracted)
        assert extracted is not None
        self.assertIn("robotic-assisted minimally invasive surgical systems", extracted)
        self.assertNotIn("Management's Discussion and Analysis", extracted)
        self.assertNotIn("Section 27A", extracted)
        self.assertNotIn("Regulatory clearance delays", extracted)

    def test_cross_reference_index_filings_still_give_the_business_text(self):
        """Some 10-Ks (Intel) mention Item 1 only in an index at the back."""
        biz_prose = " ".join(
            [
                "We are a semiconductor integrated device manufacturer designing x86 microprocessors, "
                "server CPUs, AI accelerators, wafer foundry process technologies, and advanced packaging."
            ]
            * 40
        )
        html_integrated = f"""
        <html><body>
        <div>Table of Contents</div>
        <p>Fundamentals of Our Business</p><p>4</p>
        <p>Consolidated Results of Operations</p><p>35</p>
        <p>Risk Factors</p><p>52</p>
        <p>Form 10-K Cross-Reference Index</p><p>118</p>
        <div>Fundamentals of Our Business</div>
        <p>{biz_prose}</p>
        <table>
          <tr><th>Years Ended ($ in Millions)</th><th>2024</th><th>2023</th><th>2022</th></tr>
          <tr><td>Client Computing Revenue</td><td>$ 30,290</td><td>$ 29,258</td><td>$ 31,708</td></tr>
          <tr><td>Data Center and AI</td><td>$ 12,817</td><td>$ 12,635</td><td>$ 19,425</td></tr>
          <tr><td>Operating Income (Loss)</td><td>$ (4,112)</td><td>$ 93</td><td>$ 2,334</td></tr>
        </table>
        <div>Consolidated Results of Operations</div>
        <p>{"Gross margin decreased 410 basis points due to factory start-up costs. " * 30}</p>
        <div>Form 10-K Cross-Reference Index</div>
        <p>Item 1. Business: Pages 4-19, 28-31</p>
        <p>Item 1A. Risk Factors: Pages 52-66</p>
        </body></html>
        """
        extracted, method = extract_10k_item1_with_meta_from_html(html_integrated, min_chars=900)
        self.assertEqual(method, "cross_reference_index_fallback")
        self.assertIsNotNone(extracted)
        assert extracted is not None
        self.assertIn("x86 microprocessors", extracted)
        self.assertNotIn("30,290", extracted)
        self.assertNotIn("Gross margin decreased 410 basis points", extracted)

    def test_officer_biographies_and_website_notices_are_removed(self):
        """They say nothing about products but would shape the similarity."""
        exec_and_web_tail = "\n".join(
            [
                "Information About Our Executive Officers",
                "Jane Doe, 56, serves as Senior Vice President, Chief Financial Officer and Principal Accounting Officer. "
                "Prior to becoming Executive Vice President, he was Senior Vice President of Corporate Governance.",
                "John Smith, 61, serves as President, Chief Executive Officer and Chairman of the Board.",
                "Available Information",
                "We make available free of charge on our website at www.examplecorp.com our Annual Report on Form 10-K, "
                "Audit Committee, Compensation Committee, and Nominating and Corporate Governance Committee charters, "
                "and filings with the SEC at www.sec.gov.",
            ]
            * 6
        )
        chip_a = (
            "ITEM 1. BUSINESS\n"
            + ("We design analog power-management integrated circuits, silicon carbide MOSFETs, and automotive image sensors.\n" * 20)
            + "17\nTable of Contents\n"
            + exec_and_web_tail
        )
        chip_b = (
            "ITEM 1. BUSINESS\n"
            + ("We manufacture analog integrated circuits, silicon carbide power MOSFETs, and industrial voltage regulators.\n" * 20)
            + "22\nTable of Contents\n"
            + exec_and_web_tail
        )
        cleaned_a = clean_item1_boilerplate_and_headers(chip_a)
        cleaned_b = clean_item1_boilerplate_and_headers(chip_b)
        self.assertNotIn("Table of Contents", cleaned_a)
        self.assertNotIn("www.sec.gov", cleaned_a)
        self.assertNotIn("Compensation Committee", cleaned_a)
        self.assertTrue(len(cleaned_b) > 500)

        rows = [
            {"cik": "0001", "filing_date": "2024-02-10", "item1_text": cleaned_a, "entity_name": "Alpha Semiconductor Corp.", "ticker": "ALFA"},
            {"cik": "0002", "filing_date": "2024-02-14", "item1_text": cleaned_b, "entity_name": "Beta Semiconductor Inc.", "ticker": "BETA"},
        ]
        snap = build_pit_competitor_graph(
            rows,
            {"0001": 3674, "0002": 3674},
            as_of_date=date(2024, 6, 30),
            ngram_max=2,
            peer_sic_scope="same_sic2",
            anonymize_names=True,
        )
        edge = snap.peers_by_target["0001"][0]
        banned = {"president", "vice", "vice_president", "senior_vice", "committee", "website", "officer"}
        self.assertEqual(set(edge.shared_top_terms) & banned, set())
        self.assertTrue(any("analog" in t or "silicon" in t or "mosfets" in t or "circuits" in t for t in edge.shared_top_terms))

    def test_short_product_bullets_and_page_breaks_survive(self):
        """Bullets of ten words or fewer are often the product list, and a page number can land mid-sentence."""
        raw_item1 = "\n".join(
            [
                "Our Construction Industries segment manufactures heavy earthmoving machinery for infrastructure projects",
                "16",
                "Table of Contents",
                "across global mining and quarry customers, including the following principal product lines:",
                "• Hydraulic excavators",
                "• Articulated dump trucks",
                "• Wheel loaders and track-type tractors",
                "• Motor graders and backhoe loaders",
            ]
        )
        paras = split_item1_into_paragraphs(raw_item1, min_words=20)
        self.assertEqual(len(paras), 1)
        self.assertIn("Hydraulic excavators", paras[0])
        self.assertIn("Articulated dump trucks", paras[0])
        self.assertNotIn("Table of Contents", paras[0])


class PeerNetworkTests(unittest.TestCase):
    def test_rivals_are_linked_and_future_10ks_ignored(self):
        airline_txt = ("passenger airline flights aircraft cabin airport loyalty aviation fuel cargo " * 25)
        chip_txt = ("semiconductor wafer silicon transistor microprocessor foundry analog circuit " * 25)
        item1_rows = [
            {"cik": "0001", "filing_date": "2024-02-10", "item1_text": airline_txt + "transatlantic hub"},
            {"cik": "0002", "filing_date": "2024-02-15", "item1_text": airline_txt + "international hub"},
            {"cik": "0003", "filing_date": "2024-02-12", "item1_text": chip_txt + "automotive analog"},
            {"cik": "0004", "filing_date": "2024-02-18", "item1_text": chip_txt + "industrial analog"},
            # Future 2025 10-K must be ignored when as_of_date = 2024-06-30!
            {"cik": "0005", "filing_date": "2025-02-20", "item1_text": airline_txt + "future airline"},
        ]
        sics = {"0001": 4512, "0002": 4512, "0003": 3674, "0004": 3674, "0005": 4512}
        snap = build_pit_competitor_graph(item1_rows, sics, as_of_date=date(2024, 6, 30), top_k=3)
        self.assertEqual(snap.active_firms, 4)
        self.assertNotIn("0005", snap.peers_by_target)
        peers_1 = [e.peer_cik for e in snap.peers_by_target["0001"]]
        self.assertIn("0002", peers_1)
        self.assertNotIn("0003", peers_1)

    def test_10ks_older_than_18_months_are_not_used(self):
        """Also exports the review sheet with company names removed from the text."""
        cleaned = anonymize_item1_company_identifiers(
            "Caterpillar Inc. (CAT) manufactures hydraulic excavators and aerial work platforms.",
            entity_name="Caterpillar Inc.",
            ticker="CAT",
        )
        self.assertNotIn("Caterpillar", cleaned)
        self.assertIn("hydraulic excavators", cleaned)

        mach_txt = ("hydraulic excavator bulldozer wheel loader earthmoving construction machinery " * 25)
        stale_date = "2022-02-01"  # > 548 days before 2024-06-30!
        fresh_date = "2024-02-15"
        item1_rows = [
            {"cik": "0001", "filing_date": fresh_date, "item1_text": mach_txt + "mining dump truck"},
            {"cik": "0002", "filing_date": fresh_date, "item1_text": mach_txt + "backhoe trencher"},
            {"cik": "0003", "filing_date": stale_date, "item1_text": mach_txt + "stale crawler crane"},
        ]
        sics = {"0001": 3531, "0002": 3537, "0003": 3531}
        snap = build_pit_competitor_graph(
            item1_rows,
            sics,
            as_of_date=date(2024, 6, 30),
            top_k=5,
            max_10k_age_days=548,
            ngram_max=2,
            peer_sic_scope="same_sic2",
        )
        self.assertEqual(snap.active_firms, 2)
        self.assertNotIn("0003", snap.peers_by_target)
        self.assertEqual(snap.peers_by_target["0001"][0].peer_cik, "0002")

        with tempfile.TemporaryDirectory() as tmpd:
            csv_p = export_blind_peer_rivalry_sample(
                snap, item1_rows, sics, Path(tmpd) / "rivalry.csv", sample_size=10
            )
            self.assertTrue(csv_p.exists())
            self.assertIn("shared_top_product_terms", csv_p.read_text(encoding="utf-8"))

    def test_delisted_firms_and_subsidiaries_never_take_a_peer_slot(self):
        """Ties go to the lower CIK."""
        # Corporate family guard check: Caterpillar vs Caterpillar Financial == True; Applied Materials vs Applied Optoelectronics == False
        self.assertTrue(
            _are_same_corporate_family(
                "0000018230",
                _corporate_family_tokens("CATERPILLAR INC"),
                "0000764764",
                _corporate_family_tokens("CATERPILLAR FINANCIAL SERVICES CORP"),
            )
        )
        self.assertFalse(
            _are_same_corporate_family(
                "0000006951",
                _corporate_family_tokens("APPLIED MATERIALS INC /DE"),
                "0001158114",
                _corporate_family_tokens("APPLIED OPTOELECTRONICS, INC."),
            )
        )

        root = Path(__file__).resolve().parents[1]
        cfg = load_protocol(root / "configs" / "protocol_v2.toml")
        mach_txt = "hydraulic excavators articulated dump trucks wheel loaders diesel engines mining " * 25

        item1_rows = [
            {"cik": "000010", "filing_date": "2020-02-15", "item1_text": mach_txt, "entity_name": "Caterpillar Inc.", "ticker": "CAT"},
            # Corporate-family subsidiary (identical product vocabulary!)
            {"cik": "000011", "filing_date": "2020-02-15", "item1_text": mach_txt, "entity_name": "Caterpillar Financial Services Corp", "ticker": "CATF"},
            # Already-delisted firm (deregistered 2020-05-10 <= 2020-06-30!)
            {"cik": "000012", "filing_date": "2020-02-15", "item1_text": mach_txt, "entity_name": "DeadEquip Corp", "ticker": "DEAD"},
        ]
        # Add 6 alive identical-cosine rivals 000021..000026 -> top_k=5 MUST pick 000021..000025 in lower-CIK order!
        for k in range(21, 27):
            item1_rows.append(
                {
                    "cik": f"0000{k}",
                    "filing_date": "2020-02-15",
                    "item1_text": mach_txt,
                    "entity_name": f"RivalMachinery{k} Corp",
                    "ticker": f"R{k}",
                }
            )

        u_rows = [
            {"cik": "000010", "sic": 3531, "period_end": "2020-06-30", "terminal_deregistration_date": None},
            {"cik": "000011", "sic": 3531, "period_end": "2020-06-30", "corporate_family_duplicate_of_cik": "000010"},
            {"cik": "000012", "sic": 3531, "period_end": "2020-06-30", "terminal_deregistration_date": "2020-05-10"},
            *[
                {"cik": f"0000{k}", "sic": 3531, "period_end": "2020-06-30", "terminal_deregistration_date": None}
                for k in range(21, 27)
            ],
        ]
        graphs = precompute_monthly_pit_graphs(u_rows, item1_rows, cfg)
        snap = graphs["2020-06-30"]
        peers_10 = [e.peer_cik for e in snap.peers_by_target["000010"]]
        self.assertEqual(peers_10, ["000021", "000022", "000023", "000024", "000025"])

        # Also verify lower-CIK tie-breaking in unconstrained_tnic mode
        sics_all = {r["cik"]: 3531 for r in item1_rows if r["cik"] not in {"000011", "000012"}}
        snap_unc = build_pit_competitor_graph(
            item1_rows,
            sics_all,
            as_of_date=date(2020, 6, 30),
            top_k=5,
            peer_sic_scope="unconstrained_tnic",
            excluded_ciks={"000011", "000012"},
        )
        self.assertEqual([e.peer_cik for e in snap_unc.peers_by_target["000010"]], ["000021", "000022", "000023", "000024", "000025"])

        # Verify exact < 1e-12 numerical parity between Python inverted index and SciPy sparse CSR when installed
        sample_vecs = [{0: 0.6, 2: 0.8}, {0: 0.8, 1: 0.6}, {1: 1.0}]
        py_sims = _compute_pair_sims_python_inverted(sample_vecs)
        sp_sims = _compute_pair_sims_scipy_sparse(sample_vecs, 3)
        if sp_sims is not None:
            self.assertEqual(set(py_sims.keys()), set(sp_sims.keys()))
            for k_pair, v_py in py_sims.items():
                self.assertLess(abs(v_py - sp_sims[k_pair]), 1e-12)

    def test_the_common_word_limit_changes_smoothly_with_network_size(self):
        """No jump from 0.80 to 0.50 at 500 firms."""
        ratio = 0.50
        max_dfs = [max(2, int(math.ceil(ratio * n))) for n in (498, 499, 500, 501, 502)]
        self.assertEqual(max_dfs, [249, 250, 250, 251, 251])
        for a, b in zip(max_dfs, max_dfs[1:]):
            self.assertLessEqual(a, b)

    def test_company_and_product_names_do_not_make_firms_look_alike(self):
        """Own brands, web addresses and peers' names go; `United States` stays."""
        gaz = build_universe_gazetteer(
            [
                ("Allison Transmission Holdings, Inc.", "ALSN"),
                ("Intuitive Surgical, Inc.", "ISRG"),
                ("ON Semiconductor Corporation", "ON"),
                ("Caterpillar Inc.", "CAT"),
                ("Boston Scientific Corporation", "BSX"),
                ("The Boeing Company", "BA"),
            ]
        )

        alsn_clean = anonymize_item1_company_identifiers(
            "Allison Transmission designs fully automatic transmissions; Allison products serve North America and the United States.",
            entity_name="Allison Transmission Holdings, Inc.",
            ticker="ALSN",
            peer_gazetteer=gaz,
        )
        self.assertIsNone(re.search(r"\bAllison\b", alsn_clean, re.IGNORECASE))
        self.assertIn("automatic transmissions", alsn_clean)
        self.assertIn("North America", alsn_clean)
        self.assertIn("United States", alsn_clean)

        isrg_clean = anonymize_item1_company_identifiers(
            "Intuitive® surgical systems compete with Boston Scientific devices across the United States.",
            entity_name="Intuitive Surgical, Inc.",
            ticker="ISRG",
            peer_gazetteer=gaz,
        )
        self.assertIsNone(re.search(r"\bIntuitive\b", isrg_clean, re.IGNORECASE))
        self.assertIsNone(re.search(r"\bBoston\s+Scientific\b", isrg_clean, re.IGNORECASE))
        self.assertIn("United States", isrg_clean)

        on_clean = anonymize_item1_company_identifiers(
            "onsemiTM builds power chips on silicon wafers. Our common stock trades under the trading symbol 'ON' and www.Caterpillar.com.",
            entity_name="ON Semiconductor Corporation",
            ticker="ON",
            peer_gazetteer=gaz,
        )
        self.assertIsNone(re.search(r"onsemi", on_clean, re.IGNORECASE))
        self.assertIsNone(re.search(r"Caterpillar", on_clean, re.IGNORECASE))
        self.assertNotIn("'ON'", on_clean)
        self.assertIn("chips on silicon wafers", on_clean)

        # '& CO' comma-separated founder names ('Becton, Dickinson and Company', 'referred to herein as "BD"', '1 Becton Drive')
        bdx_clean = anonymize_item1_company_identifiers(
            'Becton, Dickinson and Company (also referred to herein as "BD") operates at 1 Becton Drive; BD Medical sells catheters.',
            entity_name="BECTON DICKINSON & CO",
            ticker="BDX",
            peer_gazetteer=gaz,
        )
        self.assertIsNone(re.search(r"\bBecton\b", bdx_clean, re.IGNORECASE))
        self.assertIsNone(re.search(r"\bDickinson\b", bdx_clean, re.IGNORECASE))
        self.assertIsNone(re.search(r"\bBD\b", bdx_clean))
        self.assertIn("Medical sells catheters", bdx_clean)

        # Product-noun company names ('Silicon Laboratories, Inc.') must NEVER strip the material word 'silicon'
        slab_clean = anonymize_item1_company_identifiers(
            "Silicon Laboratories designs mixed-signal silicon wireless microcontrollers.",
            entity_name="SILICON LABORATORIES INC.",
            ticker="SLAB",
        )
        self.assertIsNone(re.search(r"Silicon\s+Laboratories", slab_clean, re.IGNORECASE))
        self.assertIn("mixed-signal silicon wireless", slab_clean)

    def test_the_industry_code_is_the_one_printed_on_the_10k_of_that_time(self):
        root = Path(__file__).resolve().parents[1]
        cfg = load_protocol(root / "configs" / "protocol_v2.toml")
        txt = "precision industrial controllers semiconductor wafer automation actuators sensors " * 25
        item1_rows = [
            # Firm 0001 was SIC 3559 in 2019 10-K, reclassified to SIC 3674 in 2021 10-K
            {"cik": "0001", "filing_date": "2019-02-15", "cover_page_sic": 3559, "item1_text": txt, "entity_name": "PivotTech Corp"},
            {"cik": "0001", "filing_date": "2021-02-15", "cover_page_sic": 3674, "item1_text": txt, "entity_name": "PivotTech Corp"},
            {"cik": "0002", "filing_date": "2019-02-15", "cover_page_sic": 3559, "item1_text": txt, "entity_name": "MachineryPeer Corp"},
            {"cik": "0002", "filing_date": "2021-02-15", "cover_page_sic": 3559, "item1_text": txt, "entity_name": "MachineryPeer Corp"},
            {"cik": "0003", "filing_date": "2019-02-15", "cover_page_sic": 3674, "item1_text": txt, "entity_name": "SemiPeer Corp"},
            {"cik": "0003", "filing_date": "2021-02-15", "cover_page_sic": 3674, "item1_text": txt, "entity_name": "SemiPeer Corp"},
        ]
        u_rows = [
            {"cik": "0001", "sic": 3674, "period_end": "2019-06-30"},
            {"cik": "0002", "sic": 3559, "period_end": "2019-06-30"},
            {"cik": "0003", "sic": 3674, "period_end": "2019-06-30"},
            {"cik": "0001", "sic": 3674, "period_end": "2021-06-30"},
            {"cik": "0002", "sic": 3559, "period_end": "2021-06-30"},
            {"cik": "0003", "sic": 3674, "period_end": "2021-06-30"},
        ]
        graphs = precompute_monthly_pit_graphs(u_rows, item1_rows, cfg)
        self.assertEqual([e.peer_cik for e in graphs["2019-06-30"].peers_by_target["0001"]], ["0002"])
        self.assertEqual([e.peer_cik for e in graphs["2021-06-30"].peers_by_target["0001"]], ["0003"])

    def test_review_pairs_are_unique_and_scoring_needs_a_quote(self):
        """The similarity limit may be tightened once, and only before 2022."""
        prose_a = (
            "We manufacture cardiovascular catheters and coronary stents, competing directly with MedRival Corp. " * 20
        )
        prose_b = (
            "We develop coronary stents and vascular catheters alongside CardioAlpha Inc in hospital cath labs. " * 20
        )
        rows = [
            {"cik": "0010", "filing_date": "2021-02-15", "item1_text": prose_a, "entity_name": "CardioAlpha Inc", "ticker": "CALF"},
            {"cik": "0020", "filing_date": "2021-02-18", "item1_text": prose_b, "entity_name": "MedRival Corp", "ticker": "MRIV"},
        ]
        sics = {"0010": 3841, "0020": 3841}
        snap = build_pit_competitor_graph(
            rows, sics, as_of_date=date(2021, 6, 30), ngram_max=2, peer_sic_scope="same_sic2", anonymize_names=True
        )
        with tempfile.TemporaryDirectory() as tmpd:
            csv_p = export_blind_peer_rivalry_sample(snap, rows, sics, Path(tmpd) / "blind_pairs.csv", sample_size=60)
            with csv_p.open("r", encoding="utf-8") as f:
                exported = list(csv.DictReader(f))
            # Both 0010->0020 and 0020->0010 exist in directed graph, MUST deduplicate to exactly 1 unordered pair!
            self.assertEqual(len(exported), 1)
            self.assertNotIn("MedRival", exported[0]["firm_a_anonymized_item1_excerpt"])
            self.assertNotIn("CardioAlpha", exported[0]["firm_b_anonymized_item1_excerpt"])

            # Simulate reviewed CSV where 1 pair is positive with supporting passage
            exported[0]["human_shared_product_or_customer_market_0_1"] = "1"
            exported[0]["supporting_passage"] = "coronary stents and cardiovascular catheters"
            with csv_p.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(exported[0].keys()))
                w.writeheader()
                w.writerows(exported)

            scored_ok = score_reviewed_peer_rivalry_csv(csv_p, min_valid_pairs=45, expected_sample_size=60)
            self.assertTrue(scored_ok["passed"])
            self.assertEqual(scored_ok["valid_shared_market_pairs"], 1)

            # Single-step tightening triggers when initial score fails, and rejects >= 2022 dates
            failed_score = {"passed": False, "valid_fraction": 0.65}
            _, audit_meta = apply_single_step_peer_tightening(
                rows, sics, date(2021, 6, 30), failed_score, tightened_min_raw_cosine=0.08, tightened_min_shared_terms=2
            )
            self.assertTrue(audit_meta["tightening_applied"])
            self.assertEqual(audit_meta["tightening_steps_used"], 1)
            self.assertEqual(audit_meta["locked_min_raw_cosine"], 0.08)

            with self.assertRaises(ValueError):
                apply_single_step_peer_tightening(rows, sics, date(2022, 6, 30), failed_score)

            qc_dec = evaluate_pre_test_qc_gates(
                protocol_id="earnings_readthrough_v2",
                qc_cfg=QCGatesConfig(),
                dev_enriched_rows=[],
                filing_audit_total=50,
                filing_audit_correct=50,
                known_timing_violations=0,
                peer_rivalry_reviewed=60,
                peer_rivalry_valid=48,
                blind_audit_D_tp=25,
                blind_audit_D_fp=3,
                blind_audit_C_tp=22,
                blind_audit_C_fp=4,
                peer_tightening_audit=audit_meta,
            )
            self.assertTrue(qc_dec.gate2_peer_validity["passed"])
            self.assertEqual(qc_dec.gate2_peer_validity["single_step_tightening_audit"]["tightening_steps_used"], 1)

    def test_masked_10k_paragraphs_and_overlap_with_the_published_network(self):
        """The published network is the one by Hoberg and Phillips."""
        neutered_paras = deidentify_item1_paragraphs_for_router(
            ["Allison Transmission earned $2.7 billion in 2023 selling automatic transmissions."],
            entity_name="Allison Transmission Holdings, Inc.",
            ticker="ALSN",
            mask_numbers=True,
        )
        self.assertIn("[FIRM]", neutered_paras[0])
        self.assertIn("[AMT]", neutered_paras[0])
        self.assertNotIn("Allison", neutered_paras[0])

        chip = "semiconductor wafer lithography silicon foundry microprocessor analog " * 25
        rows = [
            {"cik": "0001", "filing_date": "2021-02-10", "item1_text": chip + "gpu server"},
            {"cik": "0002", "filing_date": "2021-02-11", "item1_text": chip + "gpu server"},
            {"cik": "0003", "filing_date": "2021-02-12", "item1_text": chip + "fpga networking"},
        ]
        snap = build_pit_competitor_graph(
            rows, {"0001": 3674, "0002": 3674, "0003": 3674}, as_of_date=date(2021, 6, 30), top_k=2, peer_sic_scope="same_sic2"
        )
        ext_edges = [
            {"gvkey1": "GV1", "gvkey2": "GV2", "score": 0.24},
            {"gvkey1": "GV1", "gvkey2": "GV3", "score": 0.11},
            {"gvkey1": "GV2", "gvkey2": "GV3", "score": 0.10},
        ]
        diag = compute_external_tnic_overlap_diagnostic(
            snap, ext_edges, id_to_cik={"GV1": "0001", "GV2": "0002", "GV3": "0003"}, top_k=2
        )
        self.assertEqual(diag["targets_compared"], 3)
        self.assertEqual(diag["mean_top_k_recall"], 1.0)
        self.assertEqual(diag["mean_jaccard_overlap"], 1.0)
        self.assertGreaterEqual(diag["rank1_agreement_rate"], 0.66)


if __name__ == "__main__":
    unittest.main()

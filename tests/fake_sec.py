"""A made-up SEC with a known answer, so the whole pipeline can run offline.

`FakeSec` writes the two bulk files and every web page the pipeline downloads. The growth numbers are
planted, so we know what a correct pipeline has to find. When a firm is hit by a shock, the reason decides
what happens to the other firms in its product group:

  demand       they all move together                      -> a peer's surprise carries over
  competition  the first reporter's gain is their loss     -> a peer's surprise reverses
  firm's own   nothing happens to them                     -> a peer's surprise means nothing

The real commands run unchanged inside `offline(...)`. Only the downloads and the language models are
replaced, so this checks the plumbing and the statistics, not how well FinBERT reads real filings.

`made_up_rows` and `rows_with_shared_sources` skip the filings and return forecast rows directly, for testing the
models and the statistics on their own.

To look at a run by hand:  PYTHONPATH=src python tests/fake_sec.py /some/empty/folder
"""

import contextlib
import csv
import datetime as dt
import json
import math
from pathlib import Path
import random
import sys
from unittest import mock
import zipfile
from zoneinfo import ZoneInfo

from earnings_readthrough import cli, edgar, text_models, universe
from earnings_readthrough.clock import next_edgar_business_day
from earnings_readthrough.evidence import DEACS_CHANNELS

REPO = Path(__file__).resolve().parents[1]

# One product per group of firms, so a firm's closest peers by 10-K text are the firms in its own group.
PRODUCTS = {
    3531: ["hydraulic excavators", "asphalt pavers", "tower hoists", "aerial lifts"],
    3674: ["analog converters", "image sensors", "power transistors", "timing chips"],
    3714: ["brake calipers", "fuel injectors", "steering racks", "axle shafts"],
    3841: ["surgical staplers", "infusion pumps", "guide catheters", "wound dressings"],
}
SENTENCES = {
    ("demand", 1): "Stronger end-market demand for {product} increased net sales across North America and Europe.",
    ("demand", -1): "Weaker end-market demand for {product} reduced net sales across North America and Europe.",
    ("competition", 1): "We gained market share from competitors in {product}, which increased net sales.",
    ("competition", -1): "We lost market share to competitors in {product}, which reduced net sales.",
    ("own", 1): "The launch of our new {product} platform increased net sales.",
    ("own", -1): "A production stoppage at our own {product} plant reduced net sales.",
    (None, 0): "Net sales for the quarter were consistent with our internal expectations.",
}
NAME_PARTS = "zor vex quan del mir tas ophi ren lux bry kel ndra ful gor hax jov wen pra sto".split()
QUARTER_NAMES = ["First", "Second", "Third", "Fourth"]
NEW_YORK = ZoneInfo("America/New_York")


def quarter_start(year, quarter):
    return dt.date(year, 3 * quarter - 2, 1)


def quarter_end(year, quarter):
    return dt.date(year, *[(3, 31), (6, 30), (9, 30), (12, 31)][quarter - 1])


def long_date(day):
    return f"{day:%B} {day.day}, {day.year}"


class FakeSec:
    """Firms, planted growth, and the filings that report it."""

    def __init__(self, folder, groups_per_industry=2, firms_per_group=6, first_year=2013, seed=23, without_table=0.03):
        self.folder = Path(folder)
        self.random = random.Random(seed)
        self.without_table = without_table
        self.pages = {}  # web address -> page text
        self.releases = {}  # press-release filing number -> what it truly says
        self.annual_reports = {}  # 10-K filing number -> the product it describes
        # One extra year up front gives the first filings a prior year to compare with.
        self.quarters = [(y, q) for y in range(first_year - 1, 2027) for q in (1, 2, 3, 4) if (y, q) <= (2026, 3)]
        self.firms = self._make_firms(groups_per_industry, firms_per_group)
        self._plant_growth()
        self._write_filings()

    def _make_firms(self, groups_per_industry, firms_per_group):
        rnd, firms = self.random, []
        names = set()
        for sic, products in PRODUCTS.items():
            for product in products[:groups_per_industry]:
                for position in range(firms_per_group):
                    name = "".join(rnd.sample(NAME_PARTS, 3)).capitalize()
                    while name in names:
                        name = "".join(rnd.sample(NAME_PARTS, 3)).capitalize()
                    names.add(name)
                    first = position == 0  # the first firm of each group always reports first
                    firms.append(
                        {
                            "cik": f"{1700000 + 37 * len(firms):010d}",
                            "sic": sic,
                            "name": f"{name} Corp",
                            "ticker": name[:4].upper() + chr(65 + len(firms) % 26),
                            "product": product,
                            "reports_first": first,
                            "report_lag_days": rnd.randint(17, 20) if first else rnd.randint(27, 44),
                            "reports_before_open": rnd.random() < 0.5,
                            "normal_growth": rnd.uniform(1, 9),
                            "demand_exposure": rnd.uniform(0.7, 1.3),
                            "base_revenue": rnd.uniform(150, 2500),
                        }
                    )
        return firms

    def _plant_growth(self):
        """Decide every firm's growth and the true reason for it. This is the known answer."""
        rnd = self.random
        self.growth, self.reason, self.revenue = {}, {}, {}
        for index, quarter in enumerate(self.quarters):
            for product in sorted({f["product"] for f in self.firms}):
                cause = rnd.choices(["demand", "competition", "own"], [0.40, 0.35, 0.25])[0]
                group_shock = rnd.gauss(0, 7)
                for firm in (f for f in self.firms if f["product"] == product):
                    if cause == "demand":
                        shock = firm["demand_exposure"] * group_shock
                    elif cause == "competition":
                        shock = group_shock if firm["reports_first"] else -0.5 * group_shock
                    else:
                        shock = rnd.gauss(0, 7)
                    key = firm["cik"], quarter
                    before = self.growth.get((firm["cik"], self.quarters[index - 1]), firm["normal_growth"])
                    drift = 0.75 * before + 0.25 * firm["normal_growth"]
                    self.growth[key] = max(-60.0, drift + shock + rnd.gauss(0, 0.7))
                    self.reason[key] = (cause, 1 if shock > 0 else -1) if abs(shock) >= 0.5 else (None, 0)
        for firm in self.firms:
            for index, quarter in enumerate(self.quarters):
                if index < 4:
                    value = firm["base_revenue"] * rnd.uniform(0.92, 1.08)
                else:
                    year_ago = self.revenue[firm["cik"], self.quarters[index - 4]]
                    value = year_ago * (1 + self.growth[firm["cik"], quarter] / 100)
                self.revenue[firm["cik"], quarter] = round(value, 1)

    def _write_filings(self):
        self.folder.mkdir(parents=True, exist_ok=True)
        with (
            zipfile.ZipFile(self.folder / "submissions.zip", "w", zipfile.ZIP_DEFLATED) as submissions,
            zipfile.ZipFile(self.folder / "companyfacts.zip", "w", zipfile.ZIP_DEFLATED) as companyfacts,
        ):
            for firm in self.firms:
                filings, facts = self._file_everything(firm)
                columns = "accessionNumber filingDate reportDate acceptanceDateTime form primaryDocument items".split()
                profile = {
                    "cik": str(int(firm["cik"])),
                    "name": firm["name"],
                    "sic": str(firm["sic"]),
                    "tickers": [firm["ticker"]],
                    "fiscalYearEnd": "1231",
                    "stateOfIncorporation": "DE",
                    "formerNames": [],
                    "filings": {"recent": dict(zip(columns, map(list, zip(*filings)))), "files": []},
                }
                xbrl = {
                    "cik": int(firm["cik"]),
                    "entityName": firm["name"],
                    "facts": {"us-gaap": {"Revenues": {"units": {"USD": facts}}}},
                }
                submissions.writestr(f"CIK{firm['cik']}.json", json.dumps(profile))
                companyfacts.writestr(f"CIK{firm['cik']}.json", json.dumps(xbrl))

    def _file_everything(self, firm):
        """File one press release and one 10-Q or 10-K per quarter; return the filing list and the XBRL facts."""
        rnd, filings, facts = self.random, [], []

        def submit(form, day, period, before_open, document, items=""):
            clock = dt.time(rnd.randint(6, 8), rnd.randint(0, 59)) if before_open else dt.time(16, rnd.randint(1, 45))
            accepted = dt.datetime.combine(day, clock, tzinfo=NEW_YORK).astimezone(dt.timezone.utc)
            number = f"{firm['cik']}-{day.year % 100:02d}-{len(filings) + 1:06d}"
            stamp = f"{accepted:%Y-%m-%dT%H:%M:%S}.000Z"
            filings.append((number, day.isoformat(), period.isoformat(), stamp, form, document, items))
            return number

        def tag_revenue(number, day, form, year, period, start, end, millions):
            facts.append(
                {
                    "start": start.isoformat(),
                    "end": end.isoformat(),
                    "val": int(round(millions * 1e6)),
                    "accn": number,
                    "fy": year,
                    "fp": period,
                    "form": form,
                    "filed": day.isoformat(),
                }
            )

        def revenue(year, first, last):
            return sum(self.revenue[firm["cik"], (year, q)] for q in range(first, last + 1))

        for year, quarter in self.quarters[4:]:
            end = quarter_end(year, quarter)
            lag = firm["report_lag_days"] + rnd.randint(-2, 2) + (6 if quarter == 4 else 0)
            release_day = next_edgar_business_day(end + dt.timedelta(lag), n_days=0)
            document = f"form8k{year}q{quarter}.htm"
            before_open = firm["reports_before_open"]
            number = submit("8-K", release_day, release_day, before_open, document, "2.02,9.01")
            self._write_press_release(firm, year, quarter, release_day, number, document)
            if quarter < 4:
                day = max(release_day, end + dt.timedelta(30)) + dt.timedelta(rnd.randint(1, 9))
                day = next_edgar_business_day(day, n_days=0)
                number = submit("10-Q", day, end, False, "q.htm")
                for y in (year, year - 1):
                    here = (number, day, "10-Q", year, f"Q{quarter}")
                    tag_revenue(*here, quarter_start(y, quarter), quarter_end(y, quarter), revenue(y, quarter, quarter))
                    if quarter > 1:
                        tag_revenue(*here, dt.date(y, 1, 1), quarter_end(y, quarter), revenue(y, 1, quarter))
            else:
                day = max(release_day, end + dt.timedelta(52)) + dt.timedelta(rnd.randint(1, 6))
                day = next_edgar_business_day(day, n_days=0)
                number = submit("10-K", day, end, False, "k.htm")
                for y in (year, year - 1):
                    tag_revenue(number, day, "10-K", year, "FY", dt.date(y, 1, 1), quarter_end(y, 4), revenue(y, 1, 4))
                self._write_annual_report(firm, number)
        return filings, facts

    def _address(self, firm, number, document):
        return f"https://www.sec.gov/Archives/edgar/data/{int(firm['cik'])}/{number.replace('-', '')}/{document}"

    def _write_press_release(self, firm, year, quarter, day, number, document):
        key = firm["cik"], (year, quarter)
        end, year_ago = quarter_end(year, quarter), quarter_end(year - 1, quarter)
        now, before = self.revenue[key], self.revenue[firm["cik"], (year - 1, quarter)]
        growth = 100 * (now / before - 1)
        cause, direction = self.reason[key]
        has_table = self.random.random() >= self.without_table
        rows = [("Net sales", 1.0), ("Cost of sales", 0.65), ("Gross profit", 0.35), ("Net income", 0.08)]
        table = (
            f"<table><tr><th>(In millions)</th><th>Three Months Ended {long_date(end)}</th>"
            f"<th>Three Months Ended {long_date(year_ago)}</th></tr>"
            + "".join(f"<tr><td>{n}</td><td>{now * s:,.1f}</td><td>{before * s:,.1f}</td></tr>" for n, s in rows)
            + "</table>"
        )
        exhibit = f"ex991q{quarter}{year}.htm"
        self.pages[self._address(firm, number, exhibit)] = (
            f"<html><body><p>{firm['name']} Reports {QUARTER_NAMES[quarter - 1]} Quarter {year} Results</p>"
            f"<p>CLEVELAND, {long_date(day)} /PRNewswire/ -- {firm['name']} (NYSE: {firm['ticker']}) today announced "
            f"financial results for the {QUARTER_NAMES[quarter - 1].lower()} quarter ended {long_date(end)}.</p>"
            f"<p>Net sales were ${now:,.1f} million for the quarter, {'an increase' if growth >= 0 else 'a decrease'} "
            f"of {abs(growth):.1f}% from ${before:,.1f} million in the prior-year quarter. "
            f"{SENTENCES[cause, direction].format(product=firm['product'])}</p>"
            "<p>Gross margin was 35.0% of net sales. The company continued to manage operating expenses and working "
            "capital with discipline during the quarter.</p>"
            "<p>Cash provided by operating activities supported capital expenditures, dividends and the repayment of "
            f"borrowings.</p>{table if has_table else ''}"
            "<p>Forward-looking statements: this release contains statements that involve risks and uncertainties, "
            "including changes in demand and competition.</p></body></html>"
        )
        self.pages[self._address(firm, number, document)] = (
            f"<html><body><p>FORM 8-K</p><p>Item 2.02 Results of Operations and Financial Condition. On "
            f"{long_date(day)}, {firm['name']} issued a press release announcing its financial results for the quarter "
            f"ended {long_date(end)}. A copy is furnished as Exhibit 99.1.</p>"
            "<p>Item 9.01 Financial Statements and Exhibits.</p></body></html>"
        )
        listing = [{"name": n, "type": "text.gif", "size": "9000"} for n in (document, exhibit)]
        self.pages[self._address(firm, number, "index.json")] = json.dumps({"directory": {"item": listing}})
        self.releases[number] = {
            "cik": firm["cik"],
            "product": firm["product"],
            "period_end": end.isoformat(),
            "cause": cause,
            "direction": direction,
            "growth": growth,
            "has_table": has_table,
        }

    def _write_annual_report(self, firm, number):
        product = firm["product"]
        business = (
            f"We design, manufacture and sell {product} for industrial and commercial customers. Our {product} are sold "
            f"through distributors and direct sales teams, and customers select {product} for durability, precision and "
            f"service life. Development of {product} remains a priority, and our {product} compete on performance. "
        )
        self.annual_reports[number] = product
        self.pages[self._address(firm, number, "k.htm")] = (
            f"<html><body><p>FORM 10-K</p><p>Standard Industrial Classification Code {firm['sic']}</p>"
            "<p>TABLE OF CONTENTS</p><p>Item 1. Business ...... 3</p><p>Item 1A. Risk Factors ...... 12</p>"
            f"<div>Item 1. Business</div><p>{firm['name']} is a manufacturer. {business * 4}</p>"
            "<div>Item 1A. Risk Factors</div><p>Our results may vary.</p></body></html>"
        )


def read_reason(text):
    """What a careful human reader marks on a sheet: demand, competition, firm's own (0 or 1), and the direction."""
    text = text.lower()
    demand = int("end-market demand" in text)
    competition = int("market share" in text)
    own = int("launch of our new" in text or "production stoppage" in text)
    return demand, competition, own, (-1 if "reduced net sales" in text else 1)


def fill_review_sheets(drive):
    """Play the human reviewer: complete every sheet that `export-v2-annotations` wrote."""
    for path in sorted((Path(drive) / "nlp_v2" / "annotations").glob("*.csv")):
        with path.open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        for row in rows:
            if "label_D_0_1" in row:
                demand, competition, own, sign = read_reason(row["neutered_window_text"])
                row.update(label_D_0_1=demand, label_C_0_1=competition, label_F_0_1=own)
                row.update(label_D_dir_neg1_0_pos1=demand * sign, label_C_dir_neg1_0_pos1=competition * sign)
                row.update(label_F_dir_neg1_0_pos1=own * sign)
            elif "release_D_0_1" in row:
                demand, competition, own, _ = read_reason(row["neutered_sales_windows_digest"])
                row.update(release_D_0_1=demand, release_C_0_1=competition, release_F_0_1=own)
                row.update(missed_evidence_in_full_release_0_1=0)
            elif "human_tuple_correct_0_1" in row:
                row.update(human_tuple_correct_0_1=1, human_timing_violation_0_1=0)
            elif "human_shared_product_or_customer_market_0_1" in row:
                row.update(human_shared_product_or_customer_market_0_1=1, supporting_passage="same products")
        if rows:
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)


def encode_like_finbert(texts, **_):
    """Stand-in for FinBERT: one clear direction per cause, plus a little noise that depends only on the text."""
    vectors = []
    for text in texts:
        demand, competition, own, _sign = read_reason(text)
        noise = random.Random(text)
        vector = [demand, competition, own, 1 - max(demand, competition, own)]
        vector += [noise.gauss(0, 0.1) for _ in range(12)]
        length = math.sqrt(sum(x * x for x in vector))
        vectors.append([x / length for x in vector])
    return vectors


@contextlib.contextmanager
def offline(sec):
    """Replace the downloads and FinBERT with the made-up SEC. Everything else is the real code."""

    async def fetch(_session, url, _limiter, max_retries=4):
        return (sec.pages[url], "ok") if url in sec.pages else (None, "http_404")

    def bulk_file(url, *_args, **_kwargs):
        return sec.folder / url.rsplit("/", 1)[-1]

    with (
        mock.patch.object(universe, "download_bulk_zip_if_needed", bulk_file),
        mock.patch.object(edgar, "_fetch_url_text", fetch),
        mock.patch.object(cli, "encode_windows_with_frozen_finbert_colab", encode_like_finbert),
        mock.patch.object(text_models, "encode_windows_with_frozen_finbert_colab", encode_like_finbert),
    ):
        yield


def small_world_settings(folder, protocol="protocol_v2.toml"):
    """Copy the real settings file, changing only what a small world needs."""
    text = (REPO / "configs" / protocol).read_text(encoding="utf-8")
    changes = {
        "gbt_iter_grid = [25, 50, 100]": "gbt_iter_grid = [2]",  # the tree model is slow in plain Python
        "min_unique_sources_per_quarter = 10": "min_unique_sources_per_quarter = 6",  # only 8 groups here
    }
    for old, new in changes.items():
        if protocol == "protocol_v2.toml" and old not in text:
            raise ValueError(f"{protocol} no longer has the line: {old}")
        text = text.replace(old, new)
    path = Path(folder) / protocol
    path.write_text(text, encoding="utf-8")
    return path


def run_command(name, drive, config, **options):
    """Run one command the way the notebook does."""
    argv = ["pipeline", "--config", str(config), "--drive-dir", str(drive), "--scratch-dir", str(drive)]
    argv += ["--user-agent", "offline test"]
    for key, value in options.items():
        argv += ["--" + key.replace("_", "-"), str(value)]
    with mock.patch.object(sys, "argv", argv + [name]):
        cli.main()


def run_first_peer_study(sec, drive, shuffles=20):
    """The three-cause study, start to finish: ingest, download, label, train, check the gates, open the test."""
    config = small_world_settings(sec.folder)
    with offline(sec):
        run_command("ingest-panel", drive, config, start_year=2013)
        run_command("fetch-filings", drive, config)
        run_command("export-v2-annotations", drive, config)
        fill_review_sheets(drive)
        run_command("train-v2-window-encoder", drive, config)
        run_command("evaluate-v2-qc-gates", drive, config)
        run_command("run-v2-sealed-eval", drive, config, permutations=shuffles)
        run_command("archive-prospective-forecasts", drive, config)
    return Path(drive) / "results_v2_sealed"


def save_language_model_scores(sec, drive):
    """Stand-in for the GPU steps of the all-peers study: the scores a perfect reader would have saved."""
    import numpy as np
    import pandas as pd

    channel_of = {"demand": 0, "competition": 2, "own": 4}  # positions in DEACS_CHANNELS
    products = sorted({firm["product"] for firm in sec.firms})

    def one_hot(position, size=16):
        return [1.0 if i == position else 0.0 for i in range(size)]

    scores, releases, spans = [], [], []
    for number, truth in sec.releases.items():
        row = {"accession_number": number, "cik": truth["cik"], "student_tone": 0.5 * truth["direction"]}
        for position, channel in enumerate(DEACS_CHANNELS):
            stated = channel_of.get(truth["cause"]) == position
            row[f"stu_{channel}_score"] = 0.8 * truth["direction"] if stated else 0.0
        scores.append(row)
        releases.append(one_hot(8 + channel_of.get(truth["cause"], 6)))
        spans.append(one_hot(products.index(truth["product"])))
    folder = Path(drive) / "nlp"
    folder.mkdir(exist_ok=True)
    pd.DataFrame(scores).to_parquet(folder / "student_predictions_masked.parquet")
    np.savez_compressed(
        folder / "student_embeddings_masked.npz",
        accessions=np.asarray(list(sec.releases), dtype="U32"),
        release_embeddings=np.asarray(releases, dtype=np.float16),
        has_driver_span=np.ones(len(releases), dtype=bool),
        driver_span_embeddings=np.asarray(spans, dtype=np.float16),
    )
    pd.DataFrame(
        {"accession_number": number, "paragraph_embeddings": [one_hot(products.index(product)), one_hot(15)]}
        for number, product in sec.annual_reports.items()
    ).to_parquet(folder / "item1_paragraph_embeddings.parquet")


def run_all_peers_study(sec, drive, start_year=2018, shuffles=100):
    """The seven-cause study: number-only models first, then the models that read the reasons."""
    config = small_world_settings(sec.folder, "protocol_v1.toml")
    with offline(sec):
        run_command("ingest-panel", drive, config, start_year=start_year)
        run_command("fetch-filings", drive, config)
        run_command("run-baselines", drive, config)
        save_language_model_scores(sec, drive)
        run_command("run-full-eval", drive, config, permutations=shuffles)
    return Path(drive) / "results_final"


def made_up_rows(seed=314):
    """Forecast rows where demand news carries over (+0.65 per point) and competition news reverses (-0.75)."""
    rng = random.Random(seed)
    rows = []
    quarters = [
        ("2017Q1", "train", "2017-04-18", "2017-05-06"),
        ("2017Q2", "train", "2017-07-18", "2017-08-06"),
        ("2017Q3", "train", "2017-10-18", "2017-11-06"),
        ("2017Q4", "train", "2018-01-18", "2018-02-06"),
        ("2018Q1", "train", "2018-04-18", "2018-05-06"),
        ("2018Q2", "train", "2018-07-18", "2018-08-06"),
        ("2018Q3", "train", "2018-10-18", "2018-11-06"),
        ("2018Q4", "train", "2019-01-18", "2019-02-06"),
        ("2020Q1", "validation", "2020-04-18", "2020-05-06"),
        ("2020Q2", "validation", "2020-07-18", "2020-08-06"),
        ("2020Q3", "validation", "2020-10-18", "2020-11-06"),
        ("2020Q4", "validation", "2021-01-18", "2021-02-06"),
        ("2022Q1", "historical_test", "2022-04-18", "2022-05-06"),
        ("2022Q2", "historical_test", "2022-07-18", "2022-08-06"),
        ("2022Q3", "historical_test", "2022-10-18", "2022-11-06"),
        ("2022Q4", "historical_test", "2023-01-18", "2023-02-06"),
    ]
    for cq, sp, tau_d, rev_d in quarters:
        for s2 in (35, 36):
            for src_k in range(4):
                regime = "D" if (src_k % 2 == 0) else "C"
                s = rng.uniform(-7.5, 7.5)
                d_sc = 0.90 if regime == "D" else 0.0
                c_sc = 0.90 if regime == "C" else 0.0
                for t_sub in range(2):
                    tid = s2 * 100 + src_k * 2 + t_sub
                    b_iq = rng.uniform(-3.0, 11.0)
                    rev = (
                        -0.22 * b_iq
                        + 0.15 * s
                        + 0.65 * s * d_sc
                        - 0.75 * s * c_sc
                        + rng.gauss(0.0, 0.25)
                    )
                    rows.append(
                        {
                            "row_id": f"{tid}_{cq}",
                            "cik": f"{tid:010d}",
                            "ticker": f"T{tid}",
                            "sic": s2 * 100 + 31,
                            "sic2": s2,
                            "sector": f"sic_{s2}",
                            "period_end": f"{cq[:4]}-06-30",
                            "calendar_quarter": cq,
                            "fiscal_quarter_hint": f"Q{cq[-1]}",
                            "split_name": sp,
                            "forecast_tau_et": f"{tau_d}T23:59:59-04:00",
                            "target_earliest_reveal_et": f"{rev_d}T08:00:00-04:00",
                            "num_announced_tnic_peers": 1,
                            "sigma_i_pp": 3.0,
                            "b_target_pp": b_iq,
                            "y_lag1_pp": b_iq,
                            "y_lag2_pp": b_iq * 0.5,
                            "y_lag3_pp": 2.0,
                            "y_lag4_pp": 3.0,
                            "log_prior_year_rev": 20.5,
                            "days_since_quarter_close": 18.0,
                            "y_target_pp": b_iq + rev,
                            "r_target_revision_pp": rev,
                            "is_recast_denominator": 1 if (src_k == 3 and t_sub == 1) else 0,
                            "primary_source_cik": f"SRC_{s2}_{src_k}",
                            "primary_source_ticker": f"S{s2}{src_k}",
                            "primary_source_8k_accession": f"ACC_{s2}_{cq}_{src_k}",
                            "primary_source_b_pp": 3.0,
                            "primary_source_surprise_pp": s,
                            "primary_source_yoy_pp": 3.0 + s,
                            "primary_source_log_prior_rev": 21.0,
                            "primary_source_cosine": 0.48,
                            "other_early_sic2_count": 3,
                            "other_early_sic2_median_surprise_pp": 0.0,
                            "source_D_score": d_sc,
                            "source_C_score": c_sc,
                            "source_F_score": 0.0,
                            "source_dict_D_score": d_sc,
                            "source_dict_C_score": c_sc,
                            "source_dict_F_score": 0.0,
                            "source_has_any_driver_evidence": 1,
                            "source_has_offsetting_driver": 0,
                            "primary_source_basis_differs": 0,
                            "source_total_sentences": 12,
                            "source_lm_net_tone": 0.12 if s > 0 else -0.12,
                            "source_D_span_text": "End-market demand rose." if d_sc > 0 else "",
                            "source_C_span_text": "Customers switched from rivals." if c_sc > 0 else "",
                        }
                    )
    return rows


def rows_with_shared_sources(
    *, seed=2026, c_slope=-0.65, n_c_sources_per_q=2, targets_per_source=2, singleton_cells_only=False
):
    """The same idea with several targets per source, a few planted misses, and every column the report needs."""
    rng = random.Random(seed)
    rows = []
    quarters = [
        ("2017Q1", "train", "2017-03-31", "2017-04-17", "2017-05-05"),
        ("2017Q2", "train", "2017-06-30", "2017-07-17", "2017-08-05"),
        ("2017Q3", "train", "2017-09-30", "2017-10-17", "2017-11-05"),
        ("2017Q4", "train", "2017-12-31", "2018-01-17", "2018-02-05"),
        ("2018Q1", "train", "2018-03-31", "2018-04-17", "2018-05-05"),
        ("2018Q2", "train", "2018-06-30", "2018-07-17", "2018-08-05"),
        ("2018Q3", "train", "2018-09-30", "2018-10-17", "2018-11-05"),
        ("2018Q4", "train", "2018-12-31", "2019-01-17", "2019-02-05"),
        ("2020Q1", "validation", "2020-03-31", "2020-04-17", "2020-05-05"),
        ("2020Q2", "validation", "2020-06-30", "2020-07-17", "2020-08-05"),
        ("2020Q3", "validation", "2020-09-30", "2020-10-17", "2020-11-05"),
        ("2020Q4", "validation", "2020-12-31", "2021-01-17", "2021-02-05"),
        ("2022Q1", "historical_test", "2022-03-31", "2022-04-18", "2022-05-09"),
        ("2022Q2", "historical_test", "2022-06-30", "2022-07-18", "2022-08-09"),
        ("2022Q3", "historical_test", "2022-09-30", "2022-10-18", "2022-11-09"),
        ("2022Q4", "historical_test", "2022-12-31", "2023-01-18", "2023-02-09"),
    ]
    for cq, sp, pe_d, tau_d, rev_d in quarters:
        is_edt = cq[-2:] in {"Q1", "Q2", "Q3"}
        tz_suf = "-04:00" if is_edt else "-05:00"
        for s2 in (35, 36):
            n_src = 1 if singleton_cells_only else (2 + n_c_sources_per_q)
            for src_k in range(n_src):
                is_d = src_k < (1 if singleton_cells_only else 2)
                s = rng.uniform(-7.0, 7.0)
                if abs(s) < 1.5:
                    s = 3.5 if s >= 0 else -3.5
                d_sc = 0.88 if is_d else 0.0
                c_sc = 0.0 if is_d else 0.86
                for t_sub in range(targets_per_source):
                    tid = s2 * 1000 + src_k * 10 + t_sub
                    b_iq = rng.uniform(-2.0, 9.0)
                    noise = rng.gauss(0.0, 0.25)
                    # Inject two realistic unexpected counter-regime shocks in historical_test to generate failure cases
                    if sp == "historical_test" and s2 == 36 and src_k == 0 and t_sub == 1 and cq in {"2022Q2", "2022Q4"}:
                        noise = -1.6 * s
                    rev = -0.20 * b_iq + 0.15 * s + 0.65 * s * d_sc + c_slope * s * c_sc + noise
                    rows.append(
                        {
                            "row_id": f"{tid}_{cq}",
                            "clock_mode": "first_peer_plus_1bd",
                            "cik": f"{tid:010d}",
                            "ticker": f"T{tid}",
                            "sic": s2 * 100 + 31,
                            "sic2": s2,
                            "sector": f"sic_{s2}",
                            "period_end": pe_d,
                            "calendar_quarter": cq,
                            "tau_month": tau_d[:7],
                            "fiscal_quarter_hint": f"Q{cq[-1]}",
                            "split_name": sp,
                            "graph_as_of_date": pe_d,
                            "latest_10k_accession_pit": f"0000{tid}-21-000001",
                            "tnic_hhi": 0.25,
                            "primary_source_available_et": f"{tau_d[:8]}15T16:10:00{tz_suf}",
                            "forecast_tau_et": f"{tau_d}T23:59:59{tz_suf}",
                            "target_earliest_reveal_et": f"{rev_d}T08:00:00{tz_suf}",
                            "num_announced_tnic_peers": 1,
                            "num_strict_aligned_peers": 1,
                            "num_staggered_peers": 0,
                            "sigma_i_pp": 3.0,
                            "b_target_pp": round(b_iq, 4),
                            "y_lag1_pp": round(b_iq, 4),
                            "y_lag2_pp": round(0.5 * b_iq, 4),
                            "y_lag3_pp": 2.0,
                            "y_lag4_pp": 3.0,
                            "log_prior_year_rev": 20.4,
                            "days_since_quarter_close": 18.0,
                            "actual_days_until_target_reports": 21,
                            "y_target_pp": round(b_iq + rev, 4),
                            "orig_vintage_y_target_pp": round(b_iq + rev, 4),
                            "r_target_revision_pp": round(rev, 4),
                            "is_recast_denominator": 1 if (src_k == n_src - 1 and t_sub == 1 and not singleton_cells_only) else 0,
                            "recast_wedge_pp": 0.0,
                            "has_discontinued_ops_tag": 0,
                            "primary_source_cik": f"SRC_{s2}_{src_k}",
                            "primary_source_ticker": f"S{s2}{src_k}",
                            "primary_source_8k_accession": f"0001-{s2}-{cq}-{src_k}",
                            "primary_source_ex99_sha256": f"sha256_{s2}_{cq}_{src_k}",
                            "primary_source_b_pp": 3.0,
                            "primary_source_surprise_pp": round(s, 4),
                            "primary_source_yoy_pp": round(3.0 + s, 4),
                            "primary_source_log_prior_rev": 21.0,
                            "primary_source_cosine": 0.45,
                            "primary_source_shared_terms": "hydraulic_pumps;industrial_valves",
                            "primary_source_sign_mismatch": int((3.0 + s > 0 and s < 0) or (3.0 + s < 0 and s > 0)),
                            "primary_source_basis_differs": 1 if src_k == 0 else 0,
                            "primary_source_is_recast": 0,
                            "other_early_sic2_count": 2,
                            "other_early_sic2_median_surprise_pp": 0.0,
                            "source_D_score": d_sc,
                            "source_C_score": c_sc,
                            "source_F_score": 0.0,
                            "source_dict_D_score": d_sc,
                            "source_dict_C_score": c_sc,
                            "source_dict_F_score": 0.0,
                            "source_has_any_driver_evidence": 1,
                            "source_has_offsetting_driver": 0,
                            "source_has_mixed_segment_scope": 1 if t_sub == 0 else 0,
                            "source_total_sentences": 14,
                            "source_lm_net_tone": 0.14 if s > 0 else -0.14,
                            "source_D_span_text": "Construction demand strengthened across North America." if d_sc > 0 else "",
                            "source_C_span_text": "Customers switched from competing manufacturers." if c_sc > 0 else "",
                            "source_F_span_text": "",
                            "source_offsetting_span_text": "",
                        }
                    )
    return rows


if __name__ == "__main__":
    out = Path(sys.argv[1])
    run_first_peer_study(FakeSec(out / "sec"), out / "first_peer")
    run_all_peers_study(FakeSec(out / "sec_all_peers", groups_per_industry=1, first_year=2018), out / "all_peers")

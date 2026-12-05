"""Refresh the dated sample of registered product rows from DRAP's public price index."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from hashlib import sha256
from html.parser import HTMLParser
import json
from pathlib import Path
import re
from urllib.request import Request, urlopen

from .symptoms import ROOT


PRICE_INDEX = "https://e.dra.gov.pk/public/price"
SNAPSHOT_FILE = ROOT / "config/drap_snapshot.json"
# Sample pages across the index, including pages with the reviewed influenza listings.
SAMPLE_PAGES = (
    1, 11, 25, 50, 100, 143, 148, 155, 215, 221, 231, 237, 243, 252, 261, 300,
    400, 455, 500, 600, 635, 700, 731, 800, 900, 902, 906, 1000, 1001, 1011, 1075,
)
# Keep existing classroom policy IDs tied to their DRAP licence identifiers.
MANUFACTURER_IDS = {
    "000514": "ARSONS", "000136": "HILTON", "000597": "HIGH_Q", "000799": "TITLIS",
    "000257": "MEDIPAK", "000052": "CCL", "000584": "AMARANT", "000072": "SAMI",
    "000444": "MASS", "000702": "SANTE", "000767": "FAAS", "000782": "HORIZON",
    "000340": "WERRICK", "000911": "BIOGEN",
}
LEGACY_NAMES = {
    "106262": "Arsomivir", "042218": "Ozenta", "089180": "Oslem",
    "106021": "Oselvir", "107264": "Mediosta",
}


class PriceTable(HTMLParser):
    def __init__(self):
        super().__init__()
        self.rows = []
        self.row = None
        self.cell = None

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.row = []
        elif tag == "td" and self.row is not None:
            self.cell = []

    def handle_data(self, data):
        value = " ".join(data.split())
        if value and self.cell is not None:
            self.cell.append(value)

    def handle_endtag(self, tag):
        if tag == "td" and self.cell is not None:
            self.row.append(self.cell)
            self.cell = None
        elif tag == "tr" and self.row is not None:
            if self.row:
                self.rows.append(self.row)
            self.row = None


def parse_products(html, source):
    table = PriceTable()
    table.feed(html)
    items = []
    for row in table.rows:
        if len(row) < 3 or not all(row[:3]):
            continue
        product, registration, manufacturer = row[:3]
        registration = " ".join(registration)
        if not re.fullmatch(r"[0-9]{1,20}", registration):
            continue
        licence = next((value for value in manufacturer[1:] if re.match(r"(?:DML|DSL):", value)), "")
        match = re.fullmatch(r"(?:DML|DSL):\s*([A-Za-z0-9-]+)", licence)
        if match:
            licence_id = match[1]
            fallback_id = f"{licence[:3]}_{licence_id.upper().replace('-', '_')}"
            manufacturer_id = MANUFACTURER_IDS.get(licence_id, fallback_id)
        else:
            name_digest = sha256(manufacturer[0].casefold().encode()).hexdigest()[:12].upper()
            manufacturer_id = f"MAKER_{name_digest}"
        composition = " ".join(product[1:])
        ingredient = "oseltamivir" if re.search(r"\boseltamivir\b", composition, re.IGNORECASE) else ""
        items.append({
            "product": LEGACY_NAMES.get(registration, product[0]),
            "registration": registration,
            "manufacturer": manufacturer[0],
            "manufacturer_id": manufacturer_id,
            "listed_composition": composition,
            "drug": ingredient,
            "source": source,
        })
    if not items:
        raise ValueError(f"DRAP returned no recognizable product rows at {source}.")
    return items


def fetch_page(page):
    source = f"{PRICE_INDEX}?page={page}"
    request = Request(source, headers={"User-Agent": "ClinicalGovernance classroom DRAP snapshot"})
    with urlopen(request, timeout=25) as response:
        html = response.read().decode(response.headers.get_content_charset() or "utf-8")
    return parse_products(html, source)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", required=True, type=date.fromisoformat,
                        help="Local date the public product pages are retrieved (YYYY-MM-DD).")
    parser.add_argument("--output", type=Path, default=SNAPSHOT_FILE)
    args = parser.parse_args()

    items = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        for page_items in pool.map(fetch_page, SAMPLE_PAGES):
            for item in page_items:
                saved = items.get(item["registration"])
                if saved is None or (not saved["listed_composition"] and item["listed_composition"]):
                    items[item["registration"]] = item
    missing = LEGACY_NAMES.keys() - items.keys()
    if missing:
        raise ValueError(f"The selected pages no longer contain reviewed registrations: {', '.join(sorted(missing))}.")
    snapshot = {"retrieved_on": args.date.isoformat(), "source": PRICE_INDEX, "source_pages": list(SAMPLE_PAGES),
                "items": list(items.values())}
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(f"Saved {len(items)} distinct DRAP registrations from {len(SAMPLE_PAGES)} public pages.")


if __name__ == "__main__":
    main()

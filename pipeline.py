"""Paper fact-checker pipeline. Read top to bottom: each step is one function.

Steps:
  1. select_papers  - BRD4 papers that ChEMBL curated AND that have open-access full text
  2. fetch_papers   - download each paper's full-text XML and save a readable text version
  3. read_image_tables - a local vision model (Qwen3-VL) turns tables published as pictures into text
  4. extract_claims - a local LLM agent (Qwen3-4B) reads each paper and returns structured claims
  5. resolve_claims - map each compound label or name to a ChEMBL molecule
  6. lookup_chembl  - fetch ChEMBL's records for those molecules on the target
  7. compare_same_paper - check each claim against ChEMBL's record from the same paper
  8. cross_paper_check  - check each claim against what other papers report for the compound
"""

import argparse
import functools
import hashlib
import json
import math
import re
import time
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Literal

import pandas as pd
import requests
import torch
from pydantic import BaseModel, ConfigDict, ValidationError
from PIL import Image
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoProcessor, AutoTokenizer

import config


# ---------------------------------------------------------------- helpers

def http_get(url: str, params: dict | None = None, as_json: bool = True) -> dict | str | None:
    """GET a URL with a disk cache, so reruns never hit the network twice. Returns None on 404."""
    key = hashlib.sha1(json.dumps([url, params], sort_keys=True).encode()).hexdigest()
    path = config.CACHE_DIR / f"{key}.{'json' if as_json else 'txt'}"
    if path.exists():
        text = path.read_text()
        return json.loads(text) if as_json else text
    for attempt in range(5):
        try:
            resp = requests.get(url, params=params, timeout=90)
        except requests.RequestException:
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)  # back off on timeouts and dropped connections
            continue
        if resp.status_code == 404:
            return None
        if resp.ok:
            break
        time.sleep(2 ** attempt)  # back off on 5xx / rate limits
    resp.raise_for_status()
    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(resp.text)
    return resp.json() if as_json else resp.text


def chembl_get_all(resource: str, params: dict) -> list[dict]:
    """Fetch every page of a ChEMBL REST resource (e.g. 'activity') and return all rows."""
    rows, offset = [], 0
    while True:
        page = http_get(f"{config.CHEMBL_API}/{resource}.json", {**params, "limit": 1000, "offset": offset})
        rows += page[{"activity": "activities"}.get(resource, resource + "s")]
        if not page["page_meta"]["next"]:
            return rows
        offset += 1000


# ---------------------------------------------------------------- step 1: select papers

def chembl_documents_for_target(target_chembl_id: str) -> pd.DataFrame:
    """List the literature documents ChEMBL took activity data from for this target,
    with how many activity records each one contributed."""
    acts = chembl_get_all("activity", {"target_chembl_id": target_chembl_id, "only": "document_chembl_id"})
    counts = Counter(a["document_chembl_id"] for a in acts)
    ids = list(counts)
    docs = []
    for i in range(0, len(ids), 200):
        docs += chembl_get_all("document", {
            "document_chembl_id__in": ",".join(ids[i:i + 200]),
            "only": "document_chembl_id,pubmed_id,doi,journal,year,src_id,doc_type,title",
        })
    df = pd.DataFrame(docs)
    df["n_chembl_records"] = df["document_chembl_id"].map(counts)
    df = df[(df["src_id"] == 1) & (df["doc_type"] == "PUBLICATION")]  # literature only, no deposited screens
    print(f"  ChEMBL: {len(acts)} activity records from {len(ids)} documents; {len(df)} are journal papers")
    return df


def open_access_lookup(docs: pd.DataFrame) -> pd.DataFrame:
    """Ask Europe PMC which of these papers are in the open-access subset; add a 'pmcid' column."""
    pmids = [str(int(p)) for p in docs["pubmed_id"].dropna()]
    dois = docs.loc[docs["pubmed_id"].isna() & docs["doi"].notna(), "doi"].tolist()
    terms = [f"EXT_ID:{p}" for p in pmids] + [f'DOI:"{d}"' for d in dois]
    by_pmid, by_doi = {}, {}
    for i in range(0, len(terms), 50):
        query = f"({' OR '.join(terms[i:i + 50])}) AND OPEN_ACCESS:Y"
        res = http_get(f"{config.EUROPEPMC_API}/search", {"query": query, "format": "json",
                                                           "resultType": "lite", "pageSize": 1000})
        for r in res["resultList"]["result"]:
            if r.get("pmcid"):
                by_pmid[r.get("pmid")] = r["pmcid"]
                by_doi[(r.get("doi") or "").lower()] = r["pmcid"]
    docs = docs.copy()
    pmid_str = docs["pubmed_id"].map(lambda p: str(int(p)) if pd.notna(p) else None)
    docs["pmcid"] = pmid_str.map(by_pmid).fillna(docs["doi"].str.lower().map(by_doi))
    return docs


def select_papers(target: str, n: int) -> pd.DataFrame:
    """Step 1: pick up to n open-access papers that ChEMBL curated for the target,
    preferring papers with more ChEMBL records (more claims we can check)."""
    print(f"[select] {target}: finding ChEMBL source papers with open-access full text")
    docs = open_access_lookup(chembl_documents_for_target(config.TARGET_CHEMBL_IDS[target]))
    oa = docs[docs["pmcid"].notna()]
    usable = oa[oa["n_chembl_records"] >= config.MIN_CHEMBL_RECORDS_PER_PAPER]
    print(f"  open access: {len(oa)} of {len(docs)} papers; "
          f"{len(usable)} have >= {config.MIN_CHEMBL_RECORDS_PER_PAPER} ChEMBL records")
    return usable.sort_values(["n_chembl_records", "year"], ascending=False).head(n)


# ---------------------------------------------------------------- step 2: fetch papers

XLINK_HREF = "{http://www.w3.org/1999/xlink}href"


def jats_to_text(xml: str, image_tables: dict[str, str] | None = None) -> str:
    """Turn a JATS full-text XML article into plain text. Tables become one row per line
    with cells separated by ' | ', followed by their footnotes (which often hold the units).
    Tables published only as images get their rows from image_tables (image file -> rows read
    by the vision model) and are marked "(read from image)"."""
    root = ET.fromstring(xml)
    out = []

    def text_of(el) -> str:
        return " ".join("".join(el.itertext()).split())

    title = root.find(".//article-title")
    if title is not None:
        out.append(f"# {text_of(title)}")
    abstract = root.find(".//abstract")
    if abstract is not None:
        out.append(f"## Abstract\n{text_of(abstract)}")

    def walk(el, depth: int) -> None:
        for child in el:
            tag = child.tag
            if tag == "sec":
                head = child.find("title")
                if head is not None:
                    out.append(f"{'#' * min(depth, 4)} {text_of(head)}")
                walk(child, depth + 1)
            elif tag == "p":
                out.append(text_of(child))
                walk_tables(child)
            elif tag == "table-wrap":
                table_text(child)
            elif tag == "table-wrap-group":
                walk(child, depth)

    def walk_tables(el) -> None:
        for tw in el.iter("table-wrap"):
            table_text(tw)

    def table_text(tw) -> None:
        label, caption = tw.find("label"), tw.find("caption")
        # A table can be several images (often a core-structure drawing, then the data table).
        pieces = [(image_tables or {}).get(g.get(XLINK_HREF), "") for g in tw.iter("graphic")]
        from_image = "\n".join(line for piece in pieces for line in piece.split("\n")
                               if line.strip() and line.strip() != "[structure]"
                               and not re.fullmatch(r"[|:\s-]+", line))  # markdown divider rows
        rows = list(tw.iter("tr"))
        out.append(f"[TABLE] {text_of(label) if label is not None else ''} "
                   f"{text_of(caption) if caption is not None else ''}".strip()
                   + (" (read from image)" if from_image and not rows else ""))
        for row in rows:
            out.append(" | ".join(text_of(c) for c in row if c.tag in ("td", "th")))
        if from_image and not rows:
            out.extend(line for line in from_image.split("\n") if line.strip())
        foot = tw.find("table-wrap-foot")
        if foot is not None:
            out.append(f"[TABLE NOTES] {text_of(foot)}")
        out.append("[END TABLE]")

    body = root.find(".//body")
    if body is not None:
        walk(body, 2)
    for tw in root.findall(".//floats-group/table-wrap"):  # some journals put tables at the end
        table_text(tw)
    return "\n\n".join(line for line in out if line.strip())


def fetch_papers(papers: pd.DataFrame) -> pd.DataFrame:
    """Step 2: download full-text XML for each paper, save XML and text to data/papers/,
    and write data/papers/index.csv. Papers without retrievable full text are dropped."""
    print(f"[fetch] downloading full text for {len(papers)} papers")
    config.PAPERS_DIR.mkdir(parents=True, exist_ok=True)
    kept = []
    for row in papers.itertuples():
        try:
            xml = http_get(f"{config.EUROPEPMC_API}/{row.pmcid}/fullTextXML", as_json=False)
        except requests.HTTPError:  # Europe PMC answers 500 for papers it cannot serve
            xml = None
        if not xml:
            print(f"  {row.pmcid}: no full text available, skipped")
            continue
        text = jats_to_text(xml)
        (config.PAPERS_DIR / f"{row.pmcid}.xml").write_text(xml)
        (config.PAPERS_DIR / f"{row.pmcid}.txt").write_text(text)
        n_tables = text.count("[TABLE]")
        print(f"  {row.pmcid}: {row.journal} {row.year}, {row.n_chembl_records} ChEMBL records, "
              f"{len(text):,} chars, {n_tables} tables")
        kept.append(row.Index)
    index = papers.loc[kept]
    index.to_csv(config.PAPERS_DIR / "index.csv", index=False)
    print(f"  saved {len(index)} papers to {config.PAPERS_DIR}")
    return index


# ---------------------------------------------------------------- step 3: read image tables

VISION_PROMPT = """Transcribe this table into plain text, exactly as printed.
Write one line per table row, with cells separated by " | ". Start with the header row(s).
Copy every number and symbol exactly (<, >, ≥, ±, /, parentheses, footnote letters).
Write [structure] for a cell that only holds a chemical structure drawing.
Output only the table lines, nothing else."""


def image_table_refs(xml: str) -> list[tuple[str, str, str | None]]:
    """List (table label, image file name, CDN path) for each image of a table published only as images.
    The CDN path comes from a <?cloudpmc-path ...?> note in the raw XML (newer PMC records only;
    the parser drops these notes, so a regex finds them). None means no public download link."""
    refs = []
    for tw in ET.fromstring(xml).iter("table-wrap"):
        if tw.find(".//tr") is not None:
            continue
        label = tw.find("label")
        for graphic in tw.iter("graphic"):  # every image of the table, in order
            href = graphic.get(XLINK_HREF)
            m = re.search(r'xlink:href="' + re.escape(href) + r'(?:\.\w+)?"><\?cloudpmc-path (blobs/\S+?)\?>', xml)
            refs.append(("".join(label.itertext()) if label is not None else "Table", href,
                         m.group(1) if m else None))
    return refs


def download_file(url: str, path) -> bool:
    """Download a binary file once (kept on disk); returns False if it cannot be fetched."""
    if path.exists():
        return True
    for attempt in range(4):
        try:
            resp = requests.get(url, timeout=90)
            if resp.ok and resp.headers.get("content-type", "").startswith("image"):
                path.write_bytes(resp.content)
                return True
        except requests.RequestException:
            pass
        time.sleep(2 ** attempt)
    return False


def transcribe_table_image(path, model, processor, device: str) -> str:
    """Ask the vision model to write a table image out as ' | '-separated text rows."""
    image = Image.open(path).convert("RGB")
    image.thumbnail((config.VISION_MAX_SIDE, config.VISION_MAX_SIDE))  # fewer image tokens, same text
    messages = [{"role": "user", "content": [{"type": "image", "image": image},
                                             {"type": "text", "text": VISION_PROMPT}]}]
    inputs = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                           return_dict=True, return_tensors="pt").to(device)
    n_in = inputs["input_ids"].shape[1]
    for penalty in (1.0, 1.1):  # a reply that runs to the token cap is usually stuck repeating itself
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=config.VISION_MAX_NEW_TOKENS, do_sample=False,
                                    temperature=None, top_p=None, top_k=None, repetition_penalty=penalty)
        if output.shape[1] - n_in < config.VISION_MAX_NEW_TOKENS:
            break
    else:
        return ""  # still looping after the retry: keep nothing rather than garbage
    text = processor.decode(output[0, n_in:], skip_special_tokens=True).strip()
    # Drop trailing empty cells and lines that are only drawings ("[structure] | [structure] | ...").
    lines = [re.sub(r"(\s*\|\s*)+$", "", line) for line in text.split("\n")]
    return "\n".join(l for l in lines if l.strip() and set(re.split(r"\s*\|\s*", l.strip())) != {"[structure]"})


def read_image_tables(papers: pd.DataFrame) -> None:
    """Step 3: tables published only as pictures have no text rows. Download each image from PMC,
    have a local vision model (Qwen3-VL) write it out as text rows (cached next to the image),
    and rebuild the paper's text with those rows filled in."""
    todo = {p: image_table_refs((config.PAPERS_DIR / f"{p}.xml").read_text()) for p in papers.pmcid}
    print(f"[images] {sum(map(len, todo.values()))} table images; reading them with {config.VISION_MODEL_ID}")
    config.IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    model = None
    for pmcid, refs in todo.items():
        transcripts = {}
        for label, href, cdn_path in refs:
            image = config.IMAGES_DIR / f"{pmcid}_{Path(cdn_path or href).name}"
            cache = image.with_suffix(".txt")
            if not cache.exists():
                if cdn_path is None:
                    print(f"  {pmcid} {label}: no public image link in the XML, skipped")
                    continue
                if not download_file(f"https://cdn.ncbi.nlm.nih.gov/pmc/{cdn_path}", image):
                    print(f"  {pmcid} {label}: image not available, skipped")
                    continue
                if model is None:  # load only when there is something new to read
                    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
                    processor = AutoProcessor.from_pretrained(config.VISION_MODEL_ID)
                    model = AutoModelForImageTextToText.from_pretrained(
                        config.VISION_MODEL_ID, dtype=torch.float32 if device == "cpu" else torch.float16).to(device)
                t0 = time.time()
                cache.write_text(transcribe_table_image(image, model, processor, device))
                print(f"  {pmcid} {label}: {cache.read_text().count(chr(10)) + 1} rows in {time.time() - t0:.0f}s")
            transcripts[href] = cache.read_text()
        xml = (config.PAPERS_DIR / f"{pmcid}.xml").read_text()
        (config.PAPERS_DIR / f"{pmcid}.txt").write_text(jats_to_text(xml, transcripts))
    if model is not None:  # free the GPU memory for the text model
        del model
        torch.mps.empty_cache() if torch.backends.mps.is_available() else None


# ---------------------------------------------------------------- step 4: extract claims

class Claim(BaseModel):
    """One activity value reported in a paper. value_text is the value exactly as printed;
    relation and value are parsed from it by code, not by the model."""
    model_config = ConfigDict(extra="ignore")
    compound_label: str
    compound_name: str | None = None
    activity_type: Literal["IC50", "Ki", "Kd", "EC50", "pIC50", "pKi", "pKd", "pEC50"]
    value_text: str
    relation: Literal["=", "<", ">", "~"]
    value: float
    unit: str = ""
    bromodomain: Literal["BD1", "BD2", "tandem", "unspecified"] = "unspecified"
    assay_format: Literal["AlphaScreen", "TR-FRET", "FP", "BROMOscan", "ITC", "NanoBRET",
                          "other", "unspecified"] = "unspecified"
    assay_kind: Literal["biochemical", "cellular"] = "biochemical"
    source_location: str = ""
    source_quote: str = ""  # the line of the paper holding both label and value ("" if not found)
    from_image: bool = False  # True if the value came from a table read by the vision model


SYSTEM_PROMPT = """You extract BRD4 activity data from one piece of a medicinal chemistry paper.

Report every value that measures a compound's potency or affinity against BRD4 (bromodomain 1,
bromodomain 2, or both): IC50, Ki, Kd, EC50, or their p-forms (pIC50, pKd, ...). Include reference
compounds such as JQ1. Skip other proteins (BRD2, BRD3, BRDT, CBP, ...), cell proliferation or
viability, thermal shift (ΔTm), and percent inhibition at one concentration.

Write one line per value, with 7 fields separated by " | ":
label | name | type | value | unit | bromodomain | assay
- label: the compound's label in the paper ("12b", "(+)-JQ1")
- name: drug or code name if it has one (JQ1, I-BET762), else -
- type: IC50, Ki, Kd, EC50, pIC50, pKi, pKd or pEC50
- value: copied exactly as printed, including "<", ">" or "± error" (e.g. 0.21 ± 0.02)
- unit: as printed (nM, μM); - for p-values
- bromodomain: BD1, BD2, tandem or unspecified
- assay: AlphaScreen, TR-FRET, FP, BROMOscan, ITC, NanoBRET, other or unspecified

Rules: never convert, round or fix a value. A table's column header usually gives the unit and the
bromodomain; apply it to every row. Table notes often name the assay. Skip "n.d." and blank cells.
If there is nothing to report, write only: NONE
Write nothing except these lines.

Example input:
[TABLE] Table 1 Inhibition of BRD4 bromodomains
cpd | BRD4 BD1 IC50 (μM) | BRD4 BD2 IC50 (μM)
7a | 0.21 ± 0.02 | 1.4
JQ1 | 0.077 | 0.033
[TABLE NOTES] IC50 values determined by AlphaScreen.
Example output:
7a | - | IC50 | 0.21 ± 0.02 | μM | BD1 | AlphaScreen
7a | - | IC50 | 1.4 | μM | BD2 | AlphaScreen
JQ1 | JQ1 | IC50 | 0.077 | μM | BD1 | AlphaScreen
JQ1 | JQ1 | IC50 | 0.033 | μM | BD2 | AlphaScreen

Some tables are turned around: proteins are rows and compounds are columns. The label is always
the compound, never a protein name like BRD4(1). Skip statistics rows such as R2.
Example input:
[TABLE] Table 3 Potency of compounds 9 and 12 (AlphaScreen)
 | 9 | 12
target | ΔTm °C | pIC50 | ΔTm °C | pIC50
BRD4(1) | 3.1 | 6.2 | 4.0 | 7.1
CREBBP | 1.2 | 5.0 | 0.4 | <4
Example output:
9 | - | pIC50 | 6.2 | - | BD1 | AlphaScreen
12 | - | pIC50 | 7.1 | - | BD1 | AlphaScreen

If a compound's identity is unclear, you may call the search_chembl tool first. It never changes a value."""


TOOLS = [{"type": "function", "function": {
    "name": "search_chembl",
    "description": "Search ChEMBL molecules by name or synonym. Returns up to 5 matches with "
                   "ChEMBL ID, preferred name and synonyms.",
    "parameters": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
}}]


def search_chembl(name: str) -> list[dict]:
    """Tool: find ChEMBL molecules matching a compound name. Exact synonym or preferred-name
    matches come first; ChEMBL's free-text search (which ranks poorly) is only the fallback."""
    url = f"{config.CHEMBL_API}/molecule.json"
    for params, match in (({"molecule_synonyms__molecule_synonym__iexact": name}, "exact synonym"),
                          ({"pref_name__iexact": name}, "exact name")):
        molecules = http_get(url, params)["molecules"]
        if molecules:
            break
    else:
        try:  # ChEMBL's search rejects some short words (stop words such as 'Me') with a 400
            molecules = http_get(f"{config.CHEMBL_API}/molecule/search.json", {"q": name, "limit": 5})["molecules"]
        except requests.HTTPError:
            molecules = []
        match = "text search (check carefully)"
    return [{"chembl_id": m["molecule_chembl_id"], "pref_name": m["pref_name"], "match": match,
             "synonyms": sorted({s["molecule_synonym"] for s in m.get("molecule_synonyms") or []})[:8]}
            for m in molecules[:5]]


ACTIVITY_RE = re.compile(r"\b(p?IC50|IC 50|p?K[id]|pKD|p?EC50)\b|[nμµ]M\b", re.I)


def chunk_paper(text: str) -> list[tuple[str, str]]:
    """Split a paper into the pieces the small model reads one at a time: each table that
    mentions activity data (long tables split into row groups, header repeated), plus the
    text paragraphs that mention activity values. Returns (location, chunk) pairs."""
    chunks = []
    for table in re.findall(r"\[TABLE\].*?\[END TABLE\]", text, re.S):
        lines = [l for l in table.split("\n") if l.strip() and l != "[END TABLE]"]
        caption = [l for l in lines if l.startswith("[TABLE]")]
        notes = [l for l in dict.fromkeys(lines) if l.startswith("[TABLE NOTES]")]
        rows = [l for l in lines if not l.startswith("[TABLE")]
        if not rows or not ACTIVITY_RE.search(table):
            continue  # a table published as an image (no text rows), or one without activity data
        label = re.match(r"\[TABLE\]\s*(Table\s*\S+)?", table).group(1) or "Table"
        head, body = rows[:2], rows[2:]  # the first two rows usually hold the column headers
        for i in range(0, max(len(body), 1), config.CHUNK_ROWS):
            chunks.append((label.strip(), "\n".join(caption + head + body[i:i + config.CHUNK_ROWS] + notes)))
    prose = re.sub(r"\[TABLE\].*?\[END TABLE\]", "", text, flags=re.S)
    paragraphs = [p for p in prose.split("\n\n") if ACTIVITY_RE.search(p) and re.search(r"\d", p)]
    block = ""
    for p in paragraphs:  # group paragraphs into chunks of a few thousand characters
        if block and len(block) + len(p) > config.CHUNK_CHARS:
            chunks.append(("Text", block))
            block = ""
        block += p + "\n\n"
    if block:
        chunks.append(("Text", block))
    return chunks


@functools.cache
def load_model() -> tuple:
    """Load Qwen3 and its tokenizer once (downloaded on first use, then cached on disk).
    Runs on the Apple GPU (mps), an NVIDIA GPU (cuda) or the CPU, whichever is available."""
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_ID)
    dtype = torch.float32 if device == "cpu" else torch.float16
    model = AutoModelForCausalLM.from_pretrained(config.MODEL_ID, dtype=dtype).to(device)
    print(f"  loaded {config.MODEL_ID} on {device}")
    return tokenizer, model, device


def generate(messages: list[dict]) -> str:
    """Run the local model on a conversation and return its reply (greedy, so runs repeat exactly)."""
    tokenizer, model, device = load_model()
    prompt = tokenizer.apply_chat_template(messages, tools=TOOLS, tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False)
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=config.MAX_NEW_TOKENS, do_sample=False,
                                temperature=None, top_p=None, top_k=None)
    reply = tokenizer.decode(output[0, inputs.input_ids.shape[1]:], skip_special_tokens=False)
    return reply.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()


def parse_value(text: str) -> tuple[str, float] | None:
    """Turn a printed value such as '0.21 ± 0.02', '<10' or '≥ 5.3' into (relation, number)."""
    m = re.match(r"\s*([<>≤≥~≈]?)\s*=?\s*(-?\d+(?:\.\d+)?(?:[eE]-?\d+)?)", text.replace(",", ""))
    if not m:
        return None
    relation = {"≤": "<", "≥": ">", "≈": "~", "": "="}.get(m.group(1), m.group(1))
    return relation, float(m.group(2))


def number_finder(number: str, footnotes: bool = False):
    """A search for the number as a value on its own: not part of a word or label ('IC50', 'MX-1',
    '3a'), and not one end of a range ('14–36 nM', '180 nM–2.3 μM'). In tables a letter right
    after the number is a footnote mark ('1.5b'), so allow it there."""
    letter = "" if footnotes else r"(?![a-z](?![A-Za-z]))"
    pattern = re.compile(rf"(?<![\w.])(?<![A-Za-z]-){re.escape(number)}(?!\d){letter}")
    def search(text: str):
        for m in pattern.finditer(text):
            if re.match(r"\s*(?:[nμµu]?M)?\s*[–-]\s*\d", text[m.end():]):
                continue
            if re.search(r"\d\s*(?:[nμµu]?M)?\s*[–-]\s*$", text[max(0, m.start() - 8):m.start()]):
                continue
            return m
        return None
    return search


def cells_of(row: str) -> list[str]:
    return [c.strip() for c in row.split(" | ")]


def under_header_label(label: str, kind: str | None, row: str, header: list[str], has_number) -> bool:
    """For a turned-around table (compounds as columns, proteins as rows), is the value in a
    column that belongs to this compound? A compound's header cell may span several data columns
    (e.g. ΔTm and pIC50 for each compound); then the sub-header must name the measurement too."""
    cells = cells_of(row)
    hits = [i for i, c in enumerate(cells) if has_number(c)]
    for h in header:
        head = cells_of(h)
        where = [j for j, c in enumerate(head) if c.lower() == label.lower()]
        if not where or len(head) < 2:
            continue
        j = where[0]
        if len(head) == len(cells):
            cols = {j}
        elif (len(cells) - 1) % (len(head) - 1) == 0 and j >= 1:
            span = (len(cells) - 1) // (len(head) - 1)
            cols = set(range(1 + (j - 1) * span, 1 + j * span))
        else:
            return False
        sub = next((cells_of(s) for s in header if s != h and len(cells_of(s)) == len(cells)), None)
        for i in hits:
            if i not in cols:
                continue
            if sub and kind and len(cols) > 1 and not re.search(rf"(?<![a-z]){re.escape(kind)}", sub[i], re.I):
                continue  # e.g. a ΔTm column next to the pIC50 column
            return True
    return False


def ground_claim(label: str, value_text: str, chunk: str, kind: str | None = None) -> str:
    """Find the table row or sentence of the chunk that holds the printed value as a whole number
    and the compound label as a whole word. In a turned-around table the label sits in a header
    row, and the value must then be in that compound's column (and in the column for the claimed
    measurement, if the header says). Captions and table notes don't count. Returns the row or
    sentence as the claim's quote, or '' if not found."""
    m = re.search(r"\d+(?:\.\d+)?", value_text)
    if not m:
        return ""
    has_number, in_cell = number_finder(m.group()), number_finder(m.group(), footnotes=True)
    has_label = re.compile(rf"(?<![\w.]){re.escape(label)}(?![\w]|\.\d)", re.I).search
    rows = [l for l in chunk.split("\n") if " | " in l and not l.startswith("[TABLE")]
    header = rows[:2]
    for row in rows:
        if in_cell(row) and (has_label(row) or under_header_label(label, kind, row, header, in_cell)):
            return row.strip()
    prose = "\n".join(l for l in chunk.split("\n") if not l.startswith("[TABLE") and " | " not in l)
    for sentence in re.split(r"(?<=[.;])\s+", prose.replace("\n", " ")):
        if has_number(sentence) and has_label(sentence):
            return sentence.strip()
    return ""


# Cells the model sometimes mistakes for a compound label: protein names (from selectivity
# tables), R-group substituents and drawing placeholders.
NOT_A_COMPOUND = re.compile(
    r"(BRD\d|BRDT|BRD4\(\d\)|EP300|CBP|CREBBP|BAZ\w*|ATAD\w*|TAF\w*|BRPF\d|PCAF|SMARCA\d|TRIM\d+|"
    r"R\d?'?|[XYZ]|H|HN|NH2?|OH|Me|Et|Ac|Ph|#|\[structure\]|cpd|compound|VCB|Brd4\s?BD[12]|.*;.*)", re.I)


ACTIVITY_TYPES = {t.lower(): t for t in ("IC50", "Ki", "Kd", "EC50", "pIC50", "pKi", "pKd", "pEC50")}
ASSAY_FORMATS = ("AlphaScreen", "TR-FRET", "FP", "BROMOscan", "ITC", "NanoBRET", "other", "unspecified")
ASSAY_NAMES = {a.lower(): a for a in ASSAY_FORMATS} | {
    "fret": "TR-FRET", "htrf": "TR-FRET", "tr fret": "TR-FRET", "alphalisa": "AlphaScreen",
    "alpha screen": "AlphaScreen", "fluorescence polarization": "FP", "bromoscan": "BROMOscan",
    "-": "unspecified", "": "unspecified"}


OTHER_PROTEIN = re.compile(
    r"(?:\b|(?<=Sm))(BRD[23789]|BRDT|BRPF\d|TAF1L?|CBP|CREBBP|EP300|p300|BAZ\d\w?|CECR2|ATAD2B?|SMARCA\d|PCAF|"
    r"PB1|TRIM\d+|BPTF|GCN5L?\d?|PHIP|SP1\d\d|KAT2[AB]|PLK-?1|JAK\d|ERK\d?|ALK\w*)\b", re.I)


def names_other_protein(text: str) -> bool:
    return bool(OTHER_PROTEIN.search(text)) and "BRD4" not in text.upper()


def sentence_protein_is_other(sentence: str, value: str) -> bool:
    """Which protein does a value in a sentence belong to? If the words right after it say
    ("130 nM against BRD4", "470 nM against ALK"), that protein; otherwise the protein named
    last before it ("PLK1, IC50 = 0.83 nM"), or the first one after it. Names used to describe
    a compound ("a JAK2 inhibitor") are not counted."""
    at = re.search(rf"(?<![\d.]){re.escape(value)}(?![\d])", sentence)
    if not at:
        return names_other_protein(sentence)
    describes = r"(?=[\s/\w-]{0,12}(?:inhibitor|ligand|probe|-selective))"
    mentions = sorted([(m.start(), True) for m in re.finditer(OTHER_PROTEIN.pattern + describes.replace("(?=", "(?!"), sentence, re.I)]
                      + [(m.start(), False) for m in re.finditer(r"BRD4", sentence, re.I)])
    after = sentence[at.end():]
    after = after[:next((m.start() for m in re.finditer(r"(?<![A-Za-z(\d.])\d", after)), len(after))]
    if re.match(r"\s*\S*\s*\)?\s*(?:against|for|toward|towards|on|at)\b", after):
        if "BRD4" in after.upper():
            return False
        if OTHER_PROTEIN.search(after):
            return True
    before = [m for m in mentions if m[0] < at.start()]
    later = [m for m in mentions if m[0] > at.start()]
    nearest = before[-1] if before else later[0] if later else None
    return bool(nearest and nearest[1])


def from_other_protein(quote: str, value: str, chunk: str) -> bool:
    """True if the value belongs to another protein: a sentence that names another protein but
    never BRD4, a table row that starts with one (proteins as rows), or a column headed by one."""
    cells = [x.strip() for x in quote.split(" | ")]
    if len(cells) < 2:
        return sentence_protein_is_other(quote, value)
    if names_other_protein(cells[0]):
        return True
    lines = chunk.split("\n")
    header = next((l for l in lines[1:] if " | " in l), "")
    column = next((i for i, cell in enumerate(cells) if value in cell), None)
    head_cells = header.split(" | ")
    return column is not None and column < len(head_cells) and names_other_protein(head_cells[column])


CELL_WORDS = re.compile(
    r"\bcells?\b|cellular|cell[- ](?:line|growth|viability|based)|cytotox|antiprolif|proliferat|"
    r"growth inhibition|\bGI50|whole blood|\bhWB\b|\bp?DC50|\bD_?max|MV4[;-]?11|MOLM-?13|RS4;?11|"
    r"HL-?60|THP-?1|HeLa|HEK-?293|MDA-MB|\bIL-6\b|MCP-1|c-?Myc|reporter|\bMTS\b|CellTiter|\bCTG\b|"
    r"in vivo|xenograft|schistosom", re.I)


def cell_context(quote: str, value: str, chunk: str) -> bool:
    """True if the value is a cell (or organism) measurement, not binding to the BRD4 protein.
    Sentences: the words just before the value and up to the next number ('IL-6 from THP-1 cells
    (IC50 = 13 nM)', '724 nM cellular potency'), or the shared tail of a '..., respectively' list.
    Tables: the value's column header, or a caption about cells only. NanoBRET (BRD4 target
    engagement in cells) and windows that name a binding assay ('in a TR-FRET methodology') or
    say 'biochemical' are kept."""
    keep = re.compile(r"NanoBRET|biochemical|AlphaScreen|AlphaLISA|FRET|HTRF|\bITC\b|BROMOscan|\bFP\b|polarization", re.I)
    number = re.search(r"\d+(?:\.\d+)?", value)
    if not number:
        return False
    cells = cells_of(quote)
    find = number_finder(number.group(), footnotes=len(cells) > 1)
    if len(cells) < 2:
        at = find(quote)
        if not at:
            return False
        after = quote[at.end():]
        after = after[:next((m.start() for m in re.finditer(r"(?<![A-Za-z(\d.;-])\d|\.(?=\d|\s|$)", after)), len(after))]
        window = quote[max(0, at.start() - 70):at.start()] + after
        resp = re.search(r"respectively", quote[at.end():])
        if resp:  # '... 794 and 616 nM, respectively, in an MTS cytotoxicity assay'
            tail = quote[at.end():at.end() + resp.end() + 60]
            window += re.split(r"\.(?=\d|\s|$)", tail[resp.start():], maxsplit=1)[0] + quote[at.end():at.end() + resp.start()]
        return bool(CELL_WORDS.search(window)) and not keep.search(window)
    lines = chunk.split("\n")
    header = [l for l in lines if " | " in l and not l.startswith("[TABLE")][:2]
    biochem = re.compile(r"bind|AlphaScreen|FRET|ITC|BROMOscan|\bK[dDi]\b|biochem|inhibition of BRD|"
                         r"BRD4\S* IC50|BD[12]|BRD4\s?\(", re.I)
    caption = " ".join(l for l in lines if l.startswith("[TABLE]"))
    for about in (caption, caption + " " + " ".join(header)):
        if CELL_WORDS.search(about) and not biochem.search(about):
            return True  # a table about cells only (by its caption, or caption and headers)
    column = next((i for i, c in enumerate(cells) if find(c)), None)
    if column is None:
        return False
    for h in header:
        head = cells_of(h)
        if len(head) == len(cells) and CELL_WORDS.search(head[column]) and not keep.search(head[column]):
            return True
    return False


def parse_claim_line(line: str, location: str, chunk: str) -> list[Claim]:
    """Parse one 'label | name | type | value | unit | bromodomain | assay' line into claims.
    A paired cell such as '8.0 / 6.2' with bromodomain 'BD1 / BD2' becomes two claims."""
    fields = [f.strip() for f in line.split("|")]
    if len(fields) != 7:
        return []
    label, name, kind, value_text, unit, bromodomain, assay = fields
    # Tidy spelling the model varies: 'KD' -> 'Kd', 'BRD4 IC50' -> 'IC50', 'FRET' -> 'TR-FRET'.
    kind = re.sub(r"^BRD4(?:\s*\(?BD[12]\)?)?\s+", "", kind)
    kind = ACTIVITY_TYPES.get(kind.lower(), kind)
    assay = ASSAY_NAMES.get(assay.lower(), assay if assay in ASSAY_FORMATS else "other")
    bromodomain = re.sub(r"\b(?:BRD4\s*|BD4\s*)?\(?(?:BD)?([12])\)", r"BD\1", bromodomain)  # BRD4(1) -> BD1
    if NOT_A_COMPOUND.fullmatch(label):
        return []
    if re.match(r"[<>≤≥~]?\s*\d+(?:\.\d+)?\s*[–-]\s*\d", value_text):
        return []  # a range ('30–90'), not one value
    values, domains = re.split(r"\s*/\s*", value_text), bromodomain.split("/")
    if len(values) > 1 and len(values) != len(domains):
        return []  # a paired value we cannot assign to bromodomains
    if len(values) == 1:
        domains = [bromodomain]
    claims = []
    for value, domain in zip(values, domains):
        parsed = parse_value(value)
        if parsed is None:
            continue
        quote = ground_claim(label, value.strip(), chunk, kind)
        if quote and from_other_protein(quote, value.strip(), chunk):
            continue
        if quote and assay != "NanoBRET" and cell_context(quote, value.strip(), chunk):
            continue  # a cell or organism measurement, not binding to BRD4
        try:
            claims.append(Claim(
                compound_label=label, compound_name=None if name in ("-", "") else name,
                activity_type=kind, value_text=value.strip(), relation=parsed[0], value=parsed[1],
                unit="" if unit == "-" else unit, bromodomain=domain.strip(), assay_format=assay,
                assay_kind="cellular" if assay == "NanoBRET" else "biochemical",
                source_location=location, source_quote=quote,
                from_image="(read from image)" in chunk.split("\n")[0]))
        except ValidationError:
            continue
    return claims


def run_agent(paper_id: str, location: str, chunk: str) -> str:
    """The agent loop for one chunk: the model may call search_chembl and gets the result back,
    until it answers with claim lines. Returns (valid claims, number of lines rejected)."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Paper {paper_id}, {location}:\n\n{chunk}"}]
    for turn in range(config.MAX_AGENT_TURNS):
        reply = generate(messages)
        calls = re.findall(r"<tool_call>(.*?)</tool_call>", reply, re.S)
        if not calls:
            break
        messages.append({"role": "assistant", "content": reply})
        for raw in calls:
            try:
                name = json.loads(raw)["arguments"]["name"]
                output = json.dumps(search_chembl(name))
            except (json.JSONDecodeError, KeyError, TypeError, requests.RequestException) as e:
                name, output = raw.strip()[:60], f"Tool call failed: {e}"
            print(f"      turn {turn + 1}: search_chembl({name!r}) -> {output[:90]}")
            messages.append({"role": "tool", "content": output})
    return reply


def parse_reply(reply: str, location: str, chunk: str) -> tuple[list[Claim], int]:
    """Turn the model's final reply into claims. Returns (claims, number of lines rejected)."""
    lines = [l for l in reply.split("\n") if l.strip() and l.strip() != "NONE" and "<tool_call>" not in l]
    parsed = [parse_claim_line(l, location, chunk) for l in lines]
    return [c for group in parsed for c in group], sum(1 for group in parsed if not group)


def extract_claims(papers: pd.DataFrame) -> pd.DataFrame:
    """Step 4: run the agent on every chunk of every paper, parse its replies into claims, drop
    duplicates, and flag claims whose value is not found next to the compound's label.
    The model's raw replies are cached per paper in data/claims/, so the slow model runs once
    and changes to the parsing rules only need a re-parse."""
    print(f"[extract] {config.MODEL_ID} reading {len(papers)} papers")
    config.CLAIMS_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for paper in papers.itertuples():
        chunks = chunk_paper((config.PAPERS_DIR / f"{paper.pmcid}.txt").read_text())
        cache = config.CLAIMS_DIR / f"{paper.pmcid}.json"
        replies = json.loads(cache.read_text()) if cache.exists() else None
        if replies is None or [r["location"] for r in replies] != [loc for loc, _ in chunks]:
            print(f"  {paper.pmcid}: {len(chunks)} chunks")
            replies, start = [], time.time()
            for location, chunk in chunks:
                t0 = time.time()
                replies.append({"location": location, "reply": run_agent(paper.pmcid, location, chunk)})
                print(f"    {location}: replied in {time.time() - t0:.0f}s")
            print(f"  {paper.pmcid}: {time.time() - start:.0f}s total")
            cache.write_text(json.dumps(replies, indent=1, ensure_ascii=False))
        claims, seen, rejected = [], set(), 0
        for (location, chunk), r in zip(chunks, replies):
            found, bad = parse_reply(r["reply"], location, chunk)
            rejected += bad
            for c in found:
                key = (c.compound_label, c.activity_type, c.value, c.unit, c.bromodomain, c.assay_kind)
                if key not in seen:
                    seen.add(key)
                    claims.append(c)
        grounded = sum(bool(c.source_quote) for c in claims)
        print(f"  {paper.pmcid}: {len(claims)} claims ({grounded} grounded), {rejected} reply lines rejected")
        rows += [{"pmcid": paper.pmcid, "document_chembl_id": paper.document_chembl_id, **c.model_dump(),
                  "grounded": bool(c.source_quote)} for c in claims]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- step 5: resolve compounds

def label_variants(label: str) -> list[str]:
    """Ways a paper label may be written in ChEMBL's compound_key: as printed, without citation
    superscripts ('8¹⁸' -> '8'), without a leading word ('Compound 37' -> '37'), case/space folded."""
    label = re.sub(r"[⁰¹²³⁴⁵⁶⁷⁸⁹]+$", "", label).strip()
    forms = [label, re.sub(r"^(compound|cpd|cmpd|inhibitor)\.?\s+", "", label, flags=re.I)]
    named = re.fullmatch(r"(.+?)\s*\((\w+)\)", label)  # 'I-BET151 (6)': a name plus the paper's number
    if named:
        forms += [named.group(2), named.group(1)]
    return list(dict.fromkeys(f.lower().replace(" ", "") for f in forms if f))


def get_compound_by_label(document_chembl_id: str, label: str) -> str | None:
    """Tool: the ChEMBL molecule a paper calls `label`, from ChEMBL's compound records for that
    paper (each record keeps the label the authors used, as compound_key)."""
    keys = {}
    for r in chembl_get_all("compound_record", {"document_chembl_id": document_chembl_id}):
        for key in re.split(r"\s*[;,]\s*", r["compound_key"] or ""):
            keys.setdefault(key.lower().replace(" ", ""), r["molecule_chembl_id"])
    return next((keys[v] for v in label_variants(label) if v in keys), None)


STEREO = re.compile(r"\((?:[+±-]|[RS]|rac)\)", re.I)  # stereo prefix: a different compound
NUMBER_LABEL = re.compile(r"\(?[RS+±-]*\)?-?\d+[a-z]?'?", re.I)  # '12', '7a', '(S)-12': labels, not names


def resolve_claims(claims: pd.DataFrame) -> pd.DataFrame:
    """Step 5: map each claim to a ChEMBL molecule. First the paper's own label (same document,
    via compound_key), then an exact name or synonym match for named compounds (JQ1, I-BET762).
    Claims carry no structures (papers draw them), so InChIKey matching is not possible here.
    Anything else is marked unresolved."""
    ids, how = [], []
    for c in claims.itertuples():
        chembl_id = get_compound_by_label(c.document_chembl_id, c.compound_label)
        if chembl_id is None and pd.notna(c.compound_name) and not STEREO.match(c.compound_label):
            chembl_id = get_compound_by_label(c.document_chembl_id, c.compound_name)
        if chembl_id:
            ids.append(chembl_id); how.append("paper label")
            continue
        names = [c.compound_label] + label_variants(c.compound_label)[1:]
        if not STEREO.match(c.compound_label) and pd.notna(c.compound_name):
            names.insert(0, c.compound_name)  # a '(-)-JQ1' must not borrow the name 'JQ1'
        for name in dict.fromkeys(names):
            if NUMBER_LABEL.fullmatch(name):
                continue
            hits = [h for h in search_chembl(name) if h["match"] != "text search (check carefully)"]
            if len(hits) == 1:  # exactly one exact match, or it is not safe to pick
                chembl_id = hits[0]["chembl_id"]
                break
        ids.append(chembl_id); how.append("name" if chembl_id else "unresolved")
    claims = claims.assign(molecule_chembl_id=ids, resolved_by=how)
    counts = claims.resolved_by.value_counts()
    print(f"[resolve] {len(claims)} claims: " + ", ".join(f"{n} {k}" if k == "unresolved" else f"{n} by {k}" for k, n in counts.items()))
    return claims


# ---------------------------------------------------------------- step 6: look up ChEMBL

TO_NM = {"nm": 1.0, "um": 1e3, "μm": 1e3, "µm": 1e3, "pm": 1e-3, "mm": 1e6, "m": 1e9}
POTENCY_TYPES = {"IC50", "Ki", "Kd", "EC50", "pIC50", "pKi", "pKd", "pEC50"}


def to_nm(activity_type: str, value: float, unit: str | None) -> float | None:
    """Put a potency on one scale (nM). p-values are -log10(molar): pIC50 7 = 100 nM."""
    if activity_type.startswith("p"):
        return 10 ** (9 - value)
    factor = TO_NM.get(str(unit).strip().lower())
    return value * factor if factor else None


def get_chembl_activities(molecule_ids: list[str], target_chembl_id: str) -> pd.DataFrame:
    """Tool: every ChEMBL potency record for these molecules on the target, with the fields the
    compare step needs (asked for 50 molecules at a time to keep URLs short)."""
    rows = []
    for i in range(0, len(molecule_ids), 50):
        rows += chembl_get_all("activity", {"molecule_chembl_id__in": ",".join(molecule_ids[i:i + 50]),
                                            "target_chembl_id": target_chembl_id})
    records = pd.DataFrame([{
        "molecule_chembl_id": a["molecule_chembl_id"], "document_chembl_id": a["document_chembl_id"],
        "activity_id": a["activity_id"], "standard_type": a["standard_type"],
        "standard_relation": a["standard_relation"], "standard_value": a["standard_value"],
        "standard_units": a["standard_units"], "pchembl_value": a["pchembl_value"],
        "assay_chembl_id": a["assay_chembl_id"], "assay_description": a["assay_description"],
        "data_validity_comment": a["data_validity_comment"]}
        for a in rows if a["standard_type"] in POTENCY_TYPES and a["standard_value"] is not None])
    if records.empty:  # keep the columns, so later steps work on "no records" too
        return pd.DataFrame(columns=["molecule_chembl_id", "document_chembl_id", "activity_id", "standard_type",
                                     "standard_relation", "standard_value", "standard_units", "pchembl_value",
                                     "assay_chembl_id", "assay_description", "data_validity_comment", "value_nM"])
    records["standard_value"] = records.standard_value.astype(float)
    records["value_nM"] = [to_nm(r.standard_type, r.standard_value, r.standard_units) for r in records.itertuples()]
    return records


def lookup_chembl(claims: pd.DataFrame, target: str) -> pd.DataFrame:
    """Step 6: fetch the target records of every resolved molecule, and put claims on nM too."""
    molecules = sorted(claims.molecule_chembl_id.dropna().unique())
    records = get_chembl_activities(molecules, config.TARGET_CHEMBL_IDS[target])
    print(f"[lookup] {len(records)} ChEMBL {target} records for {len(molecules)} molecules "
          f"({records.document_chembl_id.nunique() if len(records) else 0} source documents)")
    return records


# ---------------------------------------------------------------- step 7: compare with the same paper

def assay_context(description: str) -> tuple[str, str, bool]:
    """Read (bromodomain, biochemical/cellular, mutant?) from a ChEMBL assay description."""
    d = description or ""
    bd1 = re.search(r"\bBD[- ]?1\b|bromodomain[- ]?1\b|first bromodomain|BRD4\s?\(1\)", d, re.I)
    bd2 = re.search(r"\bBD[- ]?2\b|bromodomain[- ]?2\b|second bromodomain|BRD4\s?\(2\)", d, re.I)
    domain = "BD1" if bd1 and not bd2 else "BD2" if bd2 and not bd1 else "unspecified"
    kind = "cellular" if re.search(r"\bcells\b|whole blood|NanoBRET", d, re.I) else "biochemical"
    return domain, kind, bool(re.search(r"\b[A-Z]\d{2,4}[A-Z]\b mutant|\bmutant\b", d))


def type_family(activity_type: str) -> str:
    """pIC50 and IC50 are the same measurement on different scales."""
    return activity_type.removeprefix("p")


def consistent(claim_rel: str, claim_nm: float, chembl_rel: str, chembl_nm: float, tol: float) -> bool:
    """Do two values agree within tol, given '<' and '>'? ('<10 nM' agrees with '=8 nM')."""
    lo_a, hi_a = (0, claim_nm * tol) if claim_rel == "<" else (claim_nm / tol, math.inf) if claim_rel == ">" \
        else (claim_nm / tol, claim_nm * tol)
    rel = {">=": ">", "<=": "<"}.get(chembl_rel, chembl_rel)
    lo_b, hi_b = (0, chembl_nm) if rel == "<" else (chembl_nm, math.inf) if rel == ">" else (chembl_nm, chembl_nm)
    return lo_a <= hi_b and lo_b <= hi_a  # the two ranges overlap


def unit_slip(ratio: float) -> bool:
    """A ratio near 1000 or 1,000,000 (either way) looks like nM/μM/mM written wrongly."""
    r = max(ratio, 1 / ratio)
    return any(abs(r / slip - 1) <= config.UNIT_SLIP_WINDOW for slip in config.UNIT_SLIP_RATIOS)


def compare_same_paper(claims: pd.DataFrame, records: pd.DataFrame) -> pd.DataFrame:
    """Step 7: pair each claim with ChEMBL's records for the same compound from the same paper,
    in the closest assay context (same measurement type, biochemical vs cellular, bromodomain,
    wild-type protein), and label it match / mismatch / not_in_chembl / unresolved.
    When several records fit equally well, the one closest in value is used."""
    ctx = records.assay_description.map(assay_context)
    records = records.assign(domain=[c[0] for c in ctx], kind=[c[1] for c in ctx], mutant=[c[2] for c in ctx],
                             family=records.standard_type.map(type_family))
    out = []
    for c in claims.itertuples():
        row = {"status": "unresolved", "tags": "", "chembl_value_nM": None, "chembl_relation": None,
               "ratio": None, "activity_id": None, "assay_description": None, "data_validity_comment": None}
        if pd.notna(c.molecule_chembl_id):
            cand = records[(records.molecule_chembl_id == c.molecule_chembl_id)
                           & (records.document_chembl_id == c.document_chembl_id)
                           & (records.family == type_family(c.activity_type))
                           & (records.kind == c.assay_kind) & ~records.mutant]
            if c.bromodomain in ("BD1", "BD2"):  # same domain if ChEMBL says; else domain not stated
                cand = cand[cand.domain == c.bromodomain] if (cand.domain == c.bromodomain).any() \
                    else cand[cand.domain == "unspecified"]
            if cand.empty or pd.isna(c.value_nM) or c.value_nM <= 0:
                row["status"] = "not_in_chembl"
            else:
                log_gap = (cand.value_nM / c.value_nM).map(lambda r: abs(math.log10(r)) if r > 0 else math.inf)
                best = cand.loc[log_gap.idxmin()]
                ratio = c.value_nM / best.value_nM
                ok = consistent(c.relation, c.value_nM, best.standard_relation, best.value_nM, config.SAME_PAPER_TOL)
                row.update(status="match" if ok else "mismatch",
                           tags="likely_unit_slip" if not ok and unit_slip(ratio) else "",
                           chembl_value_nM=best.value_nM, chembl_relation=best.standard_relation,
                           ratio=round(ratio, 4), activity_id=best.activity_id,
                           assay_description=best.assay_description,
                           data_validity_comment=best.data_validity_comment)
        out.append(row)
    flags = pd.concat([claims.reset_index(drop=True), pd.DataFrame(out)], axis=1)
    counts = flags[flags.grounded].status.value_counts()
    print(f"[compare] grounded claims: " + ", ".join(f"{n} {k}" for k, n in counts.items())
          + f"; {(flags.tags == 'likely_unit_slip').sum()} likely unit slips")
    return flags


# ---------------------------------------------------------------- step 8: compare with other papers

def per_document_values(claims: pd.DataFrame, records: pd.DataFrame) -> pd.DataFrame:
    """One value per (paper, compound, measurement context): the geometric mean of that paper's
    values. ChEMBL records cover all papers; a claim is added only for a paper ChEMBL has nothing
    from in that context, so no paper counts twice. Only exact values ('=') are used."""
    ctx = records.assay_description.map(assay_context)
    rec = records.assign(domain=[c[0] for c in ctx], kind=[c[1] for c in ctx], mutant=[c[2] for c in ctx],
                         family=records.standard_type.map(type_family), source="ChEMBL")
    rec = rec[~rec.mutant & (rec.standard_relation == "=") & (rec.value_nM > 0)]
    rec = rec.rename(columns={"domain": "bromodomain", "kind": "assay_kind"})
    cl = claims[claims.grounded & claims.molecule_chembl_id.notna() & (claims.relation == "=")
                & (claims.value_nM > 0)].assign(family=lambda d: d.activity_type.map(type_family), source="paper")
    cl = cl.assign(bromodomain=cl.bromodomain.replace({"tandem": "unspecified"}))
    key = ["molecule_chembl_id", "family", "bromodomain", "assay_kind", "document_chembl_id"]
    both = pd.concat([rec[key + ["value_nM", "source"]], cl[key + ["value_nM", "source"]]])
    in_chembl = set(map(tuple, rec[key].values))
    both = both[(both.source == "ChEMBL") | ~both[key].apply(tuple, axis=1).isin(in_chembl)]
    both["log_nM"] = both.value_nM.map(math.log10)
    out = both.groupby(key).agg(log_nM=("log_nM", "mean"), source=("source", "first")).reset_index()
    out["value_nM"] = 10 ** out.log_nM
    return out


def cross_paper_check(flags: pd.DataFrame, records: pd.DataFrame) -> pd.DataFrame:
    """Step 8: for each grounded, resolved claim, take the values other papers report for the same
    compound in the same context (measurement type, bromodomain, biochemical vs cellular) and
    compare the claim with their median. More than CROSS_PAPER_TOL away from it = outlier.
    Needs at least 2 other papers, so one odd paper cannot make a claim look wrong."""
    docs = per_document_values(flags, records)
    groups = docs.groupby(["molecule_chembl_id", "family", "bromodomain", "assay_kind"])
    out = []
    for c in flags.itertuples():
        row = {"cross_status": "not_checked", "other_papers": 0, "other_median_nM": None,
               "other_min_nM": None, "other_max_nM": None, "cross_ratio": None}
        if c.grounded and pd.notna(c.molecule_chembl_id) and pd.notna(c.value_nM) and c.value_nM > 0:
            domain = "unspecified" if c.bromodomain == "tandem" else c.bromodomain
            key = (c.molecule_chembl_id, type_family(c.activity_type), domain, c.assay_kind)
            others = groups.get_group(key) if key in groups.groups else docs.iloc[0:0]
            others = others[others.document_chembl_id != c.document_chembl_id]
            row["other_papers"] = len(others)
            if len(others) < 2:
                row["cross_status"] = "too_few_papers"
            else:
                median = 10 ** others.log_nM.median()
                ok = consistent(c.relation, c.value_nM, "=", median, config.CROSS_PAPER_TOL)
                row.update(cross_status="consistent" if ok else "outlier",
                           other_median_nM=round(median, 4), other_min_nM=others.value_nM.min(),
                           other_max_nM=others.value_nM.max(), cross_ratio=round(c.value_nM / median, 4))
        out.append(row)
    flags = pd.concat([flags.reset_index(drop=True), pd.DataFrame(out)], axis=1)
    counts = flags.cross_status.value_counts()
    print("[cross-paper] " + ", ".join(f"{n} {k}" for k, n in counts.items()))
    return flags


def molecule_names(molecule_ids: list[str]) -> dict[str, str]:
    """ChEMBL's preferred name for each molecule (else its shortest synonym, else its ID)."""
    names = {}
    for i in range(0, len(molecule_ids), 50):
        for m in chembl_get_all("molecule", {"molecule_chembl_id__in": ",".join(molecule_ids[i:i + 50])}):
            synonyms = sorted((x["molecule_synonym"] for x in m.get("molecule_synonyms") or []), key=len)
            names[m["molecule_chembl_id"]] = m["pref_name"] or (synonyms[0] if synonyms else m["molecule_chembl_id"])
    return names


def spread_plot(flags: pd.DataFrame, records: pd.DataFrame, path: Path, n_compounds: int = 6) -> None:
    """Strip plot of the compounds reported by the most papers: one dot per paper (grey = ChEMBL,
    orange = a claim from our papers flagged as an outlier, blue = other claims)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    docs = per_document_values(flags, records)
    docs = docs[(docs.family == "IC50") & (docs.assay_kind == "biochemical") & docs.bromodomain.isin(["BD1", "BD2"])]
    top = docs.groupby("molecule_chembl_id").document_chembl_id.nunique().nlargest(n_compounds).index.tolist()
    names = molecule_names(top)
    claims = flags[flags.molecule_chembl_id.isin(top) & flags.grounded & (flags.activity_type.map(type_family) == "IC50")
                   & (flags.assay_kind == "biochemical") & flags.bromodomain.isin(["BD1", "BD2"])]
    fig, ax = plt.subplots(figsize=(9, 0.9 * 2 * len(top) + 1.2))
    rows = [(m, d) for m in top for d in ("BD1", "BD2")]
    for y, (m, d) in enumerate(rows):
        vals = docs[(docs.molecule_chembl_id == m) & (docs.bromodomain == d)].value_nM
        jitter = [((i * 0.618) % 1 - 0.5) * 0.35 for i in range(len(vals))]
        ax.scatter(vals, [y + j for j in jitter], s=18, color="#9a9a9a", alpha=0.7, zorder=2,
                   label="ChEMBL (one dot per paper)" if y == 0 else None)
        if len(vals) >= 2:
            ax.plot([10 ** vals.map(math.log10).median()] * 2, [y - 0.3, y + 0.3], color="#333", lw=1.5, zorder=3)
        c = claims[(claims.molecule_chembl_id == m) & (claims.bromodomain == d)]
        for flagged, colour, label in ((False, "#1f6fb4", "claim from our papers"), (True, "#e8740c", "claim flagged as outlier")):
            sub = c[(c.cross_status == "outlier") == flagged]
            ax.scatter(sub.value_nM, [y] * len(sub), s=55, marker="D", color=colour, edgecolor="white", zorder=4,
                       label=label if not sub.empty and label not in ax.get_legend_handles_labels()[1] else None)
    ax.set_xscale("log")
    ax.set_yticks(range(len(rows)), [f"{names[m]}  {d}  (n={docs[(docs.molecule_chembl_id == m) & (docs.bromodomain == d)].shape[0]})"
                                     for m, d in rows])
    ax.invert_yaxis()
    ax.set_xlabel("BRD4 IC50, biochemical (nM, log scale); black line = median across papers")
    ax.set_title("Same compound, different papers: how far reported IC50s spread")
    ax.grid(axis="x", which="major", color="#e5e5e5", zorder=0)
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[plot] wrote {path.name}: {', '.join(names[m] for m in top)}")


# ---------------------------------------------------------------- entry point

def main() -> None:
    parser = argparse.ArgumentParser(description="Fact-check activity values in papers against ChEMBL.")
    parser.add_argument("--target", default=config.TARGET, choices=sorted(config.TARGET_CHEMBL_IDS))
    parser.add_argument("--n", type=int, default=config.N_PAPERS, help="number of papers")
    parser.add_argument("--extract", type=int, default=None,
                        help="only run the LLM on the first N papers (default: all)")
    args = parser.parse_args()

    papers = fetch_papers(select_papers(args.target, args.n))
    read_image_tables(papers)
    claims = resolve_claims(extract_claims(papers.head(args.extract)))
    claims["value_nM"] = [to_nm(c.activity_type, c.value, c.unit) for c in claims.itertuples()]
    records = lookup_chembl(claims, args.target)
    config.RESULTS_DIR.mkdir(exist_ok=True)
    claims.to_csv(config.RESULTS_DIR / "claims.csv", index=False)
    records.to_csv(config.RESULTS_DIR / "chembl_records.csv", index=False)
    flags = cross_paper_check(compare_same_paper(claims, records), records)
    flags.to_csv(config.RESULTS_DIR / "flags.csv", index=False)
    spread_plot(flags, records, config.RESULTS_DIR / "spread_plot.png")
    print(f"  wrote claims.csv, chembl_records.csv, flags.csv and spread_plot.png to {config.RESULTS_DIR}/")


if __name__ == "__main__":
    main()

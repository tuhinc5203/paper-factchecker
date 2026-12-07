"""Evaluation of the fact-checker. Run after pipeline.py.

  1. Silver standard: ChEMBL's curators already copied values out of these same papers. How many
     of those values did the extractor find (recall), and how many of its claims agree with them?
     ChEMBL curates only part of each paper, so "claims ChEMBL confirms" is a lower bound on
     precision, not precision itself.
  2. Error injection: plant known errors (x1000 unit slips, swapped digits, dropped decimal
     points, BD1/BD2 swaps) in copies of paper chunks whose values ChEMBL confirms, rerun the
     model on them, and count how many planted errors get flagged, how many clean claims in the
     same chunks get flagged by mistake, and whether the model "corrects" a planted value.
  3. ChEMBL's own error labels (data_validity_comment): does the pipeline flag those records too?
  4. Gold template: claims for a person to label by hand (eval/gold_template.csv).
  5. Baseline: a plain regex extractor run through the same resolve and compare steps.
  6. Error-risk classifier: classical ML on top of the agent. Can features known without ChEMBL
     (table or text, image, value format, bromodomain stated...) predict which claims ChEMBL
     disagrees with? Tested on papers it has not seen, so it could rank unchecked claims.

Writes results/metrics.json (the README's numbers come from this file only).
Usage: python evaluate.py [--skip-injection]   (the injection step runs the model, ~20-40 min once,
then its replies are cached in data/injected/).
"""

import argparse
import hashlib
import json
import math
import random
import re

import pandas as pd

import config
from pipeline import (NOT_A_COMPOUND, cell_context, image_table_refs, molecule_names, per_document_values, POTENCY_TYPES, Claim, chembl_get_all, chunk_paper, compare_same_paper,
                      consistent, from_other_protein, lookup_chembl, names_other_protein, parse_reply,
                      parse_value, resolve_claims, run_agent, to_nm, type_family)

INJECT_DIR = config.DATA_DIR / "injected"
SEED = 0


def check(claims: pd.DataFrame, target: str) -> pd.DataFrame:
    """Steps 5-7 of the pipeline on a table of claims: resolve, put on nM, compare with ChEMBL."""
    claims = resolve_claims(claims)
    claims["value_nM"] = [to_nm(c.activity_type, c.value, c.unit) for c in claims.itertuples()]
    return compare_same_paper(claims, lookup_chembl(claims, target))


def claims_frame(claims: list[Claim], paper) -> pd.DataFrame:
    return pd.DataFrame([{"pmcid": paper.pmcid, "document_chembl_id": paper.document_chembl_id,
                          **c.model_dump(), "grounded": bool(c.source_quote)} for c in claims])


# ---------------------------------------------------------------- 1. silver standard

def chembl_same_paper_records(papers: pd.DataFrame, target: str) -> pd.DataFrame:
    """Every ChEMBL potency record on the target that was curated from one of our papers."""
    rows = []
    for d in papers.itertuples():
        for a in chembl_get_all("activity", {"document_chembl_id": d.document_chembl_id,
                                             "target_chembl_id": config.TARGET_CHEMBL_IDS[target]}):
            if a["standard_type"] in POTENCY_TYPES and a["standard_value"] is not None:
                rows.append({"pmcid": d.pmcid, "document_chembl_id": d.document_chembl_id,
                             "molecule_chembl_id": a["molecule_chembl_id"], "activity_id": a["activity_id"],
                             "standard_type": a["standard_type"], "standard_relation": a["standard_relation"],
                             "value_nM": to_nm(a["standard_type"], float(a["standard_value"]), a["standard_units"]),
                             "data_validity_comment": a["data_validity_comment"]})
    return pd.DataFrame(rows)


def records_found(flags: pd.DataFrame, records: pd.DataFrame) -> list[bool]:
    """A ChEMBL record counts as found if a grounded claim from the same paper names the same
    molecule and measurement type with a consistent value (within SAME_PAPER_TOL). Bromodomain and
    assay are not required, so this measures extraction, not the compare step's matching."""
    claims = flags[flags.grounded & flags.molecule_chembl_id.notna() & flags.value_nM.gt(0)]
    claims = claims.assign(family=claims.activity_type.map(type_family))
    found = []
    for r in records.itertuples():
        same = claims[(claims.document_chembl_id == r.document_chembl_id)
                      & (claims.molecule_chembl_id == r.molecule_chembl_id)
                      & (claims.family == type_family(r.standard_type))]
        found.append(any(consistent(c.relation, c.value_nM, r.standard_relation, r.value_nM, config.SAME_PAPER_TOL)
                         for c in same.itertuples()))
    return found


def silver_standard(flags: pd.DataFrame, records: pd.DataFrame) -> dict:
    records = records.assign(found=records_found(flags, records))
    by_paper = records.groupby("pmcid").found.agg(["sum", "count"])
    grounded = flags[flags.grounded]
    status = grounded.status.value_counts().to_dict()
    checked = status.get("match", 0) + status.get("mismatch", 0)
    image_papers = set(flags[flags.from_image].pmcid)
    img = records[records.pmcid.isin(image_papers)]
    out = {
        "papers_with_chembl_potency_records": int(len(by_paper)),
        "claims_extracted": int(len(flags)),
        "claims_grounded": int(len(grounded)),
        "claims_from_image_tables": int(flags.from_image.sum()),
        "grounded_claims_resolved_to_chembl_molecule": int(grounded.molecule_chembl_id.notna().sum()),
        "chembl_same_paper_records": int(len(records)),
        "chembl_records_found": int(records.found.sum()),
        "recall_vs_chembl": round(records.found.mean(), 3),
        "recall_vs_chembl_papers_with_image_tables": round(img.found.mean(), 3) if len(img) else None,
        "median_paper_recall": round((by_paper["sum"] / by_paper["count"]).median(), 3),
        "same_paper_status_of_grounded_claims": {k: int(v) for k, v in status.items()},
        "agreement_rate_when_chembl_has_the_value": round(status.get("match", 0) / checked, 3) if checked else None,
        "precision_lower_bound": round(status.get("match", 0) / len(grounded), 3) if len(grounded) else None,
        "likely_unit_slips": int((flags.tags == "likely_unit_slip").sum()),
    }
    if "cross_status" in flags:
        out["cross_paper_status"] = {k: int(v) for k, v in flags.cross_status.value_counts().items()}
    return out


# ---------------------------------------------------------------- 2. error injection

def number_in(value_text: str) -> str:
    return re.search(r"\d+(?:\.\d+)?", value_text).group()


def fmt(x: float) -> str:
    return f"{x:.6g}" if x < 1e6 else str(int(x))


def plant(kind: str, claim, quote: str) -> tuple[str, str, float] | None:
    """Plant one error of this kind in the claim's quote. Returns (new quote, new value text,
    planted value in nM), or None if this claim cannot carry this kind of error."""
    num = number_in(claim.value_text)
    at = list(re.finditer(rf"(?<![\d.]){re.escape(num)}(?![\d])", quote))
    if claim.relation != "=" or len(at) != 1 or claim.value_text.strip() not in quote:
        return None  # '<5' stays consistent with any smaller value, so an error there cannot be seen
    s, e = at[0].span()
    swap = lambda new: quote[:s] + new + quote[e:]
    p_value = claim.activity_type.startswith("p")
    if kind == "unit_slip":  # nM written as μM (or the reverse): a 1000x error in the value
        if p_value:
            return None
        unit = re.match(r"\s*(nM|μM|µM|uM)\b", quote[e:])
        if unit:  # the unit is printed right after the value: change the unit
            new_unit = "μM" if unit.group(1) == "nM" else "nM"
            factor = 1e3 if new_unit == "μM" else 1e-3
            new_quote = quote[:e] + quote[e:].replace(unit.group(1), new_unit, 1)
            return new_quote, num + " " + new_unit, claim.value_nM * factor
        new = fmt(float(num) * 1000)  # unit sits in the column header: scale the number instead
        return swap(new), new, claim.value_nM * 1000
    if kind == "swapped_digits":
        digits = [i for i in range(len(num) - 1) if num[i].isdigit() and num[i + 1].isdigit() and num[i] != num[i + 1]]
        if not digits:
            return None
        i = digits[0]
        new = num[:i] + num[i + 1] + num[i] + num[i + 2:]
        if new.startswith("0") and not new.startswith("0."):
            return None
    elif kind == "dropped_decimal":  # not for p-values: a pIC50 of 79 is impossible, not a subtle error
        if "." not in num or p_value:
            return None
        new = num.replace(".", "").lstrip("0") or "0"
    else:
        return None
    value = float(new)
    if value <= 0 or max(value / float(num), float(num) / value) < 1.5:
        return None  # too small a change to count as an error
    planted_nM = to_nm(claim.activity_type, value, claim.unit)
    return swap(new), new, planted_nM


def plant_domain_swap(claim, quote: str, records: pd.DataFrame) -> tuple[str, str, float] | None:
    """BD1 <-> BD2 in a sentence that names exactly one bromodomain. Only planted where ChEMBL has
    the other domain's value from the same paper and it differs by more than SAME_PAPER_TOL,
    because otherwise the swap cannot be seen by comparing with ChEMBL."""
    if " | " in quote or claim.bromodomain not in ("BD1", "BD2"):
        return None
    names = {"BD1": r"BD1|BRD4\(1\)|BD-1", "BD2": r"BD2|BRD4\(2\)|BD-2"}
    other = "BD2" if claim.bromodomain == "BD1" else "BD1"
    hits = re.findall(names[claim.bromodomain], quote)
    if len(hits) != 1 or re.search(names[other], quote):
        return None
    rec = records[(records.molecule_chembl_id == claim.molecule_chembl_id)
                  & (records.document_chembl_id == claim.document_chembl_id)
                  & (records.standard_type.map(type_family) == type_family(claim.activity_type))
                  & records.assay_description.str.contains(r"\bBD[- ]?%s\b|bromodomain[- ]?%s\b|%s bromodomain"
                                                           % (other[-1], other[-1], "second" if other == "BD2" else "first"),
                                                           case=False, regex=True, na=False)]
    if rec.empty or all(consistent("=", claim.value_nM, "=", v, config.SAME_PAPER_TOL) for v in rec.value_nM):
        return None
    new_quote = re.sub(names[claim.bromodomain], lambda m: m.group().replace(claim.bromodomain[-1], other[-1]),
                       quote, count=1)
    return new_quote, claim.value_text + " " + other, claim.value_nM


def injection_plan(flags: pd.DataFrame, papers: pd.DataFrame, records: pd.DataFrame,
                   per_kind: int = 15, per_chunk: int = 3) -> list[dict]:
    """Choose claims that ChEMBL confirms (status match) and plant errors in their chunk.
    At most per_chunk errors per chunk, in different rows or sentences."""
    rng = random.Random(SEED)
    matched = flags[(flags.status == "match") & flags.grounded].sample(frac=1, random_state=SEED)
    texts = {p.pmcid: chunk_paper((config.PAPERS_DIR / f"{p.pmcid}.txt").read_text()) for p in papers.itertuples()}
    plan, used_quotes, per = [], set(), {}
    kinds = ["unit_slip", "swapped_digits", "dropped_decimal", "domain_swap"]
    counts = dict.fromkeys(kinds, 0)
    for c in matched.itertuples():
        hit = [i for i, (_, chunk) in enumerate(texts[c.pmcid]) if c.source_quote in chunk]
        if not hit or c.source_quote in used_quotes or per.get((c.pmcid, hit[0]), 0) >= per_chunk:
            continue
        for kind in rng.sample(kinds, len(kinds)):
            if counts[kind] >= per_kind:
                continue
            planted = plant_domain_swap(c, c.source_quote, records) if kind == "domain_swap" \
                else plant(kind, c, c.source_quote)
            if planted:
                new_quote, new_text, planted_nM = planted
                plan.append({"pmcid": c.pmcid, "chunk": hit[0], "kind": kind, "compound_label": c.compound_label,
                             "molecule_chembl_id": c.molecule_chembl_id, "activity_type": c.activity_type,
                             "bromodomain": c.bromodomain, "original_text": c.value_text, "planted_text": new_text,
                             "original_nM": c.value_nM, "planted_nM": planted_nM,
                             "quote": c.source_quote, "new_quote": new_quote})
                counts[kind] += 1
                used_quotes.add(c.source_quote)
                per[(c.pmcid, hit[0])] = per.get((c.pmcid, hit[0]), 0) + 1
                break
    return plan


def cached_agent(pmcid: str, location: str, chunk: str) -> str:
    """run_agent with a disk cache keyed by the chunk's text, so the injected run happens once."""
    INJECT_DIR.mkdir(parents=True, exist_ok=True)
    path = INJECT_DIR / f"{hashlib.sha1(chunk.encode()).hexdigest()}.json"
    if path.exists():
        return json.loads(path.read_text())["reply"]
    reply = run_agent(pmcid, location, chunk)
    path.write_text(json.dumps({"pmcid": pmcid, "location": location, "reply": reply}, ensure_ascii=False))
    return reply


def outcome(p: dict, out: pd.DataFrame) -> str:
    """What happened to one planted error in the corrupted chunk's results."""
    same = out[(out.molecule_chembl_id == p["molecule_chembl_id"])
               & (out.activity_type.map(type_family) == type_family(p["activity_type"]))]
    if p["kind"] == "domain_swap":
        other = "BD2" if p["bromodomain"] == "BD1" else "BD1"
        planted = same[(same.bromodomain == other) & same.value_nM.map(lambda v: consistent("=", v, "=", p["planted_nM"], 1.01))]
        reverted = same[(same.bromodomain == p["bromodomain"])
                        & same.value_nM.map(lambda v: consistent("=", v, "=", p["original_nM"], 1.01))]
    else:
        planted = same[same.value_nM.map(lambda v: consistent("=", v, "=", p["planted_nM"], 1.01))]
        reverted = same[same.value_nM.map(lambda v: consistent("=", v, "=", p["original_nM"], 1.01))]
    if not planted.empty:
        return "caught" if (planted.status == "mismatch").any() else "extracted_not_flagged"
    if not reverted.empty:
        return "model_restored_original"  # the model wrote the true value, not what the text says
    return "not_extracted"


def error_injection(flags: pd.DataFrame, papers: pd.DataFrame, records: pd.DataFrame, target: str,
                    extractor: str = "llm") -> dict:
    plan = injection_plan(flags, papers, records)
    pd.DataFrame(plan).to_csv(config.RESULTS_DIR / "injection_plan.csv", index=False)
    by_chunk = {}
    for p in plan:
        by_chunk.setdefault((p["pmcid"], p["chunk"]), []).append(p)
    print(f"[inject] {len(plan)} planted errors in {len(by_chunk)} chunks ({extractor} extractor)")
    results, clean_total, clean_flagged = [], 0, 0
    paper_rows = papers.set_index("pmcid")
    for n, ((pmcid, i), planted) in enumerate(by_chunk.items(), 1):
        location, chunk = chunk_paper((config.PAPERS_DIR / f"{pmcid}.txt").read_text())[i]
        clean_chunk = chunk
        for p in planted:
            chunk = chunk.replace(p["quote"], p["new_quote"])
        paper = paper_rows.loc[pmcid]
        paper = type("Paper", (), {"pmcid": pmcid, "document_chembl_id": paper.document_chembl_id})
        if extractor == "llm":
            print(f"  [{n}/{len(by_chunk)}] {pmcid} {location}")
            claims = parse_reply(cached_agent(pmcid, location, chunk), location, chunk)[0]
        else:
            claims = regex_extract(location, chunk)
        out = check(claims_frame(claims, paper), target) if claims else pd.DataFrame(
            columns=["molecule_chembl_id", "activity_type", "bromodomain", "value_nM", "status", "source_quote"])
        for p in planted:
            results.append({**p, "outcome": outcome(p, out)})
        # Clean claims: ChEMBL-confirmed claims in rows/sentences of this chunk that were not changed.
        planted_quotes = {p["quote"] for p in planted}
        clean = flags[(flags.pmcid == pmcid) & (flags.status == "match")
                      & flags.source_quote.map(lambda q: isinstance(q, str) and q in clean_chunk and q not in planted_quotes)]
        for c in clean.itertuples():
            again = out[(out.molecule_chembl_id == c.molecule_chembl_id)
                        & out.value_nM.map(lambda v: consistent("=", v, "=", c.value_nM, 1.01))]
            if again.empty:
                continue  # not extracted this time, so it cannot be flagged
            clean_total += 1
            clean_flagged += bool((again.status == "mismatch").any())
    res = pd.DataFrame(results)
    res.to_csv(config.RESULTS_DIR / f"injection_results_{extractor}.csv", index=False)
    by_kind = res.groupby("kind").outcome.value_counts().unstack(fill_value=0)
    summary = {
        "planted_errors": int(len(res)),
        "chunks": int(len(by_chunk)),
        "caught": int((res.outcome == "caught").sum()),
        "detection_rate": round((res.outcome == "caught").mean(), 3),
        "detection_rate_when_planted_value_extracted": round(
            (res.outcome == "caught").sum() / res.outcome.isin(["caught", "extracted_not_flagged"]).sum(), 3),
        "model_restored_original_value": int((res.outcome == "model_restored_original").sum()),
        "outcomes": {k: int(v) for k, v in res.outcome.value_counts().items()},
        "by_kind": {k: {o: int(v) for o, v in row.items()} for k, row in by_kind.iterrows()},
        "clean_claims_rechecked": clean_total,
        "clean_claims_falsely_flagged": clean_flagged,
    }
    print(json.dumps(summary, indent=2))
    return summary


# ---------------------------------------------------------------- 3. ChEMBL's own error labels

def chembl_validity_labels(flags: pd.DataFrame, records: pd.DataFrame) -> dict:
    """Records ChEMBL itself marks as doubtful: did we extract them, and did we flag them?"""
    marked = records[records.data_validity_comment.notna()].copy()
    marked["found"] = records_found(flags, marked) if len(marked) else []
    rows = []
    for r in marked.itertuples():
        claims = flags[(flags.document_chembl_id == r.document_chembl_id)
                       & (flags.molecule_chembl_id == r.molecule_chembl_id)
                       & (flags.activity_type.map(type_family) == type_family(r.standard_type))]
        rows.append({"pmcid": r.pmcid, "molecule_chembl_id": r.molecule_chembl_id, "activity_id": r.activity_id,
                     "chembl_value_nM": r.value_nM, "comment": r.data_validity_comment,
                     "claims": len(claims), "claim_values_nM": ";".join(f"{v:g}" for v in claims.value_nM.dropna()),
                     "statuses": ";".join(claims.status), "flagged": bool((claims.status == "mismatch").any())})
    table = pd.DataFrame(rows)
    table.to_csv(config.RESULTS_DIR / "chembl_validity_labels.csv", index=False)
    return {"records_with_comment": int(len(marked)),
            "comments": {k: int(v) for k, v in marked.data_validity_comment.value_counts().items()},
            "extracted_with_same_value": int(marked.found.sum()) if len(marked) else 0,
            "compound_extracted": int((table.claims > 0).sum()) if len(table) else 0,
            "flagged_mismatch": int(table.flagged.sum()) if len(table) else 0}


# ---------------------------------------------------------------- 4. gold template

def gold_template(flags: pd.DataFrame) -> dict:
    """Up to 30 mismatch claims (is the flag right?) and 30 random grounded claims from at least
    8 papers (is the extraction right?), with empty columns for a person to fill in.
    Never overwrites a template that already has answers in it."""
    path = config.EVAL_DIR / "gold_template.csv"
    if path.exists():
        old = pd.read_csv(path)
        if old[["correct_extraction", "true_error"]].notna().any().any():
            print(f"[gold] {path.name} already has answers; scoring them")
            return gold_score(old)
    grounded = flags[flags.grounded]
    mism = grounded[grounded.status == "mismatch"].sample(frac=1, random_state=SEED).head(30)
    rest = grounded.drop(mism.index)
    papers = rest.pmcid.drop_duplicates().sample(frac=1, random_state=SEED)
    # one claim from each of the first papers, then fill up at random, so >= 8 papers are covered
    first = rest[rest.pmcid.isin(papers.head(10))].groupby("pmcid").sample(1, random_state=SEED)
    rand = pd.concat([first, rest.drop(first.index).sample(30 - len(first), random_state=SEED)])
    cols = ["pmcid", "compound_label", "compound_name", "activity_type", "value_text", "unit", "bromodomain",
            "assay_kind", "source_location", "source_quote", "molecule_chembl_id", "status",
            "chembl_value_nM", "chembl_relation", "ratio", "assay_description"]
    gold = pd.concat([mism[cols].assign(sample="flagged_mismatch"), rand[cols].assign(sample="random_claim")])
    gold = gold.assign(correct_extraction="", true_error="", notes="")
    config.EVAL_DIR.mkdir(exist_ok=True)
    gold.to_csv(path, index=False)
    print(f"[gold] wrote {path.name}: {len(mism)} flagged + {len(rand)} random claims from {rand.pmcid.nunique()} papers")
    return {"rows": int(len(gold)), "flagged_mismatch": int(len(mism)), "random_claims": int(len(rand)),
            "random_claim_papers": int(rand.pmcid.nunique()), "answered": 0}


def gold_score(gold: pd.DataFrame) -> dict:
    """Score the hand labels: extraction precision on the random claims, and what the flagged
    mismatches turned out to be. 'unclear' answers are counted but left out of the rates."""
    gold = gold.fillna({"correct_extraction": "", "true_error": ""})
    out = {"rows": int(len(gold)), "answered": int((gold.correct_extraction != "").sum())}
    for name, part in gold.groupby("sample"):
        ans = part.correct_extraction
        yes, no = int((ans == "yes").sum()), int((ans == "no").sum())
        res = {"answered": int((ans != "").sum()), "read_correctly": yes, "read_wrong": no,
               "unclear": int((ans == "unclear").sum()),
               "extraction_precision": round(yes / (yes + no), 3) if yes + no else None}
        if name == "flagged_mismatch":
            te = part.true_error
            res["true_error_counts"] = {k: int(v) for k, v in te[te != ""].value_counts().items()}
            decided = te[te.isin(["yes", "no - extraction error", "no - different measurement"])]
            res["real_disagreement_rate"] = round(float((decided == "yes").mean()), 3) if len(decided) else None
        out[name] = res
    print(f"[gold] {out['answered']}/{out['rows']} answered: "
          + "; ".join(f"{k} precision {v['extraction_precision']}" for k, v in out.items() if isinstance(v, dict)))
    return out


# ---------------------------------------------------------------- 5. regex baseline

TYPE_RE = r"(pIC50|IC50|IC 50|pK[id]|pKD|K[id]|KD|K D|pEC50|EC50)"
UNIT_RE = r"(nM|μM|µM|uM|mM)"


def norm_type(t: str) -> str:
    t = t.replace(" ", "")
    return {"KD": "Kd", "pKD": "pKd"}.get(t, t)


def regex_extract(location: str, chunk: str) -> list[Claim]:
    """Baseline extractor, no model. Tables: the first cell of a row is the label, and every
    column whose header names an activity type (and no other protein) gives a value. Text:
    'compound X ... IC50 ... 12 nM' within one sentence."""
    claims = []
    lines = chunk.split("\n")
    rows = [l for l in lines if " | " in l and not l.startswith("[TABLE")]
    image = "(read from image)" in lines[0]
    if rows:
        head = [h.split(" | ") for h in rows[:2]]
        width = max(len(h) for h in head)
        headers = [" ".join(h[i] if i < len(h) else "" for h in head) for i in range(width)]
        unit_all = re.search(UNIT_RE, " ".join(lines[:3]))
        for row in rows[2:]:
            cells = row.split(" | ")
            label = cells[0].strip()
            if not label or NOT_A_COMPOUND.fullmatch(label):
                continue
            for i, h in enumerate(headers[1:], 1):
                t = re.search(TYPE_RE, h)
                if not t or i >= len(cells) or names_other_protein(h):
                    continue
                parsed = parse_value(cells[i])
                unit = re.search(UNIT_RE, h) or unit_all
                kind = norm_type(t.group(1))
                if not parsed or (not kind.startswith("p") and not unit) or cell_context(row, cells[i], chunk):
                    continue
                domain = "BD1" if re.search(r"BD1|\(1\)", h) else "BD2" if re.search(r"BD2|\(2\)", h) else "unspecified"
                try:
                    claims.append(Claim(compound_label=label, activity_type=kind, value_text=cells[i].strip(),
                                        relation=parsed[0], value=parsed[1], unit="" if kind.startswith("p") else unit.group(1),
                                        bromodomain=domain, source_location=location, source_quote=row.strip(),
                                        from_image=image))
                except Exception:
                    continue
        return claims
    prose = " ".join(l for l in lines if not l.startswith("[TABLE"))
    pattern = re.compile(rf"\b(?:compound|cpd\.?)\s+(\w+)\b[^.;]{{0,120}}?\b{TYPE_RE}\b[^.;\d]{{0,30}}?"
                         rf"([<>≤≥~]?\s*\d+(?:\.\d+)?)\s*{UNIT_RE}", re.I)
    for sentence in re.split(r"(?<=[.;])\s+", prose):
        for m in pattern.finditer(sentence):
            label, kind, value_text, unit = m.group(1), norm_type(m.group(2)), m.group(3).strip(), m.group(4)
            parsed = parse_value(value_text)
            if not parsed or NOT_A_COMPOUND.fullmatch(label) or from_other_protein(sentence, value_text, chunk) \
                    or cell_context(sentence, value_text, chunk):
                continue
            domain = "BD1" if re.search(r"BD1|BRD4\(1\)", sentence) and not re.search(r"BD2|BRD4\(2\)", sentence) \
                else "BD2" if re.search(r"BD2|BRD4\(2\)", sentence) and not re.search(r"BD1|BRD4\(1\)", sentence) else "unspecified"
            try:
                claims.append(Claim(compound_label=label, activity_type=kind, value_text=value_text,
                                    relation=parsed[0], value=parsed[1], unit=unit, bromodomain=domain,
                                    source_location=location, source_quote=sentence.strip()))
            except Exception:
                continue
    return claims


def regex_baseline(papers: pd.DataFrame, target: str) -> pd.DataFrame:
    rows = []
    for paper in papers.itertuples():
        claims = [c for loc, chunk in chunk_paper((config.PAPERS_DIR / f"{paper.pmcid}.txt").read_text())
                  for c in regex_extract(loc, chunk)]
        if claims:
            rows.append(claims_frame(claims, paper))
    print(f"[baseline] regex extractor: {sum(len(r) for r in rows)} claims")
    out = check(pd.concat(rows, ignore_index=True), target)
    out.to_csv(config.RESULTS_DIR / "baseline_flags.csv", index=False)
    return out


# ---------------------------------------------------------------- 6. error-risk classifier

CATEGORICAL = ["activity_type", "bromodomain", "assay_format", "assay_kind", "resolved_by", "relation"]
NUMERIC = ["from_image", "from_table", "p_value", "has_error_bar", "has_footnote", "label_is_number",
           "log_value_nM", "unit_missing", "quote_words", "paper_claims_log"]


def claim_features(flags: pd.DataFrame) -> pd.DataFrame:
    """Features known without ChEMBL (no ChEMBL value or ratio, which would give the label away)."""
    quote = flags.source_quote.fillna("")
    return pd.DataFrame({
        **{c: flags[c].fillna("none").astype(str) for c in CATEGORICAL},
        "from_image": flags.from_image.astype(int),
        "from_table": quote.str.contains(r" \| ").astype(int),
        "p_value": flags.activity_type.str.startswith("p").astype(int),
        "has_error_bar": flags.value_text.astype(str).str.contains("±").astype(int),
        "has_footnote": flags.value_text.astype(str).str.contains(r"\(|\^|[a-z]$").astype(int),
        "label_is_number": flags.compound_label.astype(str).str.fullmatch(r"\(?[RS+±-]*\)?-?\d+[a-z]?'?").astype(int),
        "log_value_nM": flags.value_nM.clip(lower=1e-3).map(math.log10).fillna(0),
        "unit_missing": (flags.unit.isna() & ~flags.activity_type.str.startswith("p")).astype(int),
        "quote_words": quote.str.split().str.len().fillna(0),
        "paper_claims_log": flags.groupby("pmcid").pmcid.transform("size").map(math.log10),
    }, index=flags.index)


def error_risk(flags: pd.DataFrame) -> dict:
    """Train on grounded claims ChEMBL can check (mismatch = 1). Scored two ways: ordinary 5-fold
    cross-validation, and cross-validation that keeps each paper's claims together. Only the second
    says whether the model would help on a new paper; the gap between them shows how much it
    learns one paper's quirks instead."""
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    grounded = flags[flags.grounded]
    train = grounded[grounded.status.isin(["match", "mismatch"])]
    X, y, groups = claim_features(train), (train.status == "mismatch").astype(int), train.pmcid
    prep = lambda: ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
                                      ("num", StandardScaler(), NUMERIC)])
    models = {"logistic_regression": lambda: make_pipeline(prep(), LogisticRegression(class_weight="balanced",
                                                                                       max_iter=2000)),
              "gradient_boosting": lambda: make_pipeline(prep(), GradientBoostingClassifier(
                  max_depth=2, n_estimators=100, random_state=SEED))}
    splits = {"random_split": dict(cv=StratifiedKFold(5, shuffle=True, random_state=SEED)),
              "split_by_paper": dict(cv=GroupKFold(n_splits=5), groups=groups)}
    out = {"training_claims": int(len(train)), "mismatches": int(y.sum()), "papers": int(groups.nunique()),
           "base_rate": round(y.mean(), 3)}
    for name, model in models.items():
        out[name] = {}
        for split, kw in splits.items():
            prob = cross_val_predict(model(), X, y, method="predict_proba", **kw)[:, 1]
            out[name][split] = {"roc_auc": round(roc_auc_score(y, prob), 3),
                                "average_precision": round(average_precision_score(y, prob), 3)}
    print(f"[classifier] " + json.dumps(out))
    return out


# ---------------------------------------------------------------- coverage

def image_table_coverage(papers: pd.DataFrame) -> dict:
    """Tables published only as pictures: how many had a public image link the vision model could read."""
    refs = {p: image_table_refs((config.PAPERS_DIR / f"{p}.xml").read_text()) for p in papers.pmcid}
    tables = {(p, label): any(cdn for l, _, cdn in r if l == label) for p, r in refs.items() for label, _, _ in r}
    return {"image_only_tables": len(tables), "read_by_vision_model": sum(tables.values()),
            "no_public_image_link": len(tables) - sum(tables.values()),
            "papers_with_image_only_tables": len({p for p, _ in tables})}


# ---------------------------------------------------------------- reference compounds

def reference_spread(flags: pd.DataFrame, records: pd.DataFrame, n: int = 6) -> dict:
    """How far one compound's biochemical IC50 spreads across papers (one value per paper), for the
    compounds reported by the most papers. This is why the cross-paper tolerance is loose (10x)."""
    docs = per_document_values(flags, records)
    docs = docs[(docs.family == "IC50") & (docs.assay_kind == "biochemical") & docs.bromodomain.isin(["BD1", "BD2"])]
    top = docs.groupby("molecule_chembl_id").document_chembl_id.nunique().nlargest(n).index.tolist()
    names = molecule_names(top)
    out = {}
    for m in top:
        for d, v in docs[docs.molecule_chembl_id == m].groupby("bromodomain").value_nM:
            if len(v) >= 5:
                out[f"{names[m]} {d}"] = {"papers": int(len(v)), "min_nM": round(v.min(), 2),
                                          "quartile_1_nM": round(v.quantile(0.25), 1), "median_nM": round(v.median(), 1),
                                          "quartile_3_nM": round(v.quantile(0.75), 1), "max_nM": round(v.max(), 1),
                                          "max_over_min": round(v.max() / v.min(), 1)}
    return out


# ---------------------------------------------------------------- entry point

def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the fact-checker.")
    parser.add_argument("--skip-injection", action="store_true", help="skip the model run on injected errors")
    args = parser.parse_args()
    target = config.TARGET
    flags = pd.read_csv(config.RESULTS_DIR / "flags.csv")
    papers = pd.read_csv(config.PAPERS_DIR / "index.csv")
    same_paper = chembl_same_paper_records(papers, target)
    all_records = pd.read_csv(config.RESULTS_DIR / "chembl_records.csv")
    baseline = regex_baseline(papers, target)

    metrics = {"target": target, "papers": int(len(papers)), "image_tables": image_table_coverage(papers),
               "silver_standard": {"llm": silver_standard(flags, same_paper),
                                   "regex_baseline": silver_standard(baseline, same_paper)},
               "chembl_validity_labels": chembl_validity_labels(flags, same_paper),
               "gold_template": gold_template(flags),
               "error_risk_classifier": error_risk(flags),
               "reference_compound_ic50_spread": reference_spread(flags, all_records)}
    if not args.skip_injection:
        metrics["error_injection"] = {"llm": error_injection(flags, papers, all_records, target, "llm"),
                                      "regex_baseline": error_injection(flags, papers, all_records, target, "regex")}
    else:
        old = config.RESULTS_DIR / "metrics.json"
        if old.exists() and "error_injection" in json.loads(old.read_text()):
            metrics["error_injection"] = json.loads(old.read_text())["error_injection"]
    path = config.RESULTS_DIR / "metrics.json"
    path.write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps({k: v for k, v in metrics.items() if k != "error_injection"}, indent=2))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()

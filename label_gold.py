"""Label the hand-checked gold set one claim at a time:

    streamlit run label_gold.py

Shows each row of eval/gold_template.csv with the paper text around it and ChEMBL's record,
and saves your answers straight back into the CSV. Run evaluate.py afterwards to score them.
"""

import html
import re

import pandas as pd
import streamlit as st

import config

PATH = config.EVAL_DIR / "gold_template.csv"
EXTRACTION = ["yes", "no", "unclear"]
TRUE_ERROR = ["yes", "no - extraction error", "no - different measurement", "unclear"]


def nm(x) -> str:
    if pd.isna(x):
        return ""
    for unit, scale in (("mM", 1e6), ("μM", 1e3), ("nM", 1), ("pM", 1e-3)):
        if x >= scale:
            return f"{x / scale:.3g} {unit}"
    return f"{x * 1e3:.3g} pM"


def load() -> pd.DataFrame:
    gold = pd.read_csv(PATH, dtype={"correct_extraction": str, "true_error": str, "notes": str})
    return gold.fillna({"correct_extraction": "", "true_error": "", "notes": ""})


def done(row) -> bool:
    return bool(row.correct_extraction) and (row["sample"] != "flagged_mismatch" or bool(row.true_error))


def mark(text: str, value_text: str, label: str) -> str:
    text = html.escape(text)
    number = re.search(r"\d+(?:\.\d+)?", str(value_text))
    if number:
        text = re.sub(rf"(?<![\w.]){re.escape(number.group())}(?![\d])",
                      lambda m: f"<mark style='background:#ffd54f'>{m.group()}</mark>", text)
    if label:
        text = re.sub(rf"(?<![\w>#;]){re.escape(html.escape(str(label)))}(?![\w])",
                      lambda m: f"<b style='color:#c62828'>{m.group()}</b>", text)
    return text


@st.cache_data
def paper_lines(pmcid: str) -> list[str]:
    path = config.PAPERS_DIR / f"{pmcid}.txt"
    return path.read_text().splitlines() if path.exists() else []


def context(row) -> str | None:
    """The paragraph or whole table the quote came from, from the local copy of the paper."""
    lines = paper_lines(row.pmcid)
    quote = str(row.source_quote)
    probe = quote.split(" | ")[0][:60] if row.source_location != "Text" else quote[:80]
    hit = next((i for i, line in enumerate(lines) if probe and probe in line), None)
    if hit is None:
        return None
    if row.source_location == "Text":
        lo, hi = max(hit - 2, 0), min(hit + 3, len(lines))
    else:  # the table block: caption above, rows until the next blank-ish gap or heading
        lo = hit
        while lo > 0 and not lines[lo - 1].startswith("#") and hit - lo < 60:
            lo -= 1
        hi = hit
        while hi < len(lines) - 1 and not lines[hi + 1].startswith("#") and hi - hit < 40:
            hi += 1
        hi += 1
    return "\n".join(lines[lo:hi])


def main() -> None:
    st.set_page_config(page_title="Label gold set", layout="wide")
    gold = load()
    n_done = sum(done(r) for _, r in gold.iterrows())
    st.title("Hand-label the gold set")
    st.progress(n_done / len(gold), text=f"{n_done} of {len(gold)} labeled")

    with st.sidebar:
        st.markdown("**How to answer**")
        st.markdown(
            "- **Read correctly?** *yes* if the paper really reports this compound with this value, "
            "measurement type (IC50, Kd...) and unit, against BRD4. *no* if any of those is wrong "
            "(wrong row, wrong compound, wrong protein, wrong unit).\n"
            "- **Real disagreement?** Only for flagged mismatches. *yes*: the paper's printed value "
            "and ChEMBL's record are the same measurement but different numbers (someone copied it "
            "wrong). *no - extraction error*: our model misread the paper. *no - different measurement*: "
            "both are right, ChEMBL's record is another assay, cell line or table.\n"
            "- Use *unclear* when you can't tell, and say why in the notes.")
        only_open = st.toggle("Skip labeled rows", value=True)
        order = [i for i in gold.index if not (only_open and done(gold.loc[i]))] or list(gold.index)
        if "pos" not in st.session_state or st.session_state.pos >= len(order):
            st.session_state.pos = 0
        pick = st.selectbox("Row", order, index=st.session_state.pos,
                            format_func=lambda i: f"{i + 1}. {gold.loc[i, 'pmcid']} cpd {gold.loc[i, 'compound_label']}"
                                                  + (" ✓" if done(gold.loc[i]) else ""))
        st.session_state.pos = order.index(pick)

    r = gold.loc[pick]
    mismatch = r["sample"] == "flagged_mismatch"
    unit = "" if str(r.value_text).endswith(str(r.unit)) or pd.isna(r.unit) else f" {r.unit}"
    st.subheader(f"Row {pick + 1}: compound {r.compound_label}"
                 + (f" ({r.compound_name})" if isinstance(r.compound_name, str) and r.compound_name != str(r.compound_label) else ""))
    st.markdown(f"Model read: **{r.activity_type} = {r.value_text}{unit}**, {r.bromodomain}, {r.assay_kind} "
                f"&nbsp;·&nbsp; from {r.source_location} &nbsp;·&nbsp; "
                f"{'flagged mismatch' if mismatch else 'random claim'} (status: {r.status})")

    left, right = st.columns([3, 2])
    with left:
        st.caption("Quote the model gave (value highlighted, label in red)")
        st.markdown(f"<div style='border-left:3px solid #ccc;padding-left:10px'>{mark(r.source_quote, r.value_text, r.compound_label)}</div>",
                    unsafe_allow_html=True)
        ctx = context(r)
        with st.expander("Surrounding paragraph or whole table", expanded=r.source_location != "Text"):
            if ctx:
                st.markdown(f"<div style='font-size:0.85em;white-space:pre-wrap'>{mark(ctx, r.value_text, r.compound_label)}</div>",
                            unsafe_allow_html=True)
            else:
                st.write("Not found in the local text (image tables: check the paper link).")
        st.markdown(f"[Open the paper on Europe PMC](https://europepmc.org/article/PMC/{r.pmcid})")
    with right:
        st.caption("ChEMBL, same paper")
        if isinstance(r.molecule_chembl_id, str):
            st.markdown(f"Molecule: [{r.molecule_chembl_id}](https://www.ebi.ac.uk/chembl/explore/compound/{r.molecule_chembl_id})")
        if pd.notna(r.chembl_value_nM):
            st.markdown(f"ChEMBL value: **{r.chembl_relation if isinstance(r.chembl_relation, str) else ''} {nm(r.chembl_value_nM)}**"
                        f" &nbsp;(paper / ChEMBL = {r.ratio:.3g}x)")
            st.markdown(f"Assay: {r.assay_description}")
        else:
            st.markdown(f"No ChEMBL value to compare ({r.status}).")

    st.divider()
    with st.form(f"row{pick}"):
        a = st.radio("Did the model read this claim correctly?", EXTRACTION, horizontal=True,
                     index=EXTRACTION.index(r.correct_extraction) if r.correct_extraction in EXTRACTION else None)
        b = None
        if mismatch:
            b = st.radio("Is the paper vs ChEMBL difference a real disagreement?", TRUE_ERROR, horizontal=True,
                         index=TRUE_ERROR.index(r.true_error) if r.true_error in TRUE_ERROR else None)
        notes = st.text_input("Notes (optional)", value=r.notes)
        if st.form_submit_button("Save and next", type="primary"):
            if a is None or (mismatch and b is None):
                st.error("Answer the question(s) first.")
            else:
                gold.loc[pick, ["correct_extraction", "true_error", "notes"]] = [a, b or "", notes]
                tmp = PATH.with_suffix(".tmp")
                gold.to_csv(tmp, index=False)
                tmp.replace(PATH)
                if not only_open:
                    st.session_state.pos += 1
                st.rerun()


main()

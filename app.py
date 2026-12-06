"""One-page viewer for the fact-checker's results. Run after pipeline.py and evaluate.py:

    streamlit run app.py

Pick a paper to see every value the model read from it, the sentence or table row it came from,
and what ChEMBL says. Only reads files in results/; it never runs the model or calls an API.
"""

import html
import json
import re

import pandas as pd
import streamlit as st

import config

STATUS_COLOURS = {"match": "#d9f2e3", "mismatch": "#fbd9d3", "not_in_chembl": "#eeeeee", "unresolved": "#fff1c9"}
STATUS_HELP = {
    "match": "ChEMBL has the same value from this paper (within 1.2x).",
    "mismatch": "ChEMBL has a different value from this paper. Worth a human look: either the paper, "
                "ChEMBL or our extraction is wrong.",
    "not_in_chembl": "The compound is in ChEMBL, but ChEMBL took no matching value from this paper.",
    "unresolved": "Could not tell which ChEMBL molecule the paper's label refers to.",
}


@st.cache_data
def load(stamp: float) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Read the results (stamp = newest file time, so a rerun of the pipeline shows up on reload)."""
    flags = pd.read_csv(config.RESULTS_DIR / "flags.csv")
    papers = pd.read_csv(config.PAPERS_DIR / "index.csv")
    metrics_path = config.RESULTS_DIR / "metrics.json"
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    return flags, papers, metrics


def nm(x) -> str:
    """A value in nM, printed in the unit a chemist would use."""
    if pd.isna(x):
        return ""
    for unit, scale in (("mM", 1e6), ("μM", 1e3), ("nM", 1), ("pM", 1e-3)):
        if x >= scale:
            return f"{x / scale:.3g} {unit}"
    return f"{x * 1e3:.3g} pM"


def claim_value(c) -> str:
    """The value as printed, with its unit; p-values also shown in nM so they can be compared."""
    text = str(c.value_text)
    if isinstance(c.unit, str) and c.unit and not text.endswith(c.unit):
        text += f" {c.unit}"
    if str(c.activity_type).startswith("p") and pd.notna(c.value_nM):
        text += f" (= {nm(c.value_nM)})"
    return text


def highlight(quote: str, value_text: str, label: str) -> str:
    """The quote with the value and compound label marked."""
    text = html.escape(quote)
    number = re.search(r"\d+(?:\.\d+)?", str(value_text))
    if number:
        text = re.sub(rf"(?<![\w.]){re.escape(number.group())}(?![\d])",
                      lambda m: f"<mark style='background:#ffd54f'>{m.group()}</mark>", text, count=1)
    if label:
        text = re.sub(rf"(?<![\w>]){re.escape(html.escape(str(label)))}(?![\w])",
                      lambda m: f"<b>{m.group()}</b>", text, count=1)
    return text.replace(" | ", " &nbsp;|&nbsp; ")


def colour_status(column: pd.Series) -> list[str]:
    return [f"background-color: {STATUS_COLOURS[v]}; color: #222" if v in STATUS_COLOURS else "" for v in column]


def headline(metrics: dict) -> None:
    silver = metrics.get("silver_standard", {}).get("llm", {})
    inject = metrics.get("error_injection", {}).get("llm", {})
    cols = st.columns(4)
    cols[0].metric("ChEMBL values recovered", f"{silver.get('recall_vs_chembl', 0):.0%}",
                   help="Share of the values ChEMBL curated from these papers that the model also extracted.")
    cols[1].metric("Agreement with ChEMBL", f"{silver.get('agreement_rate_when_chembl_has_the_value', 0):.0%}",
                   help="Of claims ChEMBL has a value for (same paper), the share that match.")
    if inject:
        cols[2].metric("Planted errors caught", f"{inject['caught']} / {inject['planted_errors']}",
                       help="Errors written into copies of the papers on purpose, then found by the pipeline.")
        cols[3].metric("Clean values flagged by mistake",
                       f"{inject['clean_claims_falsely_flagged']} / {inject['clean_claims_rechecked']}")


def claim_detail(c) -> None:
    st.markdown(f"**{c.compound_label}**"
                + (f" ({c.compound_name})" if isinstance(c.compound_name, str) and c.compound_name != c.compound_label else "")
                + f": {c.activity_type} = **{claim_value(c)}**, {c.bromodomain}, {c.assay_format}, {c.assay_kind}")
    left, right = st.columns(2)
    with left:
        st.caption(f"What the paper says ({c.source_location}"
                   + (", table read from an image by the vision model" if c.from_image else "") + ")")
        if isinstance(c.source_quote, str) and c.source_quote:
            st.markdown(f"<div style='border-left:3px solid #ccc;padding-left:10px'>"
                        f"{highlight(c.source_quote, c.value_text, c.compound_label)}</div>", unsafe_allow_html=True)
        else:
            st.warning("Not grounded: the value was not found next to this label in the paper, so it is not checked.")
    with right:
        st.caption("What ChEMBL says (same paper)")
        st.markdown(f"Status: **{c.status}**. {STATUS_HELP.get(c.status, '')}")
        if isinstance(c.molecule_chembl_id, str):
            st.markdown(f"Molecule: [{c.molecule_chembl_id}](https://www.ebi.ac.uk/chembl/explore/compound/"
                        f"{c.molecule_chembl_id}) (matched by {c.resolved_by})")
        if pd.notna(c.chembl_value_nM):
            st.markdown(f"ChEMBL value: **{c.chembl_relation} {nm(c.chembl_value_nM)}** "
                        f"(paper / ChEMBL = {c.ratio:.3g}x)")
            st.markdown(f"Assay: {c.assay_description}")
            if isinstance(c.tags, str) and c.tags:
                st.error("Ratio is close to 1000x: looks like a unit slip (nM vs μM).")
            if isinstance(c.data_validity_comment, str):
                st.info(f"ChEMBL's own note on this record: {c.data_validity_comment}")
    st.caption("Other papers")
    if c.cross_status in ("consistent", "outlier"):
        st.markdown(f"**{c.cross_status}**: {int(c.other_papers)} other papers report "
                    f"{nm(c.other_min_nM)} to {nm(c.other_max_nM)} (median {nm(c.other_median_nM)}); "
                    f"this value is {c.cross_ratio:.3g}x the median"
                    + (", more than the 10x allowed between labs." if c.cross_status == "outlier" else "."))
    elif c.cross_status == "too_few_papers":
        st.markdown(f"Fewer than 2 other papers report this compound in the same context "
                    f"({int(c.other_papers)} found), so there is nothing to compare with.")
    else:
        st.markdown("Not checked (claim not grounded or compound not resolved).")


def paper_tab(flags: pd.DataFrame, papers: pd.DataFrame) -> None:
    counts = flags[flags.grounded].groupby("pmcid").status.value_counts().unstack(fill_value=0)
    papers = papers.set_index("pmcid").join(counts).fillna(0).sort_values("year")
    def label(pmcid: str) -> str:
        p = papers.loc[pmcid]
        flagged = int(p.get("mismatch", 0))
        return f"{p.title[:80]} ({int(p.year)}, {pmcid})" + (f"  ·  {flagged} mismatch" if flagged else "")
    pmcid = st.selectbox("Paper", papers.index, format_func=label)
    p = papers.loc[pmcid]
    st.markdown(f"**{p.title}** {p.journal} {int(p.year)}. "
                f"[Full text](https://europepmc.org/article/PMC/{pmcid}) · "
                f"[ChEMBL document](https://www.ebi.ac.uk/chembl/explore/document/{p.document_chembl_id})")

    show_all = st.toggle("Include claims not found in the text (ungrounded)", value=False)
    claims = flags[(flags.pmcid == pmcid) & (flags.grounded | show_all)].reset_index(drop=True)
    if claims.empty:
        st.info("No activity values were extracted from this paper (its tables may be images with no public link).")
        return
    status = claims.status.value_counts()
    st.markdown(" · ".join(f"{n} {k.replace('_', ' ')}" for k, n in status.items()))
    table = pd.DataFrame({
        "label": claims.compound_label, "type": claims.activity_type, "paper value": claims.apply(claim_value, axis=1),
        "domain": claims.bromodomain, "status": claims.status, "ChEMBL value": claims.chembl_value_nM.map(nm),
        "ratio": claims.ratio, "other papers": claims.cross_status.str.replace("_", " "),
        "from": claims.source_location + claims.from_image.map({True: " (image)", False: ""})})
    event = st.dataframe(table.style.apply(colour_status, subset=["status"]), hide_index=True,
                         on_select="rerun", selection_mode="single-row", width="stretch",
                         column_config={"ratio": st.column_config.NumberColumn(format="%.3g")})
    rows = event.selection.rows
    st.divider()
    if rows:
        claim_detail(claims.iloc[rows[0]])
    else:
        st.caption("Click a row to see the sentence or table row the value came from.")


def flags_tab(flags: pd.DataFrame) -> None:
    st.markdown("Every mismatch and cross-paper outlier, biggest disagreement first. A flag means "
                "**worth a human look**: the paper, ChEMBL or our extraction may be the one that is wrong.")
    f = flags[flags.grounded & ((flags.status == "mismatch") | (flags.cross_status == "outlier"))].copy()
    f["fold"] = f.ratio.map(lambda r: max(r, 1 / r) if pd.notna(r) and r > 0 else None)
    f = f.sort_values("fold", ascending=False)
    f = f.reset_index(drop=True)
    event = st.dataframe(pd.DataFrame({
        "paper": f.pmcid, "label": f.compound_label, "type": f.activity_type,
        "paper value": f.apply(claim_value, axis=1), "domain": f.bromodomain,
        "ChEMBL value": f.chembl_value_nM.map(nm), "ratio": f.ratio,
        "unit slip?": f.tags.fillna("").map(lambda t: "yes" if t else ""),
        "other papers": f.cross_status.str.replace("_", " "), "quote": f.source_quote}),
        hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row", key="all_flags",
        column_config={"ratio": st.column_config.NumberColumn(format="%.3g")})
    st.divider()
    if event.selection.rows:
        claim_detail(f.iloc[event.selection.rows[0]])
    else:
        st.caption("Click a row to see the quote and the ChEMBL record side by side.")


def evaluation_tab(metrics: dict) -> None:
    silver = metrics.get("silver_standard", {})
    inject = metrics.get("error_injection", {})
    if silver:
        st.subheader("Against ChEMBL's values from the same papers")
        keys = {"recall_vs_chembl": "recall of ChEMBL's values", "agreement_rate_when_chembl_has_the_value":
                "agreement when ChEMBL has the value", "claims_grounded": "claims found in the text",
                "chembl_records_found": "ChEMBL values recovered", "chembl_same_paper_records": "ChEMBL values in these papers"}
        show = lambda k, x: f"{x:.0%}" if k.startswith(("recall", "agreement")) and x is not None else str(x)
        st.dataframe(pd.DataFrame({name: {keys[k]: show(k, v.get(k)) for k in keys} for name, v in silver.items()})
                     .rename(columns={"llm": "LLM pipeline", "regex_baseline": "regex baseline"}), width="stretch")
    if inject:
        st.subheader("Planted errors")
        st.caption("Known errors written into copies of paper text, then the full pipeline run again.")
        rows = {}
        for name, v in inject.items():
            for kind, outcomes in v["by_kind"].items():
                total = sum(outcomes.values())
                rows.setdefault(kind.replace("_", " "), {})[name] = f"{outcomes.get('caught', 0)} / {total}"
            rows.setdefault("clean values flagged by mistake", {})[name] = \
                f"{v['clean_claims_falsely_flagged']} / {v['clean_claims_rechecked']}"
        st.dataframe(pd.DataFrame(rows).T.rename(columns={"llm": "LLM pipeline", "regex_baseline": "regex baseline"}),
                     width="stretch")
    plot = config.RESULTS_DIR / "spread_plot.png"
    if plot.exists():
        st.subheader("Same compound, different papers")
        st.image(str(plot), width=800, caption="One dot per paper. Even JQ1, the standard reference compound, "
                                    "spans about 100x across 65 papers, so a 10x rule is used between papers.")


def main() -> None:
    st.set_page_config(page_title="Paper fact-checker", layout="wide")
    stamp = max(f.stat().st_mtime for f in config.RESULTS_DIR.glob("*") if f.is_file())
    flags, papers, metrics = load(stamp)
    st.title(f"Paper fact-checker: {metrics.get('target', config.TARGET)} activity values vs ChEMBL")
    st.caption(f"{len(papers)} open-access papers that ChEMBL curated. A local model read each paper; every "
               "value it found is checked against ChEMBL's record from the same paper and against other papers.")
    headline(metrics)
    tab_paper, tab_flags, tab_eval = st.tabs(["Browse a paper", "All flags", "Evaluation"])
    with tab_paper:
        paper_tab(flags, papers)
    with tab_flags:
        flags_tab(flags)
    with tab_eval:
        evaluation_tab(metrics)


main()

# Paper Fact-Checker for Drug Data

**Tuhin Chatterjee**

> A local LLM agent reads BRD4 medicinal chemistry papers, pulls out every potency value (IC50, Kd, Ki, ...), and checks each one against ChEMBL, the public database curated by hand from those same papers.

---

## 1. The gap

Drug discovery models learn from activity data that people copied by hand out of papers into databases such as ChEMBL. That copying is error-prone in quiet ways. A value printed in μM gets read as nM (a 1000x error). A decimal point disappears. A selectivity table lists values for BRD2 or CBP right next to BRD4. And for proteins like **BRD4**, which has two binding pockets (bromodomains BD1 and BD2), a paper may not say which one it measured. None of this raises an error. The wrong number just enters the training set of every model built on it.

Even clean data is noisy. In this project, the reference compound **JQ1** has a BRD4 BD1 IC50 reported by **65 papers**, and those values range from **8 nM to 820 nM** (median 61 nM, middle half between 32 and 85 nM). Telling real lab-to-lab variation apart from copying mistakes today means a person rereading the paper.

This tool does that rereading automatically. Because ChEMBL links each record to the paper it came from, every value the agent reads can be checked against the curator's copy *of the same paper*. Every disagreement is something a human should look at: the paper, the curator, or the extraction is wrong.

## 2. Approach

```mermaid
flowchart LR
    A[ChEMBL: BRD4 source papers] --> B[Europe PMC: open-access full text]
    B --> C[Paper text + tables]
    B -->|tables published as pictures| V[Vision model<br/>Qwen3-VL-4B] --> C
    C --> D[LLM agent<br/>Qwen3-4B<br/>tool: search_chembl]
    D --> E[Claims: label, type, value,<br/>unit, bromodomain, assay]
    E --> G{Grounding: is the value<br/>really next to the label?}
    G --> R[Resolve compound<br/>paper label → ChEMBL molecule]
    R --> S[Same-paper check<br/>vs ChEMBL record from this paper]
    R --> X[Cross-paper check<br/>vs other papers' values]
    S --> F[flags.csv]
    X --> F
    F --> APP[Streamlit app]
    F --> EV[evaluate.py<br/>4 evals + regex baseline]
```

1. **Pick papers ChEMBL already curated.** Start from ChEMBL's BRD4 source documents and keep those with open-access full text, so every paper has a ground-truth copy.
2. **Read every table, including image-only ones.** A local vision model turns tables published as pictures into text rows.
3. **Extract claims** with a small local LLM, one table or text block at a time.
4. **Ground each claim** by finding the exact table row or sentence that holds both the compound label and the value. Claims that can't be found are kept but never checked.
5. **Compare** with ChEMBL's record from the same paper (strict, 1.2x), and with what *other* papers report for the same compound (loose, 10x).

Everything runs **locally and for free**: open models from Hugging Face, public APIs, no paid services and no API keys.

## 3. Technical description

### Pipeline (`pipeline.py`, one function per step)

| Step | Function | What it does |
|---|---|---|
| 1 | `select_papers` | Gets all ChEMBL documents with BRD4 (CHEMBL1163125) activity records and keeps journal papers with a PMC open-access full text. That leaves 34 papers. |
| 2 | `fetch_papers` | Downloads the JATS XML from Europe PMC and converts it to plain text, keeping tables as ` \| `-separated rows with captions and footnotes. |
| 3 | `read_image_tables` | For tables published only as images, downloads each image from the public PMC CDN and has **Qwen3-VL-4B-Instruct** transcribe it to rows. It retries with a repetition penalty if the model loops, and throws the output away if it still does. |
| 4 | `extract_claims` | Splits each paper into chunks (20 table rows, or about 4,000 characters of text) and runs the agent on each one. Raw replies are cached, so parsing changes never need the model again. |
| 5 | `resolve_claims` | Maps each claim to a ChEMBL molecule. It first tries the paper's own label ("12b") via ChEMBL's `compound_record.compound_key` for that document, then an exact name or synonym (JQ1, I-BET762). A stereo label such as "(−)-JQ1" never borrows the name "JQ1". |
| 6 | `lookup_chembl` | Fetches every BRD4 potency record for the resolved molecules and puts all values in nM (pIC50 7 = 100 nM). |
| 7 | `compare_same_paper` | Labels each claim `match`, `mismatch`, `not_in_chembl` or `unresolved` (rules below). |
| 8 | `cross_paper_check` | Compares the claim with the median of other papers' values for the same compound and context, and flags it as an `outlier` if it's more than 10x away. |

**The agent.** Qwen3-4B (about 8 GB, running on the Apple GPU) gets a system prompt with the 7-field output format and one worked example, plus one tool, `search_chembl(name)`, which it can call to work out which compound a name refers to. The prompt forbids converting, rounding or "fixing" values: `value` must be copied exactly as printed. Labels, values and units are then parsed **by code** into a pydantic `Claim`:

```
compound_label, compound_name, activity_type (IC50/Ki/Kd/EC50/pIC50/...), value_text (as printed),
relation (=,<,>,~), value, unit, bromodomain (BD1/BD2/tandem/unspecified),
assay_format (AlphaScreen/TR-FRET/FP/BROMOscan/ITC/NanoBRET/other), assay_kind (biochemical/cellular),
source_location, source_quote, from_image
```

The agent rarely called its tool in practice, so compound resolution and ChEMBL lookups run as plain code after extraction. That makes them deterministic and easy to audit.

**Parsing rules that catch the small model's mistakes:**
- Protein names, R-groups ("Me", "HN") and cell lines are rejected as compound labels.
- Ranges ("30–90 μM") are rejected.
- Paired cells ("8.0 / 6.2") are split only when the bromodomains are paired too.
- A value is dropped if it belongs to another protein. That means the table row names one, the column header names one, or, in a sentence, the protein it's tied to isn't BRD4 ("470 nM against ALK", "PLK1, IC50 = 0.83 nM").
- **Cell and organism values are dropped** (`cell_context`). The model often labels cell-growth, cytotoxicity or cytokine values as BRD4 binding. A sentence value is dropped when the words around it are about cells ("IL-6 from THP-1 cells (IC50 = 13 nM)", "724 nM cellular potency", "…, respectively, in an MTS cytotoxicity assay"), unless they name a binding assay (TR-FRET, AlphaScreen, ITC…). A table value is dropped when its column header, or the caption, is only about cells. NanoBRET (BRD4 engagement inside cells) is kept.
- **Turned-around tables** (compounds as columns, proteins as rows) must line up (`under_header_label`). The value has to sit in that compound's column, and in its pIC50 column rather than its ΔTm column when each compound has both.
- A number only counts as the value when it stands on its own. It can't be part of a label ("MX-1", "3a"), one end of a range ("14–36 nM") or a digit inside a decimal; table footnote marks ("1.5b") are allowed.

**Tolerance rules** (all in `config.py`):
- **Same paper:** a claim is paired with ChEMBL records for the same molecule from the same document. The record must share the measurement family (IC50 with pIC50), be biochemical vs cellular in the same way, be on the wild-type protein, and be on the same bromodomain when ChEMBL's assay description names one. It's a `match` if the values agree within **1.2x** (rounding), with `<` and `>` treated as ranges. Ratios near 1000x or 1,000,000x are tagged `likely_unit_slip`.
- **Across papers:** one value per paper, compared with the median of at least 2 other papers. A claim is an `outlier` beyond **10x**, because lab-to-lab spread is real (JQ1 above spans about 100x).

### Evaluation (`evaluate.py`)

1. **Silver standard.** ChEMBL's curated records from these 34 papers act as the answer key. *Recall* is the share of those records the extractor found with a consistent value. *Agreement* is the share of checkable claims that match. ChEMBL curates only part of each paper, so this is a lower bound on precision.
2. **Error injection (the new benchmark).** Known errors are planted in copies of table rows and sentences whose values ChEMBL confirms: **x1000 unit slips**, **swapped digits** and **dropped decimal points**. The full pipeline, including the model, then runs again on the corrupted text. This measures how many planted errors get flagged, whether clean values nearby get flagged by mistake, and whether the model quietly "corrects" a planted value instead of copying it.
3. **ChEMBL's own error labels.** Records ChEMBL marks with a `data_validity_comment`: did the pipeline flag them too?
4. **Hand-labeled gold set.** `eval/gold_template.csv` has all 10 flagged mismatches and 30 random claims from 17 papers, each to be marked correct or incorrect by hand (`label_gold.py` shows them one at a time).
5. **Baseline.** A plain regex extractor (column headers with IC50/Kd/Ki, or "compound X … IC50 … 12 nM" in a sentence) runs through the same resolve and compare steps.
6. **Classical ML on top.** A scikit-learn classifier tries to predict which claims ChEMBL will disagree with, using only features known without ChEMBL.

### Results

Every number below comes from `results/metrics.json`.

| | LLM agent | Regex baseline |
|---|---|---|
| ChEMBL same-paper values recovered (514 total) | **181 (35%)** | 92 (18%) |
| Agreement when ChEMBL has the value | **94%** | 83% |
| Planted errors caught | **38 / 38 (100%)** | 18 / 38 (47%) |
| … x1000 unit slips | 15 / 15 | 6 / 15 |
| … dropped decimal points | 12 / 12 | 6 / 12 |
| … swapped digits | 11 / 11 | 6 / 11 |
| Clean values in the same chunks flagged by mistake | **0 / 39** | 0 / 24 |
| Planted values the model "corrected" to the true value | 0 | n/a |

- **Claims.** After the parsing rules, the agent's claims number 559 (90 from image tables); 296 were grounded in the text and 259 of those were resolved to a ChEMBL molecule. Against the same paper's ChEMBL record, grounded claims came out as 168 match, **10 mismatch**, 81 not in ChEMBL and 37 unresolved. Each mismatch is listed in the app with the paper's sentence next to ChEMBL's record.
- **Effect of the cell-assay filter and table alignment.** Before these two rules there were 36 mismatches (agreement 83%); most were the model's own mistakes: cell-growth or cytotoxicity values read as BRD4 binding, and ΔTm or other compounds' columns read from one turned-around table. The rules removed 26 of them while keeping 168 of the 175 ChEMBL-confirmed matches (the 7 lost were range endpoints or cell values that happened to equal ChEMBL's number).
- **Error injection.** Every planted wrong value was extracted and flagged (38 of 38 for the agent). The agent's advantage over regex comes from finding the values at all, not from checking them better.
- **Cross-paper.** Only 9 claims had at least 2 other papers to compare with: 8 consistent, 1 outlier. Most compounds in these papers are new analogs that no other paper reports.
- **ChEMBL's own error labels.** Only 3 records from these papers carry one (all "Outside typical range"), and none were extracted, so this eval can't say anything here.
- **Classifier.** With only 10 mismatches left (base rate 6%), logistic regression and gradient boosting reach ROC AUC 0.95 and 0.85 on a random split, but only **0.49 and 0.38 when tested on papers they haven't seen**, which is chance. Mismatches cluster in a few papers, so the model learns paper quirks, not general signs of error. Its predictions are not used anywhere.
- **Hand-labeled gold set.** Pending: `eval/gold_template.csv` has not been labeled yet.

![Spread of reported IC50s across papers](results/spread_plot.png)

### Limitations

- **ChEMBL can be wrong too.** A `mismatch` means "worth a human look", not "the paper is wrong". Some mismatches are still the agent's own extraction errors, for example a value for another protein that the sentence doesn't name next to the number.
- **Recall is limited by figures and images.** 50 tables in 19 papers are published only as pictures, and 31 of them have no public image link (PMC blocks automated downloads, and this project doesn't work around that). Values in figures and supplementary files are never read.
- **No chemical structures.** Papers draw their compounds, so compounds are matched by label and name, not by InChIKey. 37 grounded claims stay unresolved.
- **The cell-assay filter is a word list.** It can miss cell values that aren't described with the usual words, and it can't split "biochemical and cellular values of 11.0 and 14.1 μM, respectively".
- **BD1/BD2 swaps weren't tested** by error injection: no claim qualified, because a swap is only visible when ChEMBL has the other bromodomain's value from the same paper.
- **Small, single-target sample:** 34 open-access BRD4 papers. A small 4B model was chosen so everything runs free on a laptop; a larger model would likely extract more.

## 4. How to run

Requires Python 3.11 and about 20 GB of disk space if the models have to be downloaded. A Mac with Apple silicon or an NVIDIA GPU is strongly recommended; CPU works but is slow.

```bash
git clone https://github.com/tuhinc5203/paper-factchecker.git
cd paper-factchecker
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

**Run the pipeline** (downloads the papers, extracts, checks, and writes `results/`):

```bash
.venv/bin/python pipeline.py
```

The model replies and the image-table transcripts are already in `data/claims/`, `data/injected/` and `data/papers/images/*.txt`. So a fresh run downloads the papers and ChEMBL data (about 25 minutes, almost all of it API calls) but doesn't need the models. Delete those folders to redo extraction from scratch: Qwen3-4B (~8 GB) and Qwen3-VL-4B (~9 GB) download from Hugging Face on first use, and extraction took about an hour on an Apple M5. If Europe PMC or ChEMBL have changed a paper since, only the changed chunks are sent to the model again.

**Run the evaluation** (writes `results/metrics.json`):

```bash
.venv/bin/python evaluate.py
```

Add `--skip-injection` to skip the error-injection model run.

**Open the app** (pick a paper, click a claim to see the quote next to the ChEMBL record):

```bash
.venv/bin/streamlit run app.py
```

**Label the gold set** (one claim at a time with the paper text beside it; answers save into `eval/gold_template.csv`, and `evaluate.py` scores them):

```bash
.venv/bin/streamlit run label_gold.py
```

**Change the target or the rules** in `config.py`: for example `TARGET = "PARP1"`, or the tolerances `SAME_PAPER_TOL` and `CROSS_PAPER_TOL`. The prompt and the protein filters are written for BRD4, so another target needs those adjusted too.

### Files

| Path | Contents |
|---|---|
| `pipeline.py` | The 8 pipeline steps, top to bottom |
| `evaluate.py` | The six evaluations above |
| `app.py` | Streamlit viewer for the results |
| `config.py` | Target, tolerances, models, paths |
| `results/flags.csv` | Every claim with its quote, ChEMBL match and flags |
| `results/metrics.json` | All reported numbers |
| `label_gold.py` | Page for labeling the gold set by hand |
| `eval/gold_template.csv` | Claims to label by hand |

Data: ChEMBL (CC BY-SA 3.0) and Europe PMC open-access papers. Models: Qwen3-4B and Qwen3-VL-4B-Instruct (Apache 2.0).

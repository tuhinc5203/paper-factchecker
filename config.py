"""Project settings: target, tolerances, model and paths. Change things here, not in the code."""

from pathlib import Path

# Target. Add more ChEMBL target IDs here to run the pipeline on another protein.
TARGET = "BRD4"
TARGET_CHEMBL_IDS = {
    "BRD4": "CHEMBL1163125",
    "PARP1": "CHEMBL3105",
    "KDM1A": "CHEMBL6136",
}
N_PAPERS = 50
# BRD4 has only 34 open-access ChEMBL source papers (Dec 2026), so keep every one of them.
# Raise this to skip papers ChEMBL took only a value or two from.
MIN_CHEMBL_RECORDS_PER_PAPER = 1

# Comparison rules (ratios between two values in nM).
SAME_PAPER_TOL = 1.2     # paper vs the ChEMBL record curated from that same paper (rounding only)
CROSS_PAPER_TOL = 10.0   # different papers measuring the same thing (lab-to-lab variation is real)
UNIT_SLIP_RATIOS = (1e3, 1e6)
UNIT_SLIP_WINDOW = 0.2   # a ratio within 20% of 1000 or 1e6 is tagged likely_unit_slip

# LLM: a free open model that runs locally (downloaded from Hugging Face on first use, ~8 GB).
MODEL_ID = "Qwen/Qwen3-4B"
MAX_NEW_TOKENS = 1500    # longest reply per chunk (about 60 claim lines)
MAX_AGENT_TURNS = 4      # safety cap on tool-call / retry rounds per chunk
CHUNK_ROWS = 20          # long tables are read in groups of this many rows
CHUNK_CHARS = 4000       # text paragraphs are grouped into chunks of about this size

# Vision model for tables that are published only as images (also free and local, ~9 GB).
VISION_MODEL_ID = "Qwen/Qwen3-VL-4B-Instruct"
VISION_MAX_SIDE = 1600   # images are shrunk to at most this many pixels per side
VISION_MAX_NEW_TOKENS = 2000

# APIs.
CHEMBL_API = "https://www.ebi.ac.uk/chembl/api/data"
EUROPEPMC_API = "https://www.ebi.ac.uk/europepmc/webservices/rest"

# Paths.
ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
PAPERS_DIR = DATA_DIR / "papers"
IMAGES_DIR = PAPERS_DIR / "images"  # table images and their transcriptions
CLAIMS_DIR = DATA_DIR / "claims"     # one JSON of extracted claims per paper (the LLM cache)
CACHE_DIR = DATA_DIR / "cache"
RESULTS_DIR = ROOT / "results"
EVAL_DIR = ROOT / "eval"

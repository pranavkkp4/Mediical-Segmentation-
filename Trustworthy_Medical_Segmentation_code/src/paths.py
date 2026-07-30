"""Project-local paths used by the reproducibility pipeline."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FIGS_DIR = ROOT / "figs"
PAPER_DIR = ROOT / "paper"
DATASET_PATH = DATA_DIR / "dataset.npz"


def ensure_dirs():
    for path in (DATA_DIR, RESULTS_DIR, FIGS_DIR, PAPER_DIR):
        path.mkdir(parents=True, exist_ok=True)


def ensure_parent(path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)

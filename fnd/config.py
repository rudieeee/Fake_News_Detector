"""Central configuration: paths, seeds and dataset sources."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
MODELS = ROOT / "models"

SEED = 42

# Primary dataset: WELFake (Verma et al., IEEE Trans. Computational Social Systems, 2021)
WELFAKE_URL = "https://zenodo.org/api/records/4561253/files/WELFake_Dataset.csv/content"
WELFAKE_CSV = DATA_RAW / "WELFake_Dataset.csv"

# Out-of-domain dataset: FakeNewsNet (Shu et al., Big Data, 2020) - PolitiFact + GossipCop headlines
FAKENEWSNET_URL = "https://huggingface.co/datasets/rickstello/FakeNewsNet/resolve/main/FakeNewsNet.csv"
FAKENEWSNET_CSV = DATA_RAW / "FakeNewsNet.csv"

# Label convention used everywhere in this project
FAKE, REAL = 1, 0

for p in (DATA_RAW, DATA_PROCESSED, RESULTS, FIGURES, MODELS):
    p.mkdir(parents=True, exist_ok=True)

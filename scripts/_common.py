import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import json
import pandas as pd
from fnd import config as C


def load_split(name, prefix="clean"):
    df = pd.read_parquet(C.DATA_PROCESSED / f"{prefix}_{name}.parquet")
    st = pd.read_parquet(C.DATA_PROCESSED / f"{prefix}_{name}_style.parquet")
    return df, st


def dump_json(obj, path):
    Path(path).write_text(json.dumps(obj, indent=2, default=str))
    print(f"[saved] {path}")

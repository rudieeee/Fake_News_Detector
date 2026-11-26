"""Step 1 - download, audit, leakage-aware cleaning, stratified split, cached style features."""
import time

from _common import C, dump_json
from fnd.data import (audit_welfake, clean_welfake, download_all, frequent_title_suffixes, load_fakenewsnet,
                      load_welfake_raw, split)
from fnd.features import style_matrix


def save(df, name):
    df.to_parquet(C.DATA_PROCESSED / f"{name}.parquet", index=False)
    t = time.time()
    style_matrix(df.title, df.text).to_parquet(C.DATA_PROCESSED / f"{name}_style.parquet", index=False)
    print(f"  {name:<22} rows={len(df):>6}  fake={df.label.mean():.3f}  style feats {time.time()-t:.0f}s")


def main():
    download_all()
    raw = load_welfake_raw()
    audit = audit_welfake(raw)

    clean = clean_welfake(raw, strip_artifacts=True)          # proposed protocol
    dedup = clean_welfake(raw, strip_artifacts=False)         # de-dup only (for leakage study)
    audit["after_cleaning"] = {"rows": len(clean), "fake": int(clean.label.sum()),
                               "real": int((clean.label == 0).sum()),
                               "removed_rows": len(raw) - len(clean)}
    suffixes = sorted(frequent_title_suffixes(raw.title))
    audit["title_suffixes_removed"] = suffixes
    dump_json(audit, C.RESULTS / "data_audit.json")
    dump_json(suffixes, C.MODELS / "title_suffixes.json")

    for prefix, df in (("clean", clean), ("dedup", dedup)):
        for name, part in zip(("train", "val", "test"), split(df)):
            save(part, f"{prefix}_{name}")
    # naive protocol: raw data, random split, duplicates and artifacts kept
    raw_ok = raw[raw.text.str.strip() != ""]
    for name, part in zip(("train", "val", "test"), split(raw_ok)):
        save(part, f"raw_{name}")

    fnn = load_fakenewsnet(exclude_titles=raw.title, strip_artifacts=True)
    save(fnn, "fnn_test")
    dump_json({"rows": len(fnn), "fake": int(fnn.label.sum()), "real": int((fnn.label == 0).sum()),
               "top_domains": fnn.source_domain.value_counts().head(15).to_dict()},
              C.RESULTS / "fakenewsnet_summary.json")


if __name__ == "__main__":
    main()

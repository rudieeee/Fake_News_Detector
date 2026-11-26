"""Loading, auditing and leakage-aware cleaning of the datasets.

Key findings of the WELFake audit (see results/data_audit.json):
  * The documented label convention ("0 = fake, 1 = real") is inverted with respect to
    the data: label 1 rows contain 0% Reuters datelines and are the fake articles.
  * ~13% of rows are exact duplicates -> a random split leaks test items into training.
  * Publisher signatures ("WASHINGTON (Reuters) -", "- The New York Times",
    "Featured image via ...", Getty credits, URLs) almost perfectly separate the classes.
    A model can reach high accuracy by learning *who published* rather than *what is said*.
"""
from __future__ import annotations

import re
import urllib.request

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config as C

# --------------------------------------------------------------------------------------
# Download
# --------------------------------------------------------------------------------------

def download(url: str, dest) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[data] {dest.name} already present")
        return
    print(f"[data] downloading {dest.name} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "fake-news-detector-research/1.0"})
    with urllib.request.urlopen(req) as r, open(dest, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)


def download_all() -> None:
    download(C.WELFAKE_URL, C.WELFAKE_CSV)
    download(C.FAKENEWSNET_URL, C.FAKENEWSNET_CSV)


# --------------------------------------------------------------------------------------
# Artifact (shortcut) removal
# --------------------------------------------------------------------------------------

_BODY_PATTERNS = [
    r"^[^\n]{0,150}?\(Reuters\)\s*[-–—]\s*",          # "WASHINGTON (Reuters) - " dateline
    r"\(Reuters\)",
    r"\bReuters\b",
    r"Featured image[^\n]*",                            # image credit footer (fake sites)
    r"(Photo|Image|Screenshot|Screen capture)s?\s+(by|via|credit|courtesy)[^\n.]*",
    r"Getty Images?",
    r"21st Century Wire",
    r"https?://\S+|www\.\S+",
    r"\bhttps?\b:?",                                   # mangled URL fragments ("https: .")
    r"—\s*[^—\n]{1,80}?\(\s*@?\w*\s*\)\s*[A-Z][a-z]+ \d{1,2},? \d{4}",  # embedded tweet signature
    r"pic\.?\s*twitter\.?\s*(com)?\S*",
    r"bit\.ly/\S+",
    r"@\w+",                                           # twitter handles
    r"(You can )?follow (him|her|them|us|[A-Z]\w+(\s[A-Z]\w+)?) on (Twitter|Facebook|Instagram)[^.\n]*\.?",
    r"(Reach|E-?mail|Contact) (him|her|them) (directly )?at[^.\n]*(\.\s?com)?\.?",
    r"\bREAD MORE\b:?[^\n]{0,160}",                     # fake-site footer / link farm
    r"\bh/t\b[^\n.]{0,80}",
]
_BODY_RE = [re.compile(p, flags=re.IGNORECASE | re.MULTILINE) for p in _BODY_PATTERNS]
_TITLE_SUFFIX_RE = re.compile(r"\s+[-–|]\s+[^-–|]{2,45}$")
_WS_RE = re.compile(r"\s+")


# title suffixes that are ordinary words: removed from titles, but never deleted from article bodies
GENERIC_SUFFIXES = {"agencies", "alternative", "conservative", "poll", "report", "source", "sources", "survival",
                    "available now", "wikileaks", "'s politics blog", "the knowledge you crave"}


def publisher_regex(suffixes) -> re.Pattern | None:
    """Regex matching publisher names (from title suffixes) so they can be removed from bodies too."""
    names = sorted({s for s in suffixes if len(s) >= 4 and s not in GENERIC_SUFFIXES}, key=len, reverse=True)
    if not names:
        return None
    alts = "|".join(re.escape(n).replace(r"\ ", r"\s+") for n in names)
    return re.compile(rf"\b(?:{alts})(?:\s+news)?\b", flags=re.IGNORECASE)


def strip_body_artifacts(text: str, publisher_rx: re.Pattern | None = None) -> str:
    for rx in _BODY_RE:
        text = rx.sub(" ", text)
    if publisher_rx is not None:
        text = publisher_rx.sub(" ", text)
    return _WS_RE.sub(" ", text).strip()


def strip_title_artifacts(title: str, suffixes: set[str]) -> str:
    """Remove trailing '- Publisher' suffixes that occur frequently in the corpus."""
    m = _TITLE_SUFFIX_RE.search(title)
    if m and m.group(0).strip(" -–|").strip().lower() in suffixes:
        title = title[: m.start()]
    title = re.sub(r"\bReuters\b", " ", title, flags=re.IGNORECASE)
    return _WS_RE.sub(" ", title).strip()


def frequent_title_suffixes(titles: pd.Series, min_count: int = 5) -> set[str]:
    """Label-free detection of publisher suffixes (e.g. 'The New York Times', 'Breitbart')."""
    suf = titles.str.extract(r"\s[-–|]\s([^-–|]{2,45})$")[0].dropna().str.strip().str.lower()
    counts = suf.value_counts()
    return set(counts[counts >= min_count].index)


# --------------------------------------------------------------------------------------
# WELFake
# --------------------------------------------------------------------------------------

def load_welfake_raw() -> pd.DataFrame:
    df = pd.read_csv(C.WELFAKE_CSV).drop(columns=["Unnamed: 0"], errors="ignore")
    df[["title", "text"]] = df[["title", "text"]].fillna("").astype(str)
    # Empirically verified: label 1 == fake (see module docstring). Map to project convention.
    df["label"] = np.where(df["label"] == 1, C.FAKE, C.REAL)
    return df


def audit_welfake(df: pd.DataFrame) -> dict:
    by = {lbl: df[df.label == lbl] for lbl in (C.FAKE, C.REAL)}
    pct = lambda s, pat: round(float(s.str.contains(pat, regex=True).mean() * 100), 2)
    sig = {
        "(Reuters) dateline in text": r"\(Reuters\)",
        "'Featured image' credit in text": r"Featured image",
        "Getty Images credit in text": r"Getty Images",
        "URL in text": r"https?://",
        "pic.twitter.com in text": r"pic\.twitter",
        "'- The New York Times' title suffix": r"- The New York Times$",
        "'[VIDEO]' tag in title": r"\[VIDEO\]|\(VIDEO\)",
    }
    out = {
        "rows": int(len(df)),
        "class_counts": {"fake": int((df.label == C.FAKE).sum()), "real": int((df.label == C.REAL).sum())},
        "empty_text_rows": int((df.text.str.strip() == "").sum()),
        "missing_title_rows": int((df.title.str.strip() == "").sum()),
        "duplicate_text_rows": int(df.duplicated("text").sum()),
        "duplicate_title_text_rows": int(df.duplicated(["title", "text"]).sum()),
        "texts_with_conflicting_labels": int((df.groupby("text").label.nunique() > 1).sum()),
        "label_inversion_evidence": {
            "pct_reuters_in_label1(original)": pct(df[df.label == C.FAKE].text, r"\(Reuters\)"),
            "pct_reuters_in_label0(original)": pct(df[df.label == C.REAL].text, r"\(Reuters\)"),
            "conclusion": "Documentation says 0=fake/1=real, but Reuters wire copy sits in label 0 -> label 1 is fake.",
        },
        "source_signatures_pct": {
            name: {"fake": pct(by[C.FAKE].text if "text" in name else by[C.FAKE].title, pat),
                   "real": pct(by[C.REAL].text if "text" in name else by[C.REAL].title, pat)}
            for name, pat in sig.items()
        },
    }
    return out


def clean_welfake(df: pd.DataFrame, strip_artifacts: bool = True) -> pd.DataFrame:
    """Leakage-aware cleaning: drop empties, de-duplicate, remove conflicts, strip signatures."""
    df = df.copy()
    df = df[df.text.str.strip().str.len() >= 20]                      # empty / near-empty bodies
    if strip_artifacts:
        suffixes = frequent_title_suffixes(df.title)
        df["title"] = df.title.map(lambda t: strip_title_artifacts(t, suffixes))
        prx = publisher_regex(suffixes)
        df["text"] = df.text.map(lambda t: strip_body_artifacts(t, prx))
        df = df[df.text.str.len() >= 20]
    # de-duplicate on a normalised key (case/space/punctuation-insensitive)
    key = (df.title + " " + df.text).str.lower().str.replace(r"[^a-z0-9]+", " ", regex=True).str.strip()
    df = df.assign(_key=key)
    conflicted = df.groupby("_key").label.nunique()
    df = df[~df._key.isin(conflicted[conflicted > 1].index)]
    df = df.drop_duplicates("_key").drop(columns="_key")
    # body-only de-dup too (same article re-posted with different headline)
    bkey = df.text.str.lower().str.replace(r"[^a-z0-9]+", " ", regex=True).str.strip()
    df = df.loc[~bkey.duplicated()]
    return df.reset_index(drop=True)


def split(df: pd.DataFrame, test_size=0.15, val_size=0.15, seed=C.SEED):
    train, test = train_test_split(df, test_size=test_size, stratify=df.label, random_state=seed)
    train, val = train_test_split(train, test_size=val_size / (1 - test_size), stratify=train.label,
                                  random_state=seed)
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


# --------------------------------------------------------------------------------------
# FakeNewsNet (out-of-domain, headlines only)
# --------------------------------------------------------------------------------------

def load_fakenewsnet(exclude_titles: pd.Series | None = None, strip_artifacts: bool = True) -> pd.DataFrame:
    df = pd.read_csv(C.FAKENEWSNET_CSV)
    df = df.rename(columns={"real": "is_real"})
    df["title"] = df.title.fillna("").astype(str)
    df["label"] = np.where(df.is_real == 1, C.REAL, C.FAKE)
    df["text"] = ""
    df = df[df.title.str.split().str.len() >= 3]
    if strip_artifacts:
        suffixes = frequent_title_suffixes(df.title)
        df["title"] = df.title.map(lambda t: strip_title_artifacts(t, suffixes))
    norm = lambda s: s.str.lower().str.replace(r"[^a-z0-9]+", " ", regex=True).str.strip()
    df = df.assign(_k=norm(df.title)).drop_duplicates("_k")
    if exclude_titles is not None:  # remove cross-dataset contamination
        df = df[~df._k.isin(set(norm(exclude_titles)))]
    domain = df.news_url.fillna("").str.extract(r"(?:https?://)?(?:www\.)?([^/]+)")[0]
    df["source_domain"] = df.source_domain.fillna(domain)
    return df.drop(columns="_k").reset_index(drop=True)

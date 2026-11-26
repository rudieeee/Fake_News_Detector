"""Fast sanity checks:  .venv/bin/python -m pytest -q tests"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fnd.data import strip_body_artifacts, strip_title_artifacts
from fnd.features import STYLE_FEATURES, style_vector


def test_strips_publisher_signatures():
    t = "WASHINGTON (Reuters) - The Senate voted on Monday. Featured image via Getty Images"
    out = strip_body_artifacts(t)
    assert "Reuters" not in out and "Featured image" not in out and "Getty" not in out
    assert out.startswith("The Senate voted")
    assert strip_title_artifacts("Trump meets Xi - The New York Times", {"the new york times"}) == "Trump meets Xi"


def test_style_vector_shape_and_cues():
    calm = style_vector("Senate passes budget bill", 'The Senate passed the bill, officials said. "It is done," he said.')
    loud = style_vector("SHOCKING!!! You WON'T BELIEVE THIS [VIDEO]", "WOW! Just watch this!!! You must share it!")
    assert len(calm) == len(STYLE_FEATURES)
    i = STYLE_FEATURES.index
    assert loud[i("title_caps_char_ratio")] > calm[i("title_caps_char_ratio")]
    assert calm[i("body_attribution_ratio")] > loud[i("body_attribution_ratio")]
    assert loud[i("title_has_bracket")] == 1.0


def test_saved_model_predicts():
    from fnd import config as C
    if not (C.MODELS / "lase_fnd.joblib").exists():
        return
    from fnd.detector import FakeNewsDetector
    det = FakeNewsDetector.load()
    p = det.predict_proba(["BREAKING: You Won't BELIEVE What Obama Just Did [VIDEO]"],
                          ["This is SHOCKING!!! Watch the video and share before they delete it! The media lies to you!"])
    assert 0.0 <= p[0] <= 1.0 and p[0] > 0.5

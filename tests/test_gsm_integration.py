"""GSM inference module and the unified composition + GSM analysis (module and Streamlit app)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from configs.config import DEFAULT_CHECKPOINT, GSM_CHECKPOINT, PROJECT_ROOT
from inference.analysis import analyze_fabric
from utils.image_utils import InvalidImageError

GSM_DATA = PROJECT_ROOT / "GSM_Fabric" / "Dataset"
APP = str(PROJECT_ROOT / "app" / "streamlit_app.py")

try:
    import timm  # noqa: F401
    HAVE_TIMM = True
except ImportError:
    HAVE_TIMM = False

needs_gsm = pytest.mark.skipif(not (GSM_CHECKPOINT.is_file() and HAVE_TIMM), reason="GSM checkpoint or timm missing")
needs_gsm_data = pytest.mark.skipif(not (GSM_DATA / "dataset.csv").is_file(), reason="GSM dataset not present")


@pytest.fixture(scope="module")
def gsm_cpu():
    from inference.gsm.predict import GSMPredictor

    return GSMPredictor(device="cpu")


def _gsm_images(n=3):
    df = pd.read_csv(GSM_DATA / "dataset.csv")
    return [GSM_DATA / "images" / name for name in df.image_name[:n]]


# --------------------------------------------------------------------------- GSM module
@needs_gsm
@needs_gsm_data
def test_gsm_prediction_is_finite_on_dataset_image(gsm_cpu):
    for path in _gsm_images():
        r = gsm_cpu.predict(path)
        assert isinstance(r.gsm, float) and math.isfinite(r.gsm) and r.unit == "g/m²"
    assert gsm_cpu.info["image_size"] == 352 and gsm_cpu.info["architecture"] == "efficientnet_b3"


@needs_gsm
@needs_gsm_data
def test_gsm_matches_original_flask_pipeline(gsm_cpu):
    """Same numbers as GSM_Fabric/flask_app/app.py::predict_gsm_pytorch (cv2.imread path), not just 'a number'."""
    import cv2

    for path in _gsm_images(2):
        img = cv2.resize(cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB), (352, 352))
        t = torch.from_numpy(img.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
        t = (t - torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)) / torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        with torch.no_grad():
            legacy = gsm_cpu.model(t).item()
        assert gsm_cpu.predict(path).gsm == pytest.approx(legacy, abs=1e-4)
        assert gsm_cpu.predict(Path(path).read_bytes()).gsm == pytest.approx(legacy, abs=1e-4)


@needs_gsm
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_gsm_cuda_matches_cpu(gsm_cpu, texture):
    from inference.gsm.predict import GSMPredictor

    img = texture(5, (200, 200))
    assert GSMPredictor(device="cuda").predict(img).gsm == pytest.approx(gsm_cpu.predict(img).gsm, abs=0.05)


@needs_gsm
def test_gsm_invalid_inputs(gsm_cpu, tmp_path):
    with pytest.raises(InvalidImageError):
        gsm_cpu.predict(b"definitely not an image")
    with pytest.raises(InvalidImageError):
        gsm_cpu.predict(tmp_path / "missing.jpg")
    with pytest.raises(InvalidImageError):
        gsm_cpu.predict(Image.new("RGB", (10, 10)))


@needs_gsm
def test_gsm_does_not_modify_input_image(gsm_cpu, texture):
    img = texture(3, (120, 90))
    size, before = img.size, np.asarray(img).copy()
    gsm_cpu.predict(img)
    assert img.size == size and np.array_equal(np.asarray(img), before)


def test_gsm_missing_checkpoint_raises(tmp_path):
    from inference.gsm.predict import GSMCheckpointError, GSMPredictor

    with pytest.raises(GSMCheckpointError):
        GSMPredictor(tmp_path / "nope.pt", device="cpu")


# --------------------------------------------------------------------------- unified analysis
class _Spy:
    def __init__(self, out=None, fail=False):
        self.seen, self.received, self.out, self.fail = [], [], out, fail

    def predict(self, image):
        self.seen.append(image)
        self.received.append(np.asarray(image).copy())   # pixels as received, before any mutation
        if self.fail:
            raise RuntimeError("boom")
        image.thumbnail((8, 8))   # a model that mutates its input must not affect the other model
        return self.out


def test_both_models_receive_the_same_original_image(texture):
    img = texture(1, (150, 100))
    original = np.asarray(img).copy()
    comp, gsm = _Spy("comp"), _Spy("gsm")
    a = analyze_fabric(img, comp, gsm)
    assert (a.composition, a.gsm, a.composition_error, a.gsm_error) == ("comp", "gsm", None, None)
    assert comp.seen[0] is not gsm.seen[0] and comp.seen[0] is not a.image
    assert np.array_equal(comp.received[0], original)            # both got the full-size original pixels,
    assert np.array_equal(gsm.received[0], original)             # GSM not shrunk by the composition model
    assert np.array_equal(np.asarray(a.image), original)         # original returned unchanged
    assert np.array_equal(np.asarray(img), original)


@pytest.mark.parametrize("failing", ["composition", "gsm"])
def test_one_model_failing_keeps_the_other(texture, failing):
    comp = _Spy("comp", fail=failing == "composition")
    gsm = _Spy("gsm", fail=failing == "gsm")
    a = analyze_fabric(texture(2), comp, gsm)
    if failing == "composition":
        assert a.composition is None and "boom" in a.composition_error and a.gsm == "gsm"
    else:
        assert a.gsm is None and "boom" in a.gsm_error and a.composition == "comp"


def test_unavailable_model_is_reported(texture):
    a = analyze_fabric(texture(4), _Spy("comp"), None)
    assert a.composition == "comp" and a.gsm is None and "not available" in a.gsm_error


def test_invalid_image_raises_before_any_model():
    comp, gsm = _Spy(), _Spy()
    with pytest.raises(InvalidImageError):
        analyze_fabric(b"nope", comp, gsm)
    assert not comp.seen and not gsm.seen


@needs_gsm
@pytest.mark.skipif(not DEFAULT_CHECKPOINT.is_file(), reason="composition checkpoint missing")
def test_real_models_composition_result_unchanged(gsm_cpu, texture):
    from inference.composition.predict import CompositionPredictor

    comp = CompositionPredictor(DEFAULT_CHECKPOINT, device="cpu")
    img = texture(7, (256, 256))
    a = analyze_fabric(img, comp, gsm_cpu)
    direct = comp.predict(img)
    assert a.composition.predicted_class == direct.predicted_class
    assert a.composition.probabilities == pytest.approx(direct.probabilities, abs=1e-6)
    assert a.gsm.gsm == pytest.approx(gsm_cpu.predict(img).gsm, abs=1e-5)


# --------------------------------------------------------------------------- Streamlit app
@needs_gsm
@pytest.mark.skipif(not DEFAULT_CHECKPOINT.is_file(), reason="composition checkpoint missing")
def test_app_shows_both_results_and_does_not_rerun_inference(monkeypatch):
    from streamlit.testing.v1 import AppTest

    import inference.analysis as analysis

    calls = []
    real = analysis.analyze_fabric

    def counting(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(analysis, "analyze_fabric", counting)
    at = AppTest.from_file(APP, default_timeout=300).run()
    assert not at.exception, at.exception
    if not at.selectbox:
        pytest.skip("held-out composition samples not available")
    at.selectbox[0].set_value(0).run()
    at.button[0].click().run()
    assert not at.exception, at.exception
    assert len(calls) == 1
    texts = " ".join(m.value for m in at.markdown)
    assert "g/m² (GSM)" in texts and "Estimated fabric weight" in texts     # GSM card
    assert "Fabric composition" in texts and "uncalibrated" in texts         # composition card
    assert len(at.dataframe[0].value) == 13                                  # composition table unchanged
    assert any("62 g/m²" in c.value for c in at.caption)                     # GSM disclaimer shown
    assert not any("GSM estimate failed" in e.value for e in at.error)

    at.run()                                                                 # plain rerun: results kept, no inference
    assert len(calls) == 1
    assert "g/m² (GSM)" in " ".join(m.value for m in at.markdown)

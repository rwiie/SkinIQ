"""The server's ONNX copy of the skin-concern model (skiniq/vision/onnx_classifier.py) must give
the same results as the PyTorch model it was exported from."""

import json

import numpy as np
import pytest
from PIL import Image

from skiniq.vision.onnx_classifier import OnnxSkinClassifier, meta_path, preprocess

torch = pytest.importorskip("torch")
pytest.importorskip("onnx")


def _photo(seed=0, shape=(260, 200, 3)):
    return Image.fromarray(np.random.default_rng(seed).integers(0, 256, shape, dtype=np.uint8))


def test_preprocess_matches_the_training_eval_transform():
    from skiniq.vision.model import eval_transform

    img = _photo()
    expected = eval_transform(224)(img).numpy()[None]
    assert np.abs(preprocess(img, 224) - expected).max() < 1e-5


@pytest.fixture
def exported(tmp_path):
    """A small conv net exported to ONNX the way tools/export_onnx.py does, with its metadata."""
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3, stride=4), torch.nn.ReLU(),
                              torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Linear(4, 3)).eval()
    path = tmp_path / "model.onnx"
    torch.onnx.export(net, torch.zeros(1, 3, 32, 32), str(path), input_names=["image"], output_names=["logits"],
                      dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}}, opset_version=17, dynamo=False)
    meta_path(path).write_text(json.dumps({"labels": ["acne", "redness", "wrinkles"], "image_size": 32,
                                           "multilabel": True, "thresholds": None, "source_sha256": "abc"}))
    return net, path


def test_onnx_model_gives_the_pytorch_probabilities_with_tta(exported):
    from skiniq.vision.model import eval_transform

    net, path = exported
    clf = OnnxSkinClassifier.load(path)
    clf.tta = True
    assert clf.labels == ["acne", "redness", "wrinkles"] and clf.multilabel and clf.source_sha256 == "abc"
    img = _photo(1)
    with torch.no_grad():
        views = [img, img.transpose(Image.FLIP_LEFT_RIGHT)]
        expected = net(torch.stack([eval_transform(32)(v) for v in views])).sigmoid().mean(0).tolist()
    got = clf.predict(img)
    assert list(got.values()) == sorted(got.values(), reverse=True)
    assert max(abs(got[k] - e) for k, e in zip(clf.labels, expected)) < 1e-5


def test_pipeline_uses_the_onnx_export_next_to_the_checkpoint(exported, monkeypatch):
    from skiniq import pipeline

    _, path = exported
    monkeypatch.setattr(pipeline, "SKIN_CONCERN_MODEL", path.with_suffix(".pt"))  # no .pt needed
    monkeypatch.setattr(pipeline, "_CLASSIFIERS", {})
    clf = pipeline.load_classifier()
    assert isinstance(clf, OnnxSkinClassifier)
    assert clf.tta is False  # not the app's v2 checkpoint, so no v2 thresholds or TTA
    assert pipeline.load_classifier() is clf  # loaded once

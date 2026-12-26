import importlib.util
import json
from pathlib import Path

import pytest
import torch
from PIL import Image

from skiniq.vision.model import SkinClassifier, eval_transform, train_transform

ROOT = Path(__file__).resolve().parent.parent


def load_train_module():
    spec = importlib.util.spec_from_file_location("train", ROOT / "training" / "train.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_transforms_output_model_input_shape():
    img = Image.new("RGB", (640, 480), (200, 150, 120))
    assert train_transform(64)(img).shape == (3, 64, 64)
    assert eval_transform(64)(img).shape == (3, 64, 64)


def test_class_weights_favour_rare_classes():
    train = load_train_module()
    w = train.class_weights([0] * 90 + [1] * 10, n_classes=2)
    assert w[1] > w[0]
    assert w.mean().item() == pytest.approx(1.0)


@pytest.fixture
def tiny_dataset(tmp_path):
    for split in ("train", "val", "test"):
        for label, color in (("dry", (220, 200, 180)), ("oily", (120, 80, 60))):
            d = tmp_path / "skin_type" / split / label
            d.mkdir(parents=True)
            for i in range(4):
                Image.new("RGB", (40, 40), tuple(c + i for c in color)).save(d / f"{i}.jpg")
    return tmp_path


def test_training_writes_checkpoint_and_metrics(tiny_dataset, tmp_path):
    train = load_train_module()
    out = tmp_path / "models"
    metrics = train.main([
        "--task", "skin_type", "--data-dir", str(tiny_dataset), "--out-dir", str(out),
        "--model", "tf_efficientnetv2_b0", "--no-pretrained", "--img-size", "32",
        "--epochs", "1", "--batch-size", "4", "--num-workers", "0",
    ])

    task_dir = out / "skin_type"
    for name in ("model.pt", "history.csv", "metrics.json", "confusion_matrix.csv", "confusion_matrix.png"):
        assert (task_dir / name).exists(), name
    assert metrics["test_size"] == 8
    assert set(json.loads((task_dir / "metrics.json").read_text())["per_class"]) == {"dry", "oily"}

    clf = SkinClassifier.load(task_dir / "model.pt", device="cpu")
    probs = clf.predict(Image.new("RGB", (100, 100)))
    assert set(probs) == {"dry", "oily"}
    assert sum(probs.values()) == pytest.approx(1.0, abs=1e-4)
    assert list(probs.values()) == sorted(probs.values(), reverse=True)
    assert isinstance(clf.model, torch.nn.Module)


def test_strong_augmentation_keeps_shape():
    img = Image.new("RGB", (640, 480), (200, 150, 120))
    assert train_transform(64, "strong")(img).shape == (3, 64, 64)
    with pytest.raises(ValueError):
        train_transform(64, "extreme")


def test_freeze_leaves_only_classifier_trainable():
    from skiniq.vision.model import build_model

    train = load_train_module()
    model = build_model(4, "tf_efficientnetv2_b0", pretrained=False)
    head = {id(p) for p in model.get_classifier().parameters()}

    train.set_backbone_trainable(model, trainable=False)
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert trainable and all(id(p) in head for p in trainable)

    train.set_backbone_trainable(model, trainable=True)
    assert all(p.requires_grad for p in model.parameters())


def test_frozen_epoch_does_not_change_backbone(tiny_dataset, tmp_path):
    train = load_train_module()
    out = tmp_path / "models"
    common = [
        "--task", "skin_type", "--data-dir", str(tiny_dataset), "--out-dir", str(out),
        "--model", "tf_efficientnetv2_b0", "--no-pretrained", "--img-size", "32",
        "--epochs", "1", "--batch-size", "4", "--num-workers", "0", "--patience", "1",
    ]
    train.main(common + ["--run-name", "frozen", "--freeze-epochs", "1", "--aug", "strong",
                         "--drop-rate", "0.3", "--drop-path-rate", "0.2"])
    torch.manual_seed(42)  # same random init as the run above (seed 42)
    from skiniq.vision.model import build_model

    init = build_model(2, "tf_efficientnetv2_b0", pretrained=False).state_dict()
    trained = torch.load(out / "frozen" / "model.pt", weights_only=False)

    assert trained["state_dict"]["conv_stem.weight"].equal(init["conv_stem.weight"])
    assert not trained["state_dict"]["classifier.weight"].equal(init["classifier.weight"])
    metrics = json.loads((out / "frozen" / "metrics.json").read_text())
    assert metrics["run_name"] == "frozen" and metrics["settings"]["aug"] == "strong"


def test_multilabel_checkpoint_gives_independent_probabilities(tmp_path):
    from skiniq.config import SKIN_CONDITIONS
    from skiniq.vision.model import build_model

    model = build_model(6, "tf_efficientnetv2_b0", pretrained=False)
    thresholds = {c: 0.4 for c in SKIN_CONDITIONS}
    torch.save({"state_dict": model.state_dict(), "labels": list(SKIN_CONDITIONS),
                "model_name": "tf_efficientnetv2_b0", "image_size": 32, "multilabel": True,
                "thresholds": thresholds}, tmp_path / "ml.pt")
    clf = SkinClassifier.load(tmp_path / "ml.pt", device="cpu")
    assert clf.multilabel and clf.thresholds == thresholds
    probs = clf.predict(Image.new("RGB", (64, 64), (200, 150, 120)))
    assert all(0 < p < 1 for p in probs.values())
    assert sum(probs.values()) != pytest.approx(1.0, abs=1e-3)  # sigmoid, not softmax


def test_mirror_tta_averages_the_photo_and_its_mirror(tmp_path):
    from skiniq.config import SKIN_CONDITIONS
    from skiniq.vision.model import build_model

    torch.manual_seed(0)
    model = build_model(6, "tf_efficientnetv2_b0", pretrained=False)
    torch.save({"state_dict": model.state_dict(), "labels": list(SKIN_CONDITIONS),
                "model_name": "tf_efficientnetv2_b0", "image_size": 32, "multilabel": True}, tmp_path / "ml.pt")
    clf = SkinClassifier.load(tmp_path / "ml.pt", device="cpu")
    img = Image.new("RGB", (64, 64), (200, 150, 120))
    img.paste((40, 20, 20), (0, 0, 20, 64))                     # asymmetric: the mirror image differs
    plain, mirrored = clf.predict(img), clf.predict(img.transpose(Image.FLIP_LEFT_RIGHT))
    clf.tta = True
    both = clf.predict(img)
    for c in SKIN_CONDITIONS:
        assert both[c] == pytest.approx((plain[c] + mirrored[c]) / 2, abs=1e-5)


def test_app_model_uses_its_own_setup_and_thresholds():
    from skiniq import pipeline
    from skiniq.vision import weights

    from skiniq.config import SKIN_CONDITIONS

    assert set(weights.APP_THRESHOLDS) == set(SKIN_CONDITIONS)
    if not weights.SKIN_CONCERN_MODEL.exists():
        pytest.skip("app model not downloaded")
    pipeline._CLASSIFIERS.clear()
    clf = pipeline.load_classifier(download=False)
    assert clf.tta == weights.USE_TTA and clf.thresholds == weights.APP_THRESHOLDS


def test_app_thresholds_are_the_soft_models_single_image_best_f1_thresholds():
    """APP_THRESHOLDS come from the saved scoring of the app's model (v2_author_soft, single image, best F1)."""
    import json

    import pandas as pd

    from skiniq.vision import weights

    assert weights.USE_TTA is False
    f = pd.read_csv(ROOT / "training" / "results" / "v2_author_soft_comparison" / "comparison.csv")
    row = f[(f.model == "v2_author_soft") & (f.setup == "single image")
            & (f.thresholds == "retuned on these val labels")].iloc[0]
    assert json.loads(row.threshold_values) == weights.APP_THRESHOLDS
    m = json.loads((ROOT / "training" / "results" / "skin_concerns_v2_author_soft" / "metrics.json").read_text())
    assert m["thresholds"] == weights.APP_THRESHOLDS
    assert "acne:redness=0.4" in m["settings"]["soft_unknown"] and "acne:hyperpigmentation=0.7" in m["settings"]["soft_unknown"]


@pytest.mark.parametrize("notebook", sorted((ROOT / "training").glob("*.ipynb")), ids=lambda p: p.name)
def test_notebook_code_cells_are_valid_python(notebook):
    """Colab cells (including !shell and %magic lines) must at least parse."""
    transformer = pytest.importorskip("IPython.core.inputtransformer2").TransformerManager()
    nb = json.loads(notebook.read_text())
    for i, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        assert not any(line.rstrip().endswith("\\\\") for line in src.splitlines()), f"cell {i}: broken line continuation"
        compile(transformer.transform_cell(src), f"{notebook.name}[{i}]", "exec")

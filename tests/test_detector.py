import pytest
import torch
from PIL import Image

from src import detector
from src.detector import detect_objects


class _FakeModel:
    """Stands in for the torchvision model so tests run fast and offline."""

    def __init__(self, boxes, labels, scores):
        self.output = {
            "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.tensor(labels, dtype=torch.int64),
            "scores": torch.tensor(scores, dtype=torch.float32),
        }
        self.calls = 0

    def __call__(self, images):
        self.calls += 1
        assert len(images) == 1 and images[0].shape[0] == 3
        return [self.output]


_CATEGORIES = ["__background__", "person", "bicycle", "car"]


@pytest.fixture
def fake_model(monkeypatch):
    model = _FakeModel(
        boxes=[[10, 10, 40, 50], [50, 20, 90, 60], [5, 5, 20, 20]],
        labels=[1, 3, 2],
        scores=[0.6, 0.9, 0.3],
    )
    monkeypatch.setattr(detector, "_load_model", lambda: (model, _CATEGORIES))
    return model


def _image() -> Image.Image:
    return Image.new("RGB", (100, 80), color=(30, 30, 30))


def test_returns_objects_above_threshold_sorted_by_score(fake_model):
    result = detect_objects(_image(), score_threshold=0.5)
    assert [obj["label"] for obj in result["objects"]] == ["car", "person"]
    assert result["objects"][0]["box"] == (50.0, 20.0, 90.0, 60.0)
    assert result["count"] == 2
    assert result["mean_score"] == pytest.approx((0.9 + 0.6) / 2)


def test_lower_threshold_keeps_more_objects(fake_model):
    assert detect_objects(_image(), score_threshold=0.2)["count"] == 3
    assert detect_objects(_image(), score_threshold=0.95)["count"] == 0


def test_no_detection_gives_zero_mean_score(monkeypatch):
    empty = _FakeModel(boxes=[], labels=[], scores=[])
    monkeypatch.setattr(detector, "_load_model", lambda: (empty, _CATEGORIES))
    result = detect_objects(_image())
    assert result["objects"] == []
    assert result["count"] == 0
    assert result["mean_score"] == 0.0


def test_returns_annotated_copy_and_keeps_input(fake_model):
    original = _image()
    result = detect_objects(original)
    assert result["image"].size == original.size
    assert result["image"].mode == "RGB"
    assert result["image"].tobytes() != original.tobytes()  # boxes were drawn
    assert original.getpixel((50, 20)) == (30, 30, 30)  # input left untouched


def test_accepts_file_path(fake_model, tmp_path):
    path = tmp_path / "night.png"
    _image().save(path)
    assert detect_objects(str(path))["count"] == 2


@pytest.mark.parametrize("threshold", [-0.1, 1.5])
def test_rejects_threshold_out_of_range(fake_model, threshold):
    with pytest.raises(ValueError):
        detect_objects(_image(), score_threshold=threshold)
    assert fake_model.calls == 0


def test_missing_file_raises(fake_model):
    with pytest.raises(FileNotFoundError):
        detect_objects("does/not/exist.jpg")


def test_rejects_unsupported_input(fake_model):
    with pytest.raises(TypeError):
        detect_objects(123)

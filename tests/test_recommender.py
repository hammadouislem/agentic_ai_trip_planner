"""Two-tower model shapes / checkpoint round-trip and the prototype inference profile."""
import numpy as np
import torch

from training import two_tower
from training.features import CATEGORIES, EMB_DIM, FEATURE_DIM, prototype_profile


def test_score_all_shape_and_forward_range():
    model = two_tower.TwoTower(FEATURE_DIM, 16)
    users, items = torch.randn(3, FEATURE_DIM), torch.randn(5, FEATURE_DIM)
    assert model.score_all(users, items).shape == (3, 5)
    assert 0.0 <= float(model(users[:1], items[:1])) <= 1.0


def test_save_load_roundtrip(tmp_path):
    model = two_tower.TwoTower(FEATURE_DIM, 16).eval()
    path = tmp_path / "m.pth"
    two_tower.save(model, path, 16, trained_on="test")
    loaded = two_tower.load(path)
    x, y = torch.randn(2, FEATURE_DIM), torch.randn(4, FEATURE_DIM)
    assert torch.allclose(model.score_all(x, y), loaded.score_all(x, y))
    assert loaded.meta["trained_on"] == "test"


def test_prototype_profile_matches_training_format():
    feats = np.random.default_rng(0).random((6, FEATURE_DIM)).astype(np.float32)
    cats = ["history", "history", "nature", "food", "culture", "nature"]
    p = prototype_profile(feats, cats, ["history"], 30000, 3)
    assert p.shape == (FEATURE_DIM,)
    assert np.isclose(np.linalg.norm(p[-EMB_DIM:]), 1.0, atol=1e-5)
    assert p[CATEGORIES.index("history")] == 1.0 and p[:len(CATEGORIES)].sum() == 1.0

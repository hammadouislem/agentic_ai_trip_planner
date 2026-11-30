"""Two-tower neural recommender (user tower + item tower, dot product, sigmoid)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Tower(nn.Module):
    """Dense(128, ReLU) -> Dropout(0.2) -> Dense(out_dim) -> L2 normalise."""

    def __init__(self, in_dim, out_dim=64):
        """Create the two dense layers."""
        super().__init__()
        self.dense1 = nn.Linear(in_dim, 128)
        self.dropout = nn.Dropout(0.2)
        self.dense2 = nn.Linear(128, out_dim)

    def forward(self, x):
        """Return the unit-length embedding of x."""
        x = self.dropout(F.relu(self.dense1(x)))
        return F.normalize(self.dense2(x), p=2, dim=-1)


class TwoTower(nn.Module):
    """Scores (user profile, item features) pairs with sigmoid(scale * <u, i>)."""

    def __init__(self, feature_dim, out_dim=64):
        """Build both towers; a learnable scale lets cosine scores reach confident probabilities."""
        super().__init__()
        self.user_tower = Tower(feature_dim, out_dim)
        self.item_tower = Tower(feature_dim, out_dim)
        self.scale = nn.Parameter(torch.tensor(5.0))

    def logits(self, users, items):
        """Raw pairwise scores before the sigmoid (used with BCEWithLogits for stability)."""
        return self.scale * (self.user_tower(users) * self.item_tower(items)).sum(-1)

    def forward(self, users, items):
        """Probability that the user likes the item."""
        return torch.sigmoid(self.logits(users, items))

    @torch.no_grad()
    def score_all(self, users, items):
        """Score matrix [n_users, n_items] for ranking evaluation and inference."""
        self.eval()
        return self.scale * self.user_tower(users) @ self.item_tower(items).T


def save(model, path, out_dim, **meta):
    """Save weights, the architecture info needed to reload, and metadata (embed_model, training data, loss...)."""
    from config import EMBED_MODEL
    torch.save({"state_dict": model.state_dict(), "feature_dim": model.user_tower.dense1.in_features,
                "out_dim": out_dim, "meta": {"embed_model": EMBED_MODEL, **meta}}, path)


def load(path):
    """Reload a saved two-tower model in eval mode; warns if it was trained with another embedding model."""
    import warnings
    from config import EMBED_MODEL
    ckpt = torch.load(path, map_location="cpu")
    model = TwoTower(ckpt["feature_dim"], ckpt["out_dim"])
    model.load_state_dict(ckpt["state_dict"])
    trained_with = ckpt.get("meta", {}).get("embed_model", "sentence-transformers/all-MiniLM-L6-v2")
    if trained_with != EMBED_MODEL:
        warnings.warn(f"{path} was trained with {trained_with} but EMBED_MODEL={EMBED_MODEL}: features do not match")
    model.meta = ckpt.get("meta", {})
    return model.eval()

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

# ── Synthetic data: 3 clusters in 2D ─────────────────────────────


def sample_triplet(n):
    """Sample n triplets (anchor, positive, negative) from 3 clusters."""
    centres = torch.tensor([[-2.0, 0.0], [2.0, 0.0], [0.0, 3.0]])

    # Pick anchor class, then sample anchor + positive from same class
    cls = torch.randint(0, 3, (n,))
    anchor = centres[cls] + 0.5 * torch.randn(n, 2)
    positive = centres[cls] + 0.5 * torch.randn(n, 2)

    # Pick a different class for the negative
    neg_cls = (cls + torch.randint(1, 3, (n,))) % 3
    negative = centres[neg_cls] + 0.5 * torch.randn(n, 2)

    return anchor, positive, negative


# ── Embedding network ─────────────────────────────────────────────


class EmbeddingNet(nn.Module):
    def __init__(self, embed_dim=16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 64),
            nn.ReLU(),
            nn.Linear(64, embed_dim),
        )

    def forward(self, x):
        """Map input to unit-normalised embedding."""
        e = self.net(x)
        return F.normalize(e, p=2, dim=-1)  # ||f(x)||_2 = 1


# ── Triplet loss ──────────────────────────────────────────────────


def triplet_loss(anchor, positive, negative, alpha=0.2):
    """
    L = sum[ ||f(a) - f(p)||^2 - ||f(a) - f(n)||^2 + alpha ]+
    """
    d_pos = (anchor - positive).pow(2).sum(dim=-1)  # ||f(a) - f(p)||^2
    d_neg = (anchor - negative).pow(2).sum(dim=-1)  # ||f(a) - f(n)||^2
    losses = torch.clamp(d_pos - d_neg + alpha, min=0)  # hinge [·]+
    return losses.mean()


# ── Training loop ─────────────────────────────────────────────────

model = EmbeddingNet()
optimizer = optim.Adam(model.parameters(), lr=1e-3)
alpha = 0.2  # margin

for step in range(3000):
    a, p, n = sample_triplet(256)

    # Embed all three
    e_a = model(a)
    e_p = model(p)
    e_n = model(n)

    loss = triplet_loss(e_a, e_p, e_n, alpha)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (step + 1) % 500 == 0:
        # Fraction of triplets where constraint is satisfied
        with torch.no_grad():
            d_p = (e_a - e_p).pow(2).sum(-1)
            d_n = (e_a - e_n).pow(2).sum(-1)
            acc = (d_p + alpha < d_n).float().mean()
        print(
            f"Step {step + 1:4d} | loss = {loss.item():.4f} | triplet acc = {acc.item():.2%}"
        )

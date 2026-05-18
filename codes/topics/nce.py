import torch
import torch.nn as nn
import torch.optim as optim


# ── True distribution: mixture of 3 Gaussians in 2D ──────────────
def sample_data(n):
    """Sample from a mixture of three 2D Gaussians."""
    means = torch.tensor([[-2.0, 0.0], [2.0, 0.0], [0.0, 3.0]])
    k = torch.randint(0, 3, (n,))
    samples = means[k] + 0.5 * torch.randn(n, 2)
    return samples


# ── Noise distribution: standard 2D Gaussian ─────────────────────
noise_dist = torch.distributions.MultivariateNormal(torch.zeros(2), torch.eye(2))


def sample_noise(n):
    return noise_dist.sample((n,))


def log_p_noise(y):
    return noise_dist.log_prob(y)


# ── Unnormalised model: MLP + learnable c ─────────────────────────
class NCEModel(nn.Module):
    def __init__(self, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )  # outputs: ln p_m^0(x; alpha)
        self.c = nn.Parameter(torch.zeros(1))  # log-normalisation constant

    def log_pm(self, x):
        """Compute ln p_m(x; theta) = ln p_m^0(x; alpha) + c."""
        return self.net(x).squeeze(-1) + self.c


# ── NCE objective ─────────────────────────────────────────────────
def nce_loss(model, x_data, y_noise):
    """
    Compute -J_T(theta).
    We minimise the negative objective (equivalent to maximising J_T).
    """
    # Log-ratio G(u, theta) = ln p_m(u) - ln p_n(u)
    G_data = model.log_pm(x_data) - log_p_noise(x_data)
    G_noise = model.log_pm(y_noise) - log_p_noise(y_noise)

    # h(u; theta) = sigmoid(G(u; theta))
    # J_T = (1/2T) * sum[ ln h(x_t) + ln(1 - h(y_t)) ]
    # Using log-sigmoid for numerical stability:
    #   ln h(u)     = ln sigmoid(G)  = log_sigmoid(G)
    #   ln(1-h(u))  = ln sigmoid(-G) = log_sigmoid(-G)
    loss_data = -torch.nn.functional.logsigmoid(G_data).mean()
    loss_noise = -torch.nn.functional.logsigmoid(-G_noise).mean()

    return (loss_data + loss_noise) / 2


# ── Training loop ─────────────────────────────────────────────────
model = NCEModel()
optimizer = optim.Adam(model.parameters(), lr=1e-3)
T = 1024  # Samples per batch

for step in range(5000):
    x = sample_data(T)
    y = sample_noise(T)

    loss = nce_loss(model, x, y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (step + 1) % 1000 == 0:
        print(
            f"Step {step + 1:5d} | loss = {loss.item():.4f} | c = {model.c.item():.4f}"
        )

# ── After training ────────────────────────────────────────────────
# model.log_pm(x) now approximates ln p_d(x)
# model.c has converged to approximately -ln Z(alpha)

print(f"\nLearned c = {model.c.item():.4f}")
print("(If the model has self-normalised, c should be close to 0)")

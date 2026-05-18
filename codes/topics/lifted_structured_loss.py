import torch
import torch.nn.functional as F


def lifted_structured_loss(embeddings, labels, margin=1.0):
    """
    Lifted structured loss (smooth approximation).

    Args:
        embeddings: (B, D) tensor of L2-normalised embeddings.
        labels:     (B,) tensor of integer class labels.
        margin:     float, the margin alpha.

    Returns:
        Scalar loss.
    """
    # Pairwise Euclidean distance matrix: (B, B)
    dists = torch.cdist(embeddings, embeddings, p=2)

    # Maks for positive and negative pair
    labels = labels.unsqueeze(0)
    pos_mask = (labels == labels.T).float()
    neg_mask = (labels != labels.T).float()

    # Remove self-pairs from positive mask
    pos_mask.fill_diagonal_(0)

    # For each point i, compute logsumexp over its negatives
    # Set non-negative entries to -inf so they don't contribute
    neg_exponents = margin - dists  # (B, B)
    neg_exponents = neg_exponents * neg_mask + (-1e9) * (1 - neg_mask)
    lse_per_row = torch.logsumexp(neg_exponents, dim=1)  # (B, )

    # For each positive pair (i, j): J_ij = lse_i + lse_j + D_ij
    # We build this for all pairs, then mask to positives
    # lse_per_row[i] + lse_per_row[j] approximates the nested max
    # But the paper sums inside one log, so we use:
    # log(exp(lse_i) + exp(lse_j)) + D_ij
    lse_i = lse_per_row.unsqueeze(1).expand_as(dists)
    lse_j = lse_per_row.unsqueeze(0).expand_as(dists)
    combined_lse = torch.logaddexp(lse_i, lse_j)

    J_ij = combined_lse + dists  # (B, B)

    # Squared hinge over positive pairs
    loss_mat = torch.clamp(J_ij, min=0).pow(2) * pos_mask

    num_pos = pos_mask.sum()
    if num_pos == 0:
        return torch.tensor(0.0, device=embeddings.device)

    return loss_mat.sum() / (2 * num_pos)

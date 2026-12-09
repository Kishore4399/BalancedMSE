"""Feature-level Batch-based Monte Carlo loss (BMC of Balanced MSE, Ren et al. 2022, in feature space)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class FeatureBMCLoss(nn.Module):
    """Feature-level BMC loss. aug_features [B, D] (student, AugMix-ed images, query), clean_features [B, D]
    (frozen teacher, clean images, detached); row i of both is the same image (positive = diagonal):
        L = -1/B sum_i log softmax_i(-|z_i^a - z_j^c|^2 / tau over j) = cross_entropy(logits, arange(B)).
    relative=True: tau is multiplied by the mean squared distance between the clean features of the batch."""

    def __init__(self, temperature=1.0, relative=False):
        super().__init__()
        assert temperature > 0
        self.temperature = temperature
        self.relative = relative

    def forward(self, aug_features, clean_features):
        clean_features = clean_features.detach()
        distances = torch.cdist(aug_features, clean_features, p=2).square()        # [B, B]
        tau = self.temperature
        if self.relative:
            with torch.no_grad():
                n = clean_features.size(0)
                d0 = torch.cdist(clean_features, clean_features, p=2).square()
                tau = tau * (d0.sum() / max(n * (n - 1), 1)).clamp_min(1e-12)   # mean over j != i
        logits = -distances / tau
        targets = torch.arange(aug_features.size(0), device=aug_features.device)
        return F.cross_entropy(logits, targets)

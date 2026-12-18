"""Feature-level Batch-based Monte Carlo loss (BMC of Balanced MSE, Ren et al. 2022, in feature space)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class FeatureBMCLoss(nn.Module):
    """Feature-level BMC loss. aug_features [B, D] (student, AugMix-ed images, query), clean_features [B, D]
    (frozen teacher, clean images, detached); row i of both is the same image (positive = diagonal):
        L = -1/B sum_i log softmax_i(-d(z_i^a, z_j^c) / tau over j) = cross_entropy(logits, arange(B)),
    d = squared Euclidean distance (dist='l2', default) or L1 distance (dist='l1').
    relative=True: tau is multiplied by the mean distance d between the clean features of the batch (j != i).
    learnable=True: tau (the multiplier when relative) is learned with the loss through log tau (an nn.Parameter
    initialised to log(temperature)): tau = exp(log_temperature) stays positive, and the gradient w.r.t. log tau
    scales as 1/tau instead of 1/tau^2 (multiplicative, well-conditioned updates, also with SGD)."""

    def __init__(self, temperature=1.0, relative=False, dist='l2', learnable=False):
        super().__init__()
        assert temperature > 0 and dist in ('l2', 'l1')
        self.learnable = learnable
        if learnable:
            self.log_temperature = nn.Parameter(torch.tensor(float(temperature)).log())
        else:
            self.temperature = temperature
        self.relative = relative
        self.dist = dist

    @property
    def tau(self):
        """Current temperature as a float (the multiplier of the mean teacher distance when relative)."""
        return self.log_temperature.exp().item() if self.learnable else self.temperature

    def distance(self, a, b):
        return torch.cdist(a, b, p=2).square() if self.dist == 'l2' else torch.cdist(a, b, p=1)

    def forward(self, aug_features, clean_features):
        clean_features = clean_features.detach()
        distances = self.distance(aug_features, clean_features)                    # [B, B]
        tau = self.log_temperature.exp() if self.learnable else self.temperature
        if self.relative:
            with torch.no_grad():   # scale only; the product stays outside so a learnable tau gets its gradient
                n = clean_features.size(0)
                d0 = self.distance(clean_features, clean_features)
                scale = (d0.sum() / max(n * (n - 1), 1)).clamp_min(1e-12)   # mean over j != i
            tau = tau * scale
        logits = -distances / tau
        targets = torch.arange(aug_features.size(0), device=aug_features.device)
        return F.cross_entropy(logits, targets)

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
    projection: optional (mean [D], components [D, K]); both feature sets are mapped to (z - mean) @ components
    before the distances (fixed PCA basis, gradients flow through the linear map).
    learnable=True: tau (the multiplier when relative) is an nn.Parameter initialised to temperature and trained
    with the loss (as noise_sigma of BMC); clamped to >= min_temperature in the forward."""

    def __init__(self, temperature=1.0, relative=False, dist='l2', projection=None, learnable=False,
                 min_temperature=1e-4):
        super().__init__()
        assert temperature > 0 and dist in ('l2', 'l1')
        self.learnable = learnable
        self.min_temperature = min_temperature
        if learnable:
            self.temperature = nn.Parameter(torch.tensor(float(temperature)))
        else:
            self.temperature = temperature
        self.relative = relative
        self.dist = dist
        if projection is not None:
            self.register_buffer('proj_mean', projection[0].float())
            self.register_buffer('proj_components', projection[1].float())
        else:
            self.proj_mean = self.proj_components = None

    @property
    def tau(self):
        """Current temperature as a float (the multiplier of the mean teacher distance when relative)."""
        return max(self.temperature.item(), self.min_temperature) if self.learnable else self.temperature

    def project(self, z):
        if self.proj_components is None:
            return z
        return (z - self.proj_mean.to(z.device)) @ self.proj_components.to(z.device)

    def distance(self, a, b):
        return torch.cdist(a, b, p=2).square() if self.dist == 'l2' else torch.cdist(a, b, p=1)

    def forward(self, aug_features, clean_features):
        clean_features = self.project(clean_features.detach())
        aug_features = self.project(aug_features)
        distances = self.distance(aug_features, clean_features)                    # [B, B]
        tau = self.temperature.clamp_min(self.min_temperature) if self.learnable else self.temperature
        if self.relative:
            with torch.no_grad():   # scale only; the product stays outside so a learnable tau gets its gradient
                n = clean_features.size(0)
                d0 = self.distance(clean_features, clean_features)
                scale = (d0.sum() / max(n * (n - 1), 1)).clamp_min(1e-12)   # mean over j != i
            tau = tau * scale
        logits = -distances / tau
        targets = torch.arange(aug_features.size(0), device=aug_features.device)
        return F.cross_entropy(logits, targets)

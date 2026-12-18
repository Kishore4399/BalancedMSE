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
    scales as 1/tau instead of 1/tau^2 (multiplicative, well-conditioned updates, also with SGD).
    head_lambda > 0 (needs head_weight, the frozen linear head [1, D] or [D]; squared L2 only): the squared distance
    is weighted per feature dimension by how much the head uses it,
        d = sum_k v_k (a_k - c_k)^2,   v_k = 1 + head_lambda * |w_k| / mean_k |w_k|,
    i.e. the squared L2 distance between sqrt(v) * a and sqrt(v) * c (head_lambda = 0: plain squared L2)."""

    def __init__(self, temperature=1.0, relative=False, dist='l2', learnable=False, head_weight=None, head_lambda=0.):
        super().__init__()
        assert temperature > 0 and dist in ('l2', 'l1') and head_lambda >= 0.
        assert head_lambda == 0. or (head_weight is not None and dist == 'l2'), \
            'head_lambda > 0 needs head_weight and the squared L2 distance'
        self.head_lambda = float(head_lambda)
        if head_lambda > 0:
            w = head_weight.detach().reshape(-1).abs().float()
            self.register_buffer('dim_scale', (1. + head_lambda * w / w.mean().clamp_min(1e-12)).sqrt())   # sqrt(v)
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
        if self.head_lambda > 0:   # per-dimension weights v: squared L2 between sqrt(v) * a and sqrt(v) * b
            a, b = a * self.dim_scale, b * self.dim_scale
        return torch.cdist(a, b, p=2).square() if self.dist == 'l2' else torch.cdist(a, b, p=1)

    @staticmethod
    def mean_off_diagonal(d0):
        n = d0.size(0)
        return (d0.sum() / max(n * (n - 1), 1)).clamp_min(1e-12)

    def forward(self, aug_features, clean_features):
        clean_features = clean_features.detach()
        distances = self.distance(aug_features, clean_features)                    # [B, B]
        tau = self.log_temperature.exp() if self.learnable else self.temperature
        if self.relative:
            with torch.no_grad():   # scale only; the product stays outside so a learnable tau gets its gradient
                scale = self.mean_off_diagonal(self.distance(clean_features, clean_features))   # mean over j != i
            tau = tau * scale
        logits = -distances / tau
        targets = torch.arange(aug_features.size(0), device=aug_features.device)
        return F.cross_entropy(logits, targets)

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
    head_alpha > 0 (needs head_weight, the frozen linear head [1, D] or [D]): the distance is mixed with the distance
    along the head direction w, i.e. between the predictions w.z of the two features (the bias cancels):
        d = (1 - alpha) d_feat / s_feat + alpha d_pred / s_pred,  d_pred = (w.a - w.c)^2 (l2) or |w.a - w.c| (l1),
    each term divided by its mean teacher distance of the batch (no gradient), so alpha weighs two terms of the same
    scale: alpha = 0 is the plain feature distance (not normalised, as before), alpha = 1 the prediction distance
    only. For l2 this is a Mahalanobis distance with metric (1 - alpha) I / s_feat + alpha w w^T / s_pred: the
    repulsion from the other images gets an extra component along w, which is the only direction that moves the
    prediction of the frozen head."""

    def __init__(self, temperature=1.0, relative=False, dist='l2', learnable=False, head_weight=None, head_alpha=0.):
        super().__init__()
        assert temperature > 0 and dist in ('l2', 'l1') and 0. <= head_alpha <= 1.
        assert head_alpha == 0. or head_weight is not None, 'head_alpha > 0 needs head_weight'
        self.head_alpha = float(head_alpha)
        if head_alpha > 0:
            self.register_buffer('head_weight', head_weight.detach().reshape(-1).clone().float())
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

    def feature_distance(self, a, b):
        return torch.cdist(a, b, p=2).square() if self.dist == 'l2' else torch.cdist(a, b, p=1)

    def prediction_distance(self, a, b):
        diff = (a @ self.head_weight)[:, None] - (b @ self.head_weight)[None, :]   # [Na, Nb]
        return diff.square() if self.dist == 'l2' else diff.abs()

    @staticmethod
    def mean_off_diagonal(d0):
        n = d0.size(0)
        return (d0.sum() / max(n * (n - 1), 1)).clamp_min(1e-12)

    def distance(self, a, b):
        """[Na, Nb] distances; with head_alpha > 0 the normalised mix of feature and prediction distance (the
        normalisers are the mean teacher distances of b, the clean features of the batch, without gradient)."""
        if self.head_alpha == 0.:
            return self.feature_distance(a, b)
        with torch.no_grad():
            s_feat = self.mean_off_diagonal(self.feature_distance(b, b))
            s_pred = self.mean_off_diagonal(self.prediction_distance(b, b))
        d = self.head_alpha * self.prediction_distance(a, b) / s_pred
        if self.head_alpha < 1.:
            d = d + (1. - self.head_alpha) * self.feature_distance(a, b) / s_feat
        return d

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

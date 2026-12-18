"""Feature-level BMC loss with label-centre targets: every student feature is pulled towards the pre-computed feature
centre of its own label (the mean frozen-teacher feature of the clean training images of that age), instead of the
teacher feature of the same image (fbmc_loss.FeatureBMCLoss)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class CenterBMCLoss(nn.Module):
    """aug_features [B, D] (student features), labels [B]; centers [K, D] the label centres of the K training ages
    (`ages` [K]); a label is mapped to the centre of the nearest training age (ties: the younger one).
    negatives='batch' (default, Balanced MSE's BMC with the centre c_y in place of the label y):
        L = -1/B sum_i log [ exp(-d(z_i, c_{y_i}) / tau) / sum_j exp(-d(z_i, c_{y_j}) / tau) ],  j over the batch,
        i.e. the denominator is sum_y n_y exp(-d(z_i, c_y) / tau) with n_y the label counts of the batch (training
        prior); columns of images with the same age are identical (kept, as in BMC).
    negatives='all': the denominator runs over the K centres once each (uniform prior; a distance-based classifier
        over the ages), L = cross_entropy(-d(z, centers) / tau, index of c_{y_i}).
    d = squared Euclidean (dist='l2') or L1 (dist='l1'). relative=True: tau is multiplied by the mean distance between
    centres of different ages (those of the batch for 'batch', all K centres for 'all'). learnable=True: log tau is an
    nn.Parameter (as fbmc_loss.FeatureBMCLoss)."""

    def __init__(self, ages, centers, temperature=0.1, relative=False, dist='l2', learnable=False,
                 negatives='batch'):
        super().__init__()
        assert temperature > 0 and dist in ('l2', 'l1') and negatives in ('batch', 'all')
        self.register_buffer('ages', ages.detach().float().reshape(-1).clone())
        self.register_buffer('centers', centers.detach().float().clone())
        self.relative, self.dist, self.negatives, self.learnable = relative, dist, negatives, learnable
        if learnable:
            self.log_temperature = nn.Parameter(torch.tensor(float(temperature)).log())
        else:
            self.temperature = temperature

    @property
    def tau(self):
        return self.log_temperature.exp().item() if self.learnable else self.temperature

    def distance(self, a, b):
        return torch.cdist(a, b, p=2).square() if self.dist == 'l2' else torch.cdist(a, b, p=1)

    def center_index(self, labels):
        """Index of the centre of every label: nearest training age (argmin takes the first = younger on ties)."""
        return (labels.float().round().view(-1, 1) - self.ages.view(1, -1)).abs().argmin(1)

    def lookup(self, labels):
        return self.centers[self.center_index(labels)]

    @staticmethod
    def mean_distance(d0, different):
        """Mean of d0 over the pairs marked in `different` (centres of different ages); 1 if there is none."""
        return d0[different].mean().clamp_min(1e-12) if different.any() else d0.new_tensor(1.)

    def forward(self, aug_features, labels):
        idx = self.center_index(labels.view(-1).to(self.ages.device))
        if self.negatives == 'batch':
            targets = self.centers[idx]                                     # [B, D], duplicates for equal ages
            distances = self.distance(aug_features, targets)                # [B, B]
            target_cols = torch.arange(aug_features.size(0), device=aug_features.device)
            pool, pool_idx = targets, idx
        else:
            distances = self.distance(aug_features, self.centers)           # [B, K]
            target_cols = idx
            pool, pool_idx = self.centers, torch.arange(len(self.centers), device=self.centers.device)
        tau = self.log_temperature.exp() if self.learnable else self.temperature
        if self.relative:
            with torch.no_grad():   # scale only (no gradient); the product stays outside for a learnable tau
                scale = self.mean_distance(self.distance(pool, pool), pool_idx.view(-1, 1) != pool_idx.view(1, -1))
            tau = tau * scale
        return F.cross_entropy(-distances / tau, target_cols)

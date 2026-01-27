"""Ingredient-only multi-label classification model."""
import os
import torch
import torch.nn as nn
import torchvision.models as models
import numpy as np
import config


class SimpleHead(nn.Module):
    """Simple linear head that maps feature vectors to logits.
    Can be used with or without hidden layer.
    """
    def __init__(self, in_features, out_features, hidden=None, dropout=0.0):
        super().__init__()
        if hidden is None:
            # Direct linear mapping
            self.net = nn.Linear(in_features, out_features)
        else:
            # Hidden layer with ReLU and optional dropout
            layers = [
                nn.Linear(in_features, hidden),
                nn.ReLU(inplace=True)
            ]
            if dropout and dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            layers.append(nn.Linear(hidden, out_features))
            self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class FoodClassificationModel(nn.Module):
    """Backbone + ingredient head (no class head)."""

    def __init__(self, backbone='resnet50', pretrained=True, freeze_backbone=False):
        super().__init__()

        if backbone == 'resnet50':
            self.backbone = models.resnet50(pretrained=pretrained)
            num_features = self.backbone.fc.in_features
            self.backbone = nn.Sequential(*list(self.backbone.children())[:-1])
        elif backbone == 'resnet101':
            self.backbone = models.resnet101(pretrained=pretrained)
            num_features = self.backbone.fc.in_features
            self.backbone = nn.Sequential(*list(self.backbone.children())[:-1])
        elif backbone == 'efficientnet_b0':
            self.backbone = models.efficientnet_b0(pretrained=pretrained)
            num_features = self.backbone.classifier[1].in_features
            self.backbone.classifier = nn.Identity()
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")

        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

        self.ingredient_head = SimpleHead(
            in_features=num_features,
            out_features=config.NUM_INGREDIENTS,
            hidden=1024,
            dropout=config.DROPOUT_RATE
        )

    def forward(self, x, return_features=False):
        features = self.backbone(x)
        features = features.view(features.size(0), -1)

        if return_features:
            return features

        ingredient_output = self.ingredient_head(features)
        return ingredient_output


class CombinedLoss(nn.Module):
    """Ingredient loss wrapper supporting BCE or Focal BCE."""

    def __init__(self, ingredient_weight=1.0, pos_weight=None, focal_alpha=None, focal_gamma=None):
        super().__init__()
        self.ingredient_weight = ingredient_weight

        loss_type = getattr(config, 'LOSS_TYPE', 'bce')
        if loss_type == 'focal':
            self.ingredient_criterion = FocalBCELoss(alpha=focal_alpha, gamma=focal_gamma)
        else:
            self.ingredient_criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    def forward(self, ingredient_output, ingredient_target):
        ingredient_loss = self.ingredient_criterion(ingredient_output, ingredient_target)
        return ingredient_loss, ingredient_loss, ingredient_loss


class FocalBCELoss(nn.Module):
    """Focal loss for multi-label with logits.

    Args:
        alpha: float or Tensor (C,) weighting factor for positives. If None, no alpha applied.
        gamma: focusing parameter (>=0). Typical values: 1-2.
    """
    def __init__(self, alpha=None, gamma=2.0):
        super().__init__()
        self.gamma = gamma
        self.register_buffer('alpha', torch.tensor(0.0))
        self._alpha_is_scalar = True
        if alpha is not None:
            if isinstance(alpha, torch.Tensor):
                self.register_buffer('alpha', alpha.float())
                self._alpha_is_scalar = False
            else:
                self.alpha = torch.tensor(float(alpha))
                self._alpha_is_scalar = True

    def forward(self, logits, targets):
        # logits, targets: (N, C)
        bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        probs = torch.sigmoid(logits)
        
        # Focal modulation: (1 - p_t)^gamma
        # p_t is prob of ground truth class
        pt = targets * probs + (1 - targets) * (1 - probs)
        focal_weight = (1 - pt) ** self.gamma
        
        loss = focal_weight * bce
        
        # Alpha weighting
        if self.alpha is not None and not torch.allclose(self.alpha, torch.tensor(0.0)):
            if self._alpha_is_scalar:
                alpha_t = targets * self.alpha + (1 - targets) * (1 - self.alpha)
            else:
                # alpha: (C,) -> broadcast to (1, C)
                alpha_factor = self.alpha.unsqueeze(0)
                alpha_t = targets * alpha_factor + (1 - targets) * (1 - alpha_factor)
            loss = alpha_t * loss
        
        return loss.mean()


def compute_pos_weight():
    """Compute pos_weight directly from processed ingredient label matrix."""
    labels_path = config.PROCESSED_LABELS if os.path.exists(config.PROCESSED_LABELS) else config.PROCESSED_LABELS_FULL
    labels = torch.tensor(np.load(labels_path), dtype=torch.float32)
    pos_counts = labels.sum(dim=0)
    neg_counts = labels.shape[0] - pos_counts
    pos_weight = neg_counts / (pos_counts + 1e-6)
    pos_weight = torch.sqrt(pos_weight)
    pos_weight = torch.clamp(pos_weight, min=1.0, max=20.0)

    # Down-weight the most frequent classes (e.g., water/salt/butter)
    k = getattr(config, 'DOWNWEIGHT_TOP_K', 0)
    factor = getattr(config, 'DOWNWEIGHT_FACTOR', 1.0)
    if k > 0 and factor < 1.0:
        # most frequent => highest pos_counts
        topk = torch.topk(pos_counts, k=k, largest=True).indices
        pos_weight[topk] = pos_weight[topk] * factor
    
    return pos_weight


def compute_class_alpha():
    """Compute per-class alpha for focal loss based on inverse frequency.

    Returns tensor of shape (C,) normalized to [0.1, 0.9].
    """
    labels_path = config.PROCESSED_LABELS if os.path.exists(config.PROCESSED_LABELS) else config.PROCESSED_LABELS_FULL
    arr = np.load(labels_path, mmap_mode='r')
    pos_counts = arr.sum(axis=0)
    inv_freq = 1.0 / (pos_counts + 1e-6)
    inv_freq = inv_freq / inv_freq.max()  # normalize
    alpha = 0.1 + 0.8 * inv_freq  # map to [0.1, 0.9]
    return torch.tensor(alpha, dtype=torch.float32)


def get_model(backbone='resnet50', pretrained=True, freeze_backbone=False, device='cuda'):
    """Create and initialize ingredient-only model."""
    model = FoodClassificationModel(
        backbone=backbone,
        pretrained=pretrained,
        freeze_backbone=freeze_backbone
    )
    model = model.to(device)
    return model

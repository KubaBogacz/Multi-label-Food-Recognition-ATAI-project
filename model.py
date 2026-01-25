"""Multi-label food classification model"""
import torch
import torch.nn as nn
import torchvision.models as models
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
    """Multi-task model for food class and ingredient prediction.
    Currently uses ResNet50 backbone with separate heads for classification and ingredient prediction.
    TODO: add xception model
    """
    
    def __init__(self, backbone='resnet50', pretrained=True, freeze_backbone=False):
        super(FoodClassificationModel, self).__init__()
        
        # Load pretrained backbone
        if backbone == 'resnet50':
            self.backbone = models.resnet50(pretrained=pretrained)
            num_features = self.backbone.fc.in_features
            # Remove the final classification layer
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
        
        self.num_features = num_features
        self.freeze_backbone = freeze_backbone
        
        # Freeze backbone if requested (for efficient training)
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
        
        # Food class classification head (using SimpleHead)
        self.class_head = SimpleHead(
            in_features=num_features,
            out_features=config.NUM_CLASSES,
            hidden=512,
            dropout=config.DROPOUT_RATE
        )
        
        # Multi-label ingredient classification head (using SimpleHead)
        # Note: Returns logits, sigmoid applied in loss function for numerical stability
        # Experiment 5: Conditional: Uses backbone features + class probabilities
        self.ingredient_head = SimpleHead(
            in_features=num_features + config.NUM_CLASSES,
            out_features=config.NUM_INGREDIENTS,
            hidden=1024,
            dropout=config.DROPOUT_RATE
        )
    
    def forward(self, x, return_features=False):
        # Extract features
        features = self.backbone(x)
        features = features.view(features.size(0), -1)
        
        if return_features:
            return features
        
        # Classification outputs (both return logits)
        class_output = self.class_head(features)
        
        # Conditional Ingredient Head: Concatenate features with class probabilities
        # Detach class_output to prevent gradients flowing back from ingredient loss to class head? 
        # Actually, letting them flow might help Class Head learn features useful for ingredients too.
        # But usually, providing the prediction is enough. Let's keep gradients for now as it's a shared backbone anyway.
        class_probs = torch.softmax(class_output, dim=1)
        combined_features = torch.cat([features, class_probs], dim=1)
        
        ingredient_output = self.ingredient_head(combined_features)
        
        return class_output, ingredient_output
    
    def extract_features(self, x):
        """Extract feature vectors without classification heads"""
        with torch.no_grad():
            features = self.backbone(x)
            features = features.view(features.size(0), -1)
        return features


class CombinedLoss(nn.Module):
    """Combined loss for multi-task learning with optional pos_weight for ingredient imbalance"""
    
    def __init__(self, class_weight=1.0, ingredient_weight=1.0, pos_weight=None, label_smoothing=0.0):
        super(CombinedLoss, self).__init__()
        self.class_weight = class_weight
        self.ingredient_weight = ingredient_weight
        
        # Cross-entropy for single-label class classification
        self.class_criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        
        # Binary cross-entropy with logits for multi-label ingredient classification
        # Using BCEWithLogitsLoss for numerical stability (combines sigmoid + BCE)
        self.ingredient_criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    
    def forward(self, class_output, ingredient_output, class_target, ingredient_target):
        class_loss = self.class_criterion(class_output, class_target)
        ingredient_loss = self.ingredient_criterion(ingredient_output, ingredient_target)
        
        total_loss = (self.class_weight * class_loss + 
                     self.ingredient_weight * ingredient_loss)
        
        return total_loss, class_loss, ingredient_loss


def compute_pos_weight():
    """Compute pos_weight for BCEWithLogitsLoss from metadata.
    
    Reads ingredient labels directly from class_ingredient_v2.txt instead of
    loading 118K images. This avoids the 20-minute hang issue.
    
    Returns:
        torch.Tensor: pos_weight tensor of shape [NUM_INGREDIENTS]
    """
    import config
    
    ingredient_counts = torch.zeros(config.NUM_INGREDIENTS)
    num_classes = 0
    
    # Read ingredient labels directly from metadata
    with open(config.CLASS_INGREDIENT, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) > 1:
                num_classes += 1
                ingredients = torch.tensor([int(x) for x in parts[1:]], dtype=torch.float32)
                if len(ingredients) == config.NUM_INGREDIENTS:
                    ingredient_counts += ingredients
    
    # Calculate pos_weight: higher for rare ingredients
    pos_counts = ingredient_counts
    neg_counts = num_classes - pos_counts
    pos_weight = neg_counts / (pos_counts + 1e-6)
    
    # Soften the weight to prevent aggressive over-prediction (dampens the rarity effect)
    pos_weight = torch.sqrt(pos_weight)
    pos_weight = torch.clamp(pos_weight, min=1.0, max=20.0)
    
    return pos_weight


def get_model(backbone='resnet50', pretrained=True, freeze_backbone=False, device='cuda'):
    """Create and initialize the model"""
    model = FoodClassificationModel(
        backbone=backbone, 
        pretrained=pretrained,
        freeze_backbone=freeze_backbone
    )
    model = model.to(device)
    return model

"""
Model architectures: ResNet-18 for vision tasks, MLP for MNIST.
Both support return_features=True for accessing penultimate layer representations.
"""

import torch
import torch.nn as nn
import torchvision.models as models


class ResNet18Features(nn.Module):
    """
    ResNet-18 with feature extraction.
    
    Args:
        num_classes: Number of output classes
        pretrained: Whether to use ImageNet pretrained weights
    """
    
    def __init__(self, num_classes: int = 2, pretrained: bool = False):
        super().__init__()
        
        # Load ResNet-18
        base = models.resnet18(weights=None)
        
        # Feature extractor (all layers except final classification layer)
        self.features = nn.Sequential(*list(base.children())[:-1])
        
        # Penultimate layer dimension
        self.feat_dim = 512
        
        # Classification head
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x: torch.Tensor, return_features: bool = False):
        """
        Forward pass.
        
        Args:
            x: Input tensor (batch_size, 3, 32, 32)
            return_features: If True, return (logits, features); else just logits
        
        Returns:
            logits: Classification logits (batch_size, num_classes)
            features: Penultimate layer activations if return_features=True
        """
        # Extract features: (batch_size, 512, 1, 1) -> (batch_size, 512)
        h = self.features(x).view(x.size(0), -1)
        
        # Classification
        out = self.fc(h)
        
        if return_features:
            return out, h
        else:
            return out


class MLP(nn.Module):
    """
    3-layer MLP for Permuted MNIST.
    Architecture: 784 -> 400 -> 400 -> num_classes
    
    Args:
        num_classes: Number of output classes (10 for MNIST)
    """
    
    def __init__(self, num_classes: int = 10):
        super().__init__()
        
        # Penultimate layer dimension
        self.feat_dim = 400
        
        self.net = nn.Sequential(
            nn.Linear(784, 400),
            nn.ReLU(),
            nn.Linear(400, 400),
            nn.ReLU(),
            nn.Linear(400, num_classes)
        )

    def forward(self, x: torch.Tensor, return_features: bool = False):
        """
        Forward pass.
        
        Args:
            x: Input tensor (batch_size, 1, 28, 28)
            return_features: If True, return (logits, features); else just logits
        
        Returns:
            logits: Classification logits (batch_size, num_classes)
            features: Penultimate layer activations if return_features=True
        """
        # Flatten
        x = x.view(x.size(0), -1)
        
        # Extract features from penultimate layer (before final linear)
        h = self.net[:-1](x)
        
        # Classification
        out = self.net[-1](h)
        
        if return_features:
            return out, h
        else:
            return out

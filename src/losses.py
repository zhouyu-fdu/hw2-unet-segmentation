import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """
    Multi-class Dice Loss for semantic segmentation.

    Args:
        num_classes: number of semantic classes.
        ignore_index: pixels with this label will be ignored.
        smooth: smoothing term to avoid division by zero.

    Input:
        logits: [B, C, H, W]
        targets: [B, H, W]

    Output:
        dice loss scalar.
    """

    def __init__(
        self,
        num_classes: int = 8,
        ignore_index: int = 255,
        smooth: float = 1e-6,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        assert logits.ndim == 4, "logits should have shape [B, C, H, W]"
        assert targets.ndim == 3, "targets should have shape [B, H, W]"

        probs = F.softmax(logits, dim=1)

        valid_mask = targets != self.ignore_index

        targets_safe = targets.clone()
        targets_safe[~valid_mask] = 0

        targets_one_hot = F.one_hot(
            targets_safe,
            num_classes=self.num_classes,
        ).permute(0, 3, 1, 2).float()

        valid_mask = valid_mask.unsqueeze(1).float()

        probs = probs * valid_mask
        targets_one_hot = targets_one_hot * valid_mask

        dims = (0, 2, 3)

        intersection = torch.sum(probs * targets_one_hot, dim=dims)
        cardinality = torch.sum(probs + targets_one_hot, dim=dims)

        dice_score = (2.0 * intersection + self.smooth) / (
            cardinality + self.smooth
        )

        dice_loss = 1.0 - dice_score.mean()

        return dice_loss


class CombinedLoss(nn.Module):
    def __init__(
        self,
        num_classes: int = 8,
        ignore_index: int = 255,
        ce_weight: float = 1.0,
        dice_weight: float = 1.0,
    ):
        super().__init__()
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight

        self.ce_loss = nn.CrossEntropyLoss(ignore_index=ignore_index)
        self.dice_loss = DiceLoss(
            num_classes=num_classes,
            ignore_index=ignore_index,
        )

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = self.ce_loss(logits, targets)
        dice = self.dice_loss(logits, targets)

        return self.ce_weight * ce + self.dice_weight * dice


def build_loss(
    loss_name: str,
    num_classes: int = 8,
    ignore_index: int = 255,
):
    """
    Build loss function by name.

    Supported:
        ce
        dice
        ce_dice
    """

    loss_name = loss_name.lower()

    if loss_name == "ce":
        return nn.CrossEntropyLoss(ignore_index=ignore_index)

    if loss_name == "dice":
        return DiceLoss(
            num_classes=num_classes,
            ignore_index=ignore_index,
        )

    if loss_name in ["ce_dice", "combined"]:
        return CombinedLoss(
            num_classes=num_classes,
            ignore_index=ignore_index,
        )

    raise ValueError(f"Unsupported loss_name: {loss_name}")
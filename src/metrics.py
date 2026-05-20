import torch


@torch.no_grad()
def pixel_accuracy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int = 255,
) -> float:
    """
    Compute pixel accuracy.

    Args:
        logits: [B, C, H, W]
        targets: [B, H, W]

    Returns:
        pixel accuracy as a float.
    """

    preds = torch.argmax(logits, dim=1)

    valid_mask = targets != ignore_index

    if valid_mask.sum() == 0:
        return 0.0

    correct = (preds[valid_mask] == targets[valid_mask]).sum()
    total = valid_mask.sum()

    return (correct.float() / total.float()).item()


@torch.no_grad()
def mean_iou(
    logits: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int = 8,
    ignore_index: int = 255,
) -> float:
    """
    Compute mean Intersection over Union.

    Args:
        logits: [B, C, H, W]
        targets: [B, H, W]

    Returns:
        mIoU as a float.
    """

    preds = torch.argmax(logits, dim=1)

    valid_mask = targets != ignore_index

    preds = preds[valid_mask]
    targets = targets[valid_mask]

    if targets.numel() == 0:
        return 0.0

    # Confusion matrix using bincount.
    # index = target * num_classes + pred
    indices = targets * num_classes + preds

    confusion_matrix = torch.bincount(
        indices,
        minlength=num_classes * num_classes,
    ).reshape(num_classes, num_classes).float()

    intersection = torch.diag(confusion_matrix)

    ground_truth_area = confusion_matrix.sum(dim=1)
    predicted_area = confusion_matrix.sum(dim=0)

    union = ground_truth_area + predicted_area - intersection

    valid_classes = union > 0

    if valid_classes.sum() == 0:
        return 0.0

    iou = intersection[valid_classes] / union[valid_classes]

    return iou.mean().item()


class SegmentationMeter:
    """
    Accumulate confusion matrix across batches,
    then compute pixel accuracy and mIoU.
    """

    def __init__(
        self,
        num_classes: int = 8,
        ignore_index: int = 255,
        device: str = "cpu",
    ):
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.device = device
        self.reset()

    def reset(self):
        self.confusion_matrix = torch.zeros(
            self.num_classes,
            self.num_classes,
            dtype=torch.float64,
            device=self.device,
        )

    @torch.no_grad()
    def update(self, logits: torch.Tensor, targets: torch.Tensor):
        preds = torch.argmax(logits, dim=1)

        valid_mask = targets != self.ignore_index

        preds = preds[valid_mask]
        targets = targets[valid_mask]

        if targets.numel() == 0:
            return

        indices = targets * self.num_classes + preds

        cm = torch.bincount(
            indices,
            minlength=self.num_classes * self.num_classes,
        ).reshape(self.num_classes, self.num_classes).double()

        self.confusion_matrix += cm.to(self.device)

    def compute_pixel_accuracy(self) -> float:
        correct = torch.diag(self.confusion_matrix).sum()
        total = self.confusion_matrix.sum()

        if total == 0:
            return 0.0

        return (correct / total).item()

    def compute_miou(self) -> float:
        intersection = torch.diag(self.confusion_matrix)

        ground_truth_area = self.confusion_matrix.sum(dim=1)
        predicted_area = self.confusion_matrix.sum(dim=0)

        union = ground_truth_area + predicted_area - intersection

        valid_classes = union > 0

        if valid_classes.sum() == 0:
            return 0.0

        iou = intersection[valid_classes] / union[valid_classes]

        return iou.mean().item()

    def compute(self):
        return {
            "pixel_acc": self.compute_pixel_accuracy(),
            "miou": self.compute_miou(),
        }
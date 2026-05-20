import argparse
import csv
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.optim import AdamW
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import build_dataloaders
from src.model import UNet
from src.losses import build_loss
from src.metrics import SegmentationMeter


def set_seed(seed: int = 623):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Improve reproducibility
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_one_epoch(
    model,
    train_loader,
    criterion,
    optimizer,
    device,
    epoch,
):
    model.train()

    total_loss = 0.0
    total_samples = 0

    progress_bar = tqdm(
        train_loader,
        desc=f"Train Epoch {epoch}",
        ncols=100,
    )

    for images, masks in progress_bar:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, masks)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        batch_size = images.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

        avg_loss = total_loss / total_samples
        progress_bar.set_postfix({"loss": f"{avg_loss:.4f}"})

    return total_loss / total_samples


@torch.no_grad()
def validate(
    model,
    val_loader,
    criterion,
    device,
    num_classes=8,
    ignore_index=255,
    epoch=0,
):
    model.eval()

    total_loss = 0.0
    total_samples = 0

    meter = SegmentationMeter(
        num_classes=num_classes,
        ignore_index=ignore_index,
        device=device,
    )

    progress_bar = tqdm(
        val_loader,
        desc=f"Val Epoch {epoch}",
        ncols=100,
    )

    for images, masks in progress_bar:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, masks)

        batch_size = images.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

        meter.update(logits, masks)
        metrics = meter.compute()

        progress_bar.set_postfix(
            {
                "loss": f"{total_loss / total_samples:.4f}",
                "mIoU": f"{metrics['miou']:.4f}",
            }
        )

    avg_loss = total_loss / total_samples
    metrics = meter.compute()

    return {
        "val_loss": avg_loss,
        "val_pixel_acc": metrics["pixel_acc"],
        "val_miou": metrics["miou"],
    }


def save_checkpoint(
    save_path,
    model,
    optimizer,
    scheduler,
    epoch,
    args,
    best_miou,
):
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "best_miou": best_miou,
        "args": vars(args),
    }

    if scheduler is not None:
        checkpoint["scheduler_state_dict"] = scheduler.state_dict()

    torch.save(checkpoint, save_path)


def init_wandb(args):
    if not args.use_wandb:
        return None

    try:
        import wandb
    except ImportError:
        print("wandb is not installed. Disable wandb logging.")
        return None

    run = wandb.init(
        project=args.wandb_project,
        name=args.run_name,
        config=vars(args),
    )

    return run


def main():
    parser = argparse.ArgumentParser()

    # Data
    parser.add_argument(
        "--data_root",
        type=str,
        default=str(PROJECT_ROOT / "data" / "iccv09Data"),
    )
    parser.add_argument("--image_height", type=int, default=240)
    parser.add_argument("--image_width", type=int, default=320)
    parser.add_argument("--train_ratio", type=float, default=0.8)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=4)

    # Model
    parser.add_argument("--num_classes", type=int, default=8)
    parser.add_argument("--base_channels", type=int, default=32)

    # Training
    parser.add_argument(
        "--loss",
        type=str,
        default="ce",
        choices=["ce", "dice", "ce_dice"],
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--min_lr", type=float, default=1e-5)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=623)
    parser.add_argument("--ignore_index", type=int, default=255)

    # Scheduler
    parser.add_argument(
        "--scheduler",
        type=str,
        default="cosine",
        choices=["none", "cosine"],
    )

    # Output
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(PROJECT_ROOT / "outputs"),
    )
    parser.add_argument("--run_name", type=str, default=None)

    # Wandb
    parser.add_argument("--use_wandb", action="store_true")
    parser.add_argument(
        "--wandb_project",
        type=str,
        default="hw2-unet-stanford-background",
    )

    args = parser.parse_args()

    set_seed(args.seed)

    if args.run_name is None:
        args.run_name = (
            f"unet_{args.loss}_"
            f"{args.image_height}x{args.image_width}_"
            f"train{int(args.train_ratio * 100)}_"
            f"{args.scheduler}"
        )

    output_dir = Path(args.output_dir) / args.run_name
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / "metrics.csv"
    best_ckpt_path = output_dir / "best_model.pt"
    last_ckpt_path = output_dir / "last_model.pt"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 80)
    print("Training configuration")
    print("=" * 80)
    print("device:", device)
    print("data_root:", args.data_root)
    print("run_name:", args.run_name)
    print("loss:", args.loss)
    print("epochs:", args.epochs)
    print("input size:", f"{args.image_height} x {args.image_width}")
    print("train_ratio:", args.train_ratio)
    print("batch_size:", args.batch_size)
    print("learning_rate:", args.lr)
    print("min_lr:", args.min_lr)
    print("scheduler:", args.scheduler)
    print("seed:", args.seed)
    print("output_dir:", output_dir)
    print("=" * 80)

    train_loader, val_loader = build_dataloaders(
        root=args.data_root,
        image_size=(args.image_height, args.image_width),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
        train_ratio=args.train_ratio,
    )

    model = UNet(
        in_channels=3,
        num_classes=args.num_classes,
        base_channels=args.base_channels,
    ).to(device)

    criterion = build_loss(
        loss_name=args.loss,
        num_classes=args.num_classes,
        ignore_index=args.ignore_index,
    ).to(device)

    optimizer = AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    if args.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=args.epochs,
            eta_min=args.min_lr,
        )
    else:
        scheduler = None

    wandb_run = init_wandb(args)

    best_miou = -1.0

    fieldnames = [
        "epoch",
        "train_loss",
        "val_loss",
        "val_pixel_acc",
        "val_miou",
        "lr",
    ]

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

    for epoch in range(1, args.epochs + 1):
        current_lr = optimizer.param_groups[0]["lr"]

        train_loss = train_one_epoch(
            model=model,
            train_loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            epoch=epoch,
        )

        val_metrics = validate(
            model=model,
            val_loader=val_loader,
            criterion=criterion,
            device=device,
            num_classes=args.num_classes,
            ignore_index=args.ignore_index,
            epoch=epoch,
        )

        val_loss = val_metrics["val_loss"]
        val_pixel_acc = val_metrics["val_pixel_acc"]
        val_miou = val_metrics["val_miou"]

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_pixel_acc": val_pixel_acc,
            "val_miou": val_miou,
            "lr": current_lr,
        }

        with open(csv_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writerow(row)

        if wandb_run is not None:
            import wandb

            wandb.log(
                {
                    "epoch": epoch,
                    "train/loss": train_loss,
                    "val/loss": val_loss,
                    "val/pixel_acc": val_pixel_acc,
                    "val/mIoU": val_miou,
                    "lr": current_lr,
                },
                step=epoch,
            )

        print(
            f"[Epoch {epoch:03d}/{args.epochs}] "
            f"train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | "
            f"val_pixel_acc={val_pixel_acc:.4f} | "
            f"val_mIoU={val_miou:.4f} | "
            f"lr={current_lr:.6f}"
        )

        if val_miou > best_miou:
            best_miou = val_miou

            save_checkpoint(
                save_path=best_ckpt_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                args=args,
                best_miou=best_miou,
            )

            print(f"New best mIoU: {best_miou:.4f}. Saved to {best_ckpt_path}")

        save_checkpoint(
            save_path=last_ckpt_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            args=args,
            best_miou=best_miou,
        )

        if scheduler is not None:
            scheduler.step()

    if wandb_run is not None:
        wandb_run.finish()

    print("=" * 80)
    print("Training finished.")
    print("Best validation mIoU:", best_miou)
    print("Best checkpoint:", best_ckpt_path)
    print("Last checkpoint:", last_ckpt_path)
    print("Metrics CSV:", csv_path)
    print("=" * 80)


if __name__ == "__main__":
    main()
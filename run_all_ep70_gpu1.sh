set -e

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate hw2-unet

cd ~/projects/hw2_unet_segmentation
mkdir -p logs

echo "=================================================="
echo "Start all experiments on GPU 0"
echo "Time: $(date)"
echo "Project dir: $(pwd)"
echo "=================================================="

echo ">>> Running CE Loss on GPU 0..."

CUDA_VISIBLE_DEVICES=0 python scripts/train.py \
  --loss ce \
  --epochs 70 \
  --image_height 240 \
  --image_width 320 \
  --train_ratio 0.8 \
  --batch_size 8 \
  --lr 1e-3 \
  --min_lr 1e-5 \
  --scheduler cosine \
  --seed 623 \
  --run_name unet_ce_240x320_80train_cosine_ep70 \
  --use_wandb \
  > logs/unet_ce_240x320_80train_cosine_ep70.log 2>&1

echo ">>> CE Loss finished at $(date)"
echo ">>> Running Dice Loss on GPU 0..."

CUDA_VISIBLE_DEVICES=0 python scripts/train.py \
  --loss dice \
  --epochs 70 \
  --image_height 240 \
  --image_width 320 \
  --train_ratio 0.8 \
  --batch_size 8 \
  --lr 1e-3 \
  --min_lr 1e-5 \
  --scheduler cosine \
  --seed 623 \
  --run_name unet_dice_240x320_80train_cosine_ep70 \
  --use_wandb \
  > logs/unet_dice_240x320_80train_cosine_ep70.log 2>&1

echo ">>> Dice Loss finished at $(date)"
echo ">>> Running CE + Dice Loss on GPU 0..."

CUDA_VISIBLE_DEVICES=0 python scripts/train.py \
  --loss ce_dice \
  --epochs 70 \
  --image_height 240 \
  --image_width 320 \
  --train_ratio 0.8 \
  --batch_size 8 \
  --lr 1e-3 \
  --min_lr 1e-5 \
  --scheduler cosine \
  --seed 623 \
  --run_name unet_ce_dice_240x320_80train_cosine_ep70 \
  --use_wandb \
  > logs/unet_ce_dice_240x320_80train_cosine_ep70.log 2>&1

echo ">>> CE + Dice Loss finished at $(date)"

echo "=================================================="
echo "All experiments finished."
echo "Time: $(date)"
echo "=================================================="


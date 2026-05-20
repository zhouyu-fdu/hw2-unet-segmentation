# HW2 Task 3: U-Net Semantic Segmentation on Stanford Background Dataset

This repository contains the implementation for **Task 3: Building U-Net from Scratch and Loss Function Engineering for Semantic Segmentation**.

The project trains a U-Net model from scratch on the **Stanford Background Dataset** and compares three loss function settings:

- Cross-Entropy Loss
- Dice Loss
- Cross-Entropy Loss + Dice Loss

The main evaluation metric is validation **mIoU**.

---

## 1. Project Structure

```text
hw2_unet_segmentation/
├── src/
│   ├── dataset.py          # Stanford Background Dataset and DataLoader
│   ├── model.py            # U-Net implementation from scratch
│   ├── losses.py           # CE Loss, Dice Loss, CE+Dice Loss
│   └── metrics.py          # Pixel Accuracy and mIoU
├── scripts/
│   ├── train.py            # Training and validation script
├── run_all_ep70_gpu1.sh    # Run three loss experiments sequentially on GPU 1
├── environment.yml
├── README.md
└── .gitignore
```

The following folders and files are not included in this repository:

```text
data/
outputs/
logs/
wandb/
*.pt
```

---

## 2. Environment Setup

Create the conda environment:

```bash
conda env create -f environment.yml
conda activate hw2-unet
```


---

## 3. Dataset Preparation

This project uses the **Stanford Background Dataset**.

The expected dataset directory is:

```text
data/iccv09Data/
├── images/
│   ├── *.jpg
│   └── ...
└── labels/
    ├── *.regions.txt
    ├── *.surfaces.txt
    ├── *.layers.txt
    └── ...
```

Only the semantic segmentation labels are used:

```text
labels/*.regions.txt
```


---

## 4. Model

The model is a U-Net implemented from scratch.

Main structure:

- Encoder with downsampling
- Bottleneck
- Decoder with upsampling
- Skip connections between encoder and decoder
- Final 1×1 convolution for pixel-wise classification

Model configuration:

```text
Input channels: 3
Number of classes: 8
Base channels: 32
Trainable parameters: about 7.76M
```

Input and output shapes:

```text
Input:  [B, 3, 240, 320]
Output: [B, 8, 240, 320]
```

No pretrained weights are used.

---

## 5. Loss Functions

Three loss settings are compared.

### 5.1 Cross-Entropy Loss

Cross-Entropy Loss treats each valid pixel as a multi-class classification sample. It provides stable pixel-wise supervision.

### 5.2 Dice Loss

Dice Loss measures the overlap between the predicted region and the ground-truth region. It is more sensitive to region-level overlap and can be helpful when class imbalance is severe.

### 5.3 CE + Dice Loss

The combined loss is:

```text
Loss = Cross-Entropy Loss + Dice Loss
```

It combines stable pixel-wise classification supervision from CE Loss and region-overlap optimization from Dice Loss.


---

## 6. Training Configuration

The final training configuration is:

| Item | Setting |
|---|---|
| Dataset | Stanford Background Dataset |
| Input size | 240 × 320 |
| Split | Train / Val = 80% / 20% |
| Seed | 623 |
| Model | U-Net from scratch |
| Base channels | 32 |
| Batch size | 8 |
| Optimizer | AdamW |
| Initial learning rate | 1e-3 |
| Minimum learning rate | 1e-5 |
| Scheduler | CosineAnnealingLR |
| Weight decay | 1e-4 |
| Epochs | 70 |
| Metrics | Pixel Accuracy, mIoU |

---


## 7. Run All Experiments

The repository provides a shell script to run the three loss-function experiments sequentially on GPU 1:

```bash
bash run_all_ep70_gpu1.sh
```

Or:

```bash
chmod +x run_all_ep70_gpu1.sh
./run_all_ep70_gpu1.sh
```



## 8. Results

The final validation results are:

| Loss | Best Epoch | Best mIoU | Final mIoU | Best Pixel Acc |
|---|---:|---:|---:|---:|
| CE | 64 | 0.6332 | 0.6319 | 0.8319 |
| Dice | 60 | 0.6205 | 0.6147 | 0.8198 |
| CE + Dice | 54 | 0.6292 | 0.6250 | 0.8320 |

The best validation mIoU is obtained by **Cross-Entropy Loss**:

This indicates that CE Loss provides stable pixel-wise supervision on this dataset. Dice Loss focuses more on region overlap and can be useful for class-imbalanced segmentation, but in this experiment it does not outperform CE Loss.

---

## 9. Output Files

Each run saves:

```text
outputs/<run_name>/
├── best_model.pt
├── last_model.pt
└── metrics.csv
```

Because model checkpoints are large, they are not included in this GitHub repository.

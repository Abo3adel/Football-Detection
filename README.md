# ⚽ MicroYOLO: Lightweight Football Object Detector from Scratch

A compact, single-stage object detection architecture (~688K parameters) implemented **from scratch in PyTorch** without pretrained backbones, designed for detecting footballs in match footage.

![Match Inference Demo](assets/match_demo.png)

---

## 🏗️ Architecture Overview

`MicroYOLO` maps a `448 × 448 × 3` RGB input image through five progressive `ConvBlock` downsampling stages (`3 → 16 → 32 → 64 → 128 → 256`, each using `3×3` Conv, `BatchNorm2d`, `LeakyReLU(0.1)`, and `2×2` MaxPool) into a `14 × 14` spatial grid (stride = `32` pixels).

The detection head applies spatial regularization (`Dropout2d(0.2)`) followed by a `1×1` projection layer to output a `(14, 14, 5)` tensor per image:

$$\hat{y}_{i,j} = [\hat{p}_c,\ \hat{x}_{\text{cell}},\ \hat{y}_{\text{cell}},\ \hat{w},\ \hat{h}]$$

- **$\hat{p}_c \in [0, 1]$**: Objectness confidence score.
- **$\hat{x}_{\text{cell}}, \hat{y}_{\text{cell}} \in [0, 1]$**: Center offsets relative to grid cell $(i, j)$.
- **$\hat{w}, \hat{h} \in [0, 1]$**: Bounding box width and height normalized to image dimensions.

---

## ⚙️ Key Engineering Decisions

### 1. Stabilized Hybrid YOLO Loss
In a `14 × 14` grid with typically one football per frame, background cells outnumber positive cells by **195:1**. Standard unsmoothed BCE causes severe gradient spikes on false positives. The custom `YOLOLoss` resolves this via:
- **Coordinate Loss ($\lambda_{\text{coord}} = 5.0$):** Sum-squared error on $(x, y)$ offsets and square-root transformed dimensions $(\sqrt{w}, \sqrt{h})$ to penalize relative size errors on small balls.
- **Label-Smoothed Confidence Loss ($\lambda_{\text{noobj}} = 0.1$):** Binary Cross-Entropy with softened targets (`0.95` for positive cells, `0.02` for empty cells) to prevent overconfident logit explosions and stabilize validation convergence.

### 2. Spatial & Photometric Augmentation
- **Random Scale & Shift (`0.75×` to `1.15×`):** Simulates distant and close-up ball scales using YOLO-gray (`114`) canvas padding while dynamically recomputing normalized bounding boxes.
- **Photometric Jitter & Flip:** `ColorJitter` (brightness, contrast, saturation, hue) and random horizontal flipping (`p = 0.5`).

### 3. Aspect-Ratio-Preserving Inference & Custom NMS
- **Letterbox Padding:** Pads rectangular match frames to `448 × 448` rather than stretching, preserving circular ball geometry.
- **From-Scratch Post-Processing:** Custom grid-to-global coordinate decoder paired with greedy Intersection-over-Union Non-Maximum Suppression (`IoU threshold = 0.4`).

---

## 📊 Quantitative Evaluation (`Test Set: 87 Images`)

Evaluated strictly at `IoU >= 0.5` and `Confidence >= 0.35`:

| Metric | Score |
| :--- | :---: |
| **Precision (`@IoU>=0.5`)** | `0.6034` |
| **Recall (`@IoU>=0.5`)** | `0.3271` |
| **F1-Score (`@IoU>=0.5`)** | `0.4242` |
| **Mean IoU (True Positives)** | **`0.7614`** |

### Training & Validation Convergence
![Training and Validation Loss Curves](assets/loss_curves.png)

### Qualitative Test Predictions (`Green: Ground Truth | Red: MicroYOLO`)
![Test Set Predictions](assets/test_predictions.png)

---

## 🔍 Architectural Limitations & Future Work

- **Small-Object Recall Bottleneck:** A single `14 × 14` detection grid gives each cell a `32 × 32` pixel receptive stride. Distant balls spanning `<12 px` in wide broadcast angles lose spatial resolution after five pooling layers, capping recall at `32.71%`.
- **Domain Sensitivity:** Trained from scratch on pitch imagery, performance drops under severe out-of-distribution backgrounds or non-standard ball colors.
- **Planned Improvements:** Adding a lightweight Feature Pyramid Network (FPN) `28 × 28` high-resolution head for small-ball detection and experimenting with CIoU bounding-box regression loss.

---

## 🚀 Quick Inference

```python
import cv2, torch
import torchvision.transforms.functional as TF
from model import MicroYOLO, decode_and_nms

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = MicroYOLO().to(device)
model.load_state_dict(torch.load("weights/best_micro_yolo.pth", map_location=device))
model.eval()
```

---

## 👤 Author

**Mohamed Adel** ([@Abo-3adel](https://github.com/Abo-3adel))
# ⚽ MicroYOLO: From-Scratch Football Object Detector in PyTorch

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8.svg)](https://opencv.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**MicroYOLO** is a lightweight, single-stage object detection model built completely **from scratch in PyTorch**—without relying on high-level detection frameworks (`ultralytics`, `detectron2`, or `torchvision` detection models). Inspired by the core design of YOLOv1, it predicts bounding boxes and objectness confidence scores directly on a $14 \times 14$ spatial grid to localize footballs in live match imagery using only **688,917 trainable parameters**.

<p align="center">
  <img src="assets/inference_demo.png" alt="MicroYOLO Real-World Match Detection Demo" width="75%">
  <br>
  <em>Out-of-distribution match inference using aspect-ratio-preserving letterbox padding (448×448) and custom NMS — detecting the ball in motion with <strong>0.49 confidence</strong>.</em>
</p>

---

## ✨ Key Engineering Highlights

* **Zero-Dependency Detection Pipeline:** Every component—grid target encoding, custom spatial augmentations, CNN backbone, detection head, smoothed YOLO loss, grid decoding, IoU calculation, greedy Non-Maximum Suppression (NMS), and letterbox inference—is implemented from scratch.
* **Custom Spatial & Photometric Augmentations (`FootballDataset`):**
  * **Random Scale & Shift (`p = 0.5`, scale `0.75–1.15`):** Zoom-out embeds the resized frame onto a YOLO-gray `(114, 114, 114)` canvas with random offsets; zoom-in performs random cropping while dynamically clipping and filtering degenerate boxes (`≤ 4 px`).
  * **Color Jitter & Horizontal Flip (`p = 0.5`):** Adjusts brightness, contrast, saturation (`0.2`), and hue (`0.05`), with exact bounding-box coordinate reflection ($x'_c = 1.0 - x_c$).
* **Stabilized Custom `YOLOLoss`:**
  * Square-root width/height regression ($\sqrt{w}, \sqrt{h}$) to penalize relative scale errors on small balls more effectively than raw MSE.
  * **Label-Smoothed Binary Cross-Entropy** (`0.95` for positive cells, `0.02` for background cells) with probability clamping (`[1e-6, 1 - 1e-6]`) to prevent logarithmic gradient spikes early in training.
* **Aspect-Ratio-Preserving Letterbox Inference:** Pads arbitrary real-world test images to $448 \times 448$ with `(114, 114, 114)` borders and maps predicted boxes back to the original image coordinates without distortion.

---

## 📊 Dataset & Grid Formulation

The model is trained on the **Roboflow Footballs Dataset** (`mftest/footballs-1trlz`, v5, YOLOv8 format):

| Split | Images | Resolution | Target Tensor Shape | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **Train** | `11,445` | $448 \times 448$ | `(14, 14, 5)` | 100% annotated frames (`0` empty background images) |
| **Validation** | `434` | $448 \times 448$ | `(14, 14, 5)` | Clean evaluation without augmentation |
| **Test** | `87` | $448 \times 448$ | `(14, 14, 5)` | Held-out set for quantitative & visual evaluation |

### Target Encoding (`14 × 14 × 5`)
Each $448 \times 448$ input image is divided into an $S \times S$ grid ($S = 14$, stride $= 32\text{ px}$). Each grid cell predicts a 5-element vector $[p_c, x_{\text{cell}}, y_{\text{cell}}, w, h]$:
* $p_c \in [0, 1]$: Objectness confidence score.
* $x_{\text{cell}}, y_{\text{cell}} \in [0, 1]$: Center coordinates relative to the top-left corner of the responsible grid cell.
* $w, h \in [0, 1]$: Bounding box width and height normalized to the full image dimensions.
* **Collision Handling:** Ground-truth boxes are sorted by area ($w \times h$) in descending order so larger, foreground balls take priority if multiple balls fall inside the same grid cell.

---

## 🧠 Model Architecture

`MicroYOLO` uses a 5-stage convolutional backbone that downsamples the input by a factor of $2^5 = 32$ ($448 \rightarrow 14$), followed by a lightweight convolutional detection head with spatial dropout (`Dropout2d(0.2)`) to prevent grid-cell memorization:

| Stage | Layer Configuration | Output Shape | Parameters |
| :--- | :--- | :---: | :---: |
| **Input** | RGB Image Tensor (`[0, 1]`) | `(B, 3, 448, 448)` | — |
| **Backbone Block 1** | `Conv2d(3→16, 3×3)` + `BN` + `LeakyReLU(0.1)` + `MaxPool(2)` | `(B, 16, 224, 224)` | `464` |
| **Backbone Block 2** | `Conv2d(16→32, 3×3)` + `BN` + `LeakyReLU(0.1)` + `MaxPool(2)` | `(B, 32, 112, 112)` | `4,672` |
| **Backbone Block 3** | `Conv2d(32→64, 3×3)` + `BN` + `LeakyReLU(0.1)` + `MaxPool(2)` | `(B, 64, 56, 56)` | `18,560` |
| **Backbone Block 4** | `Conv2d(64→128, 3×3)` + `BN` + `LeakyReLU(0.1)` + `MaxPool(2)` | `(B, 128, 28, 28)` | `73,984` |
| **Backbone Block 5** | `Conv2d(128→256, 3×3)` + `BN` + `LeakyReLU(0.1)` + `MaxPool(2)` | `(B, 256, 14, 14)` | `295,424` |
| **Detection Head** | `Conv2d(256→128, 3×3)` + `BN` + `LeakyReLU(0.1)` + `Dropout2d(0.2)` + `Conv2d(128→5, 1×1)` + `Sigmoid` | `(B, 14, 14, 5)` | `295,813` |
| **Total** | — | — | **`688,917`** |

---

## ⚙️ Training Configuration & Loss Function

The total loss combines coordinate localization error on active object cells ($\mathbb{1}_{ij}^{\text{obj}}$) with smoothed confidence loss across both object and background cells ($\mathbb{1}_{ij}^{\text{noobj}}$):

$$\mathcal{L} = \frac{1}{N} \left[ \lambda_{\text{coord}} \sum_{\text{obj}} \left( (x - \hat{x})^2 + (y - \hat{y})^2 + (\sqrt{w} - \sqrt{\hat{w}})^2 + (\sqrt{h} - \sqrt{\hat{h}})^2 \right) + \sum_{\text{obj}} \text{BCE}(\hat{p}_c, 0.95) + \lambda_{\text{noobj}} \sum_{\text{noobj}} \text{BCE}(\hat{p}_c, 0.02) \right]$$

* **Hyperparameters:** $\lambda_{\text{coord}} = 5.0$, $\lambda_{\text{noobj}} = 0.5$, Batch Size $= 32$, Epochs $= 25$.
* **Optimizer & Regularization:** `AdamW` (`lr = 1e-3`, `weight_decay = 5e-4`), gradient norm clipping (`max_norm = 5.0`), and `ReduceLROnPlateau` (`factor = 0.5`, `patience = 3`).
* **Convergence:** Initial batch loss starts at `19.5493`, with training loss decreasing smoothly from `~15.28` (Epoch 1) to `~10.28` (Epoch 25) and validation loss reaching its best checkpoint (`~12.04`) saved to `best_micro_yolo.pth`.

![Training and Validation Loss Curves](assets/loss_curves.png)

---

## 📈 Evaluation & Results

Evaluated on the held-out **Test Set (`87` images)** with `conf_threshold = 0.35`, `nms_iou_threshold = 0.40`, and `eval_iou_threshold = 0.50`:

| Metric (`@IoU >= 0.5`) | Score | Interpretation |
| :--- | :---: | :--- |
| **Precision** | **`60.34%`** (`0.6034`) | Low false-positive rate across match backgrounds |
| **Recall** | **`32.71%`** (`0.3271`) | Bounded by single-prediction-per-cell ($14 \times 14$) resolution on distant/clustered balls |
| **F1-Score** | **`42.42%`** (`0.4242`) | Harmonic mean of precision and recall |
| **Mean IoU (TP Boxes)** | **`76.14%`** (`0.7614`) | Tight bounding-box alignment whenever a ball is detected |

### Test Set Visual Predictions
*(Green: Ground Truth | Red: MicroYOLO Predictions)*

![Test Set Predictions](assets/test_predictions.png)

---

## 🚀 Repository Structure & Usage

```text
MicroYOLO-Football-Detection/
├── assets/
│   ├── inference_demo.png       # Out-of-distribution match inference (Hero Banner)
│   ├── loss_curves.png          # Training vs. validation loss plot
│   └── test_predictions.png     # Qualitative grid on test split
├── micro_yolo.ipynb             # Full training, evaluation & inference notebook
├── best_micro_yolo.pth          # Saved best model weights (~2.6 MB)
└── README.md
```

### Quick Inference Snippet

```python
import cv2
import torch
import numpy as np
import torchvision.transforms.functional as TF

# Load trained MicroYOLO checkpoint
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = MicroYOLO().to(device)
model.load_state_dict(torch.load("best_micro_yolo.pth", map_location=device))
model.eval()

# Letterbox resize (448x448 with YOLO-gray 114 padding)
img_rgb = cv2.cvtColor(cv2.imread("match_frame.jpg"), cv2.COLOR_BGR2RGB)
H, W, _ = img_rgb.shape
scale = 448 / max(H, W)
new_w, new_h = int(W * scale), int(H * scale)

canvas = np.full((448, 448, 3), 114, dtype=np.uint8)
pad_x, pad_y = (448 - new_w) // 2, (448 - new_h) // 2
canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = cv2.resize(img_rgb, (new_w, new_h))

with torch.no_grad():
    preds = model(TF.to_tensor(canvas).unsqueeze(0).to(device))
    detections = non_max_suppression(decode_predictions(preds, conf_threshold=0.40)[0], iou_threshold=0.40)
```

---

## 🔮 Future Improvements

* **Higher Spatial Resolution / Multi-Anchor Grid:** Increasing the grid to $28 \times 28$ or predicting multiple bounding boxes per cell to boost recall on small or closely clustered balls (e.g., training drills).
* **Feature Pyramid / Skip Connections:** Fusing earlier high-resolution feature maps (`56×56` / `28×28`) into the detection head to preserve fine-grained spatial cues of small balls.
* **CIoU / GIoU Loss:** Replacing MSE + $\sqrt{wh}$ coordinate regression with Complete IoU loss for faster box convergence.

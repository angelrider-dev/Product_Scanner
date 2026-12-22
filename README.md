# 🛒 MaalHub Scan – AI Grocery Product Recognition & Smart Billing

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CNN-EE4C2C?logo=pytorch&logoColor=white)
![Gradio](https://img.shields.io/badge/Gradio-Web%20App-0F9D8F)
![Model](https://img.shields.io/badge/Model-MobileNetV2-FF6F61)
![License](https://img.shields.io/badge/License-MIT-green)

**MaalHub Scan** recognises Pakistani grocery products from a photo with a **Convolutional Neural Network (CNN)**,
shows **why** it made its decision (Grad-CAM), and builds the customer's **bill automatically**: no barcode scanner,
no typing. It is a working module of **MaalHub**, my AI-powered grocery distribution and management idea for Pakistan.

![MaalHub Scan demo](assets/demo.png)

![CNN result with confidence and price](assets/demo1.png)

![Smart billing cart](assets/demo2.png)

---

## ✨ Features

| | Feature | What it does |
|---|---|---|
| 🔍 | **Product recognition** | Upload a product photo → the CNN predicts the product with a confidence score and top-3 guesses |
| 🧠 | **Explainable AI** | Grad-CAM heatmap shows which part of the pack the CNN looked at |
| ⚠️ | **Confidence check** | Below 60 % confidence the app warns *"please check before adding"* instead of trusting a weak guess |
| 🧾 | **Smart billing** | Auto-filled product, quantity, unit price, live cart, total, and a downloadable receipt |
| ✏️ | **Human correction** | If the CNN is wrong, pick the right product before adding – just like correcting a scanner at a real checkout |
| 📊 | **Model report** | Test accuracy, per-class precision/recall, training curves and confusion matrix inside the app |

## 🧩 How it works

```mermaid
flowchart LR
    A[📷 Product photo] --> B[Resize 224×224<br/>Normalise]
    B --> C[MobileNetV2 CNN<br/>feature extraction]
    C --> D[Softmax<br/>5 products]
    D --> E{Confidence<br/>≥ 60%?}
    E -- yes --> F[✅ Recognised]
    E -- no --> G[⚠️ Check product]
    C --> H[Grad-CAM heatmap]
    F --> I[🛒 Cart + price list]
    G --> I
    I --> J[🧾 Total & receipt]
```

1. **Preprocessing** – the photo is resized to 224×224×3 and normalised with ImageNet statistics.
2. **CNN** – **MobileNetV2** (depthwise-separable convolutions + inverted residual blocks, ≈ 3.5 M parameters)
   extracts colour, edge, logo and text features from the pack.
3. **Classification** – a new fully-connected layer + softmax gives a probability for each product.
4. **Explainability** – Grad-CAM weights the last convolutional feature maps by their gradients to highlight the
   image regions that drove the prediction.
5. **Billing** – the predicted product is matched with `prices.csv`, added to the cart and totalled.

### Training (transfer learning)
| Setting | Value |
|---|---|
| Base model | MobileNetV2 pretrained on ImageNet |
| Stage 1 | Backbone frozen, new classifier trained (5 epochs, Adam, lr 1e-3) |
| Stage 2 | Last 4 blocks fine-tuned (5 epochs, Adam, lr 1e-4) |
| Augmentation | Random crop, horizontal flip, ±15° rotation, colour jitter |
| Loss | Cross-entropy with label smoothing 0.05 |
| Split | 70 % train / 15 % validation / 15 % test (stratified, seed 62) |

## 📊 Results

| Products | Images | Test accuracy |
|---|---|---|
| Lipton Yellow Label, Nestlé Milk Pak, Olper's 1 L, Shezan Mango, Tang | ≈ 1,550 | **100 %** on the held-out test set |

> The ARC photos are taken on one conveyor belt under even lighting, so the test images look like the training
> images. Accuracy is lower on photos with busy backgrounds (e.g. advertisements) – see *Limitations*.

## 🚀 Quick start

```bash
git clone https://github.com/angelrider-dev/Product_Scanner/<angelrider-dev>/maalhub-scan.git
cd maalhub-scan
python -m venv venv && source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

1. **Data** – download the product folders `obj7, obj23, obj40, obj80, obj98` from the
   [ARC-100 dataset](https://github.com/stalhabukhari/ARC), extract them into one folder, then:
   ```bash
   python prepare_dataset.py ~/Downloads/ARC
   ```
2. **Train** (≈ 10–20 min on a laptop CPU):
   ```bash
   python train_model.py
   ```
3. **Run the app** – opens at http://127.0.0.1:7860
   ```bash
   python app.py
   ```

## 📁 Project structure

```
maalhub-scan/
├── app.py               # Gradio web app: recognition, Grad-CAM, cart & receipt
├── train_model.py       # transfer learning, evaluation, reports, demo images
├── prepare_dataset.py   # builds data_pk/ from the ARC-100 folders
├── prices.csv           # product prices (Rs) – edit freely
├── requirements.txt
├── assets/              # README screenshots
├── reports/             # metrics.txt, training_curves.png, confusion_matrix.png (after training)
└── demo_images/         # held-out test photos shown in the app (after training)
```

## ⚠️ Limitations & future work
- **Domain shift:** trained on conveyor-belt photos, so real-shop photos with clutter give lower confidence.
  → collect photos from real shelves and phones, add more augmentation.
- **Only 5 products** → extend to the full 100 ARC products and local brands.
- **Next steps:** live camera scanning, multi-product detection (YOLO), and integration with the MaalHub
  inventory & ordering system, plus a Flutter mobile app.

## 🙏 Dataset credit
S. T. Bukhari, A. W. Amin, M. A. Naveed, M. R. Abbas, *"ARC: A Vision-based Automatic Retail Checkout System"*,
arXiv:2104.02832, 2021 – [github.com/stalhabukhari/ARC](https://github.com/stalhabukhari/ARC) (MIT licence).

## 👤 Author
**Zohaib Safdar** – BS Computer Science, University of Gujrat · Flutter & AI developer
[LinkedIn](https://www.linkedin.com/in/zohaib-safdar-39316741b/) · [GitHub](https://github.com/angelrider-dev/Product_Scanner|angelrider-dev)

Built as a project for *Introduction to Deep Learning*. Licensed under the [MIT License](LICENSE).

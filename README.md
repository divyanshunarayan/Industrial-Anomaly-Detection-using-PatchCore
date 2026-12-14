# Industrial Anomaly Detection using PatchCore

An image-based industrial anomaly detection application using **PatchCore** and **MVTec AD**, with an interactive interface built using Gradio.

## Overview

Industrial anomaly detection aims to identify defective or abnormal products without requiring examples of every possible defect during training.

This project explores PatchCore, a memory-bank-based approach for detecting anomalies in industrial images. It uses pretrained CNN feature representations and nearest-neighbour comparisons to identify deviations from normal patterns.

The current implementation focuses on the **Bottle** category of the MVTec AD dataset and provides an interactive interface for visualizing anomaly detection results.

## Methodology

PatchCore follows a feature-based anomaly detection approach:

1. **Feature Extraction:** Extracts intermediate feature representations from a pretrained CNN backbone.
2. **Patch Representation:** Obtains local patch-level feature representations from the extracted feature maps.
3. **Memory Bank:** Stores representative feature embeddings from normal training images.
4. **Nearest-Neighbour Search:** Compares test-image patch features against the stored normal features.
5. **Anomaly Detection:** Uses feature distances to identify anomalous regions and generate anomaly maps.

## Dataset

**MVTec Anomaly Detection (MVTec AD)**

The project currently uses the Bottle category, which contains normal and defective industrial product images.

Dataset: https://www.mvtec.com/company/research/datasets/mvtec-ad

## Project Structure

```text
industrial-anomaly-detection/
│
├── app.py
├── patchcore.py
├── bottle.pt
├── requirements.txt
│
├── notebooks/
│   └── Anomaly Detection.ipynb
│
├── results/
│   └── bottle_results.png
│
└── README.md
```

## Installation

Clone the repository:

```bash
git clone <YOUR_REPOSITORY_URL>
cd industrial-anomaly-detection
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

## Running the Application

Launch the Gradio application:

```bash
python app.py
```

Open the local URL displayed in the terminal to interact with the application.

## Technologies Used

- Python
- PyTorch
- NumPy
- Gradio
- MVTec AD Dataset
- PatchCore

## Current Scope

- PatchCore-based anomaly detection.
- Bottle category from MVTec AD.
- Interactive Gradio interface.
- Anomaly visualization.

## Future Improvements

- Extend evaluation to additional MVTec AD categories.
- Explore memory-bank optimization and feature extraction strategies.
- Evaluate image-level anomaly detection and pixel-level localization.
- Compare performance across different anomaly detection approaches.

## References

Roth et al., *Towards Total Recall in Industrial Anomaly Detection*, CVPR 2022.

Paper: https://arxiv.org/abs/2106.08265

Official implementation: https://github.com/amazon-research/patchcore-inspection

---

**Note:** This project is an implementation and exploration of the PatchCore approach. It is not a novel anomaly detection architecture.

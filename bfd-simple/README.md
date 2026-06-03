# Bearing Fault Detection — Random Forest Classifier

Vibration signal classification to identify bearing fault types using machine learning.

**Author:** Karthikeyan Raja — Mechatronics Engineer  
**Contact:** karthikeyan_raja@live.com

---

## What this project does

Takes a raw vibration signal from a rolling-element bearing, extracts 5 diagnostic features, and classifies it into one of four fault conditions using a Random Forest model.

**Fault classes:**

| Class | Description |
|---|---|
| Normal | Healthy bearing — no fault |
| Inner Race | Defect on the inner ring of the bearing |
| Ball Fault | Defect on a rolling element |
| Outer Race | Defect on the outer ring of the bearing |

---

## Result

**Test accuracy: 98.75%** on 160 held-out samples (80/20 train-test split)

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Normal | 1.00 | 1.00 | 1.00 |
| Inner Race | 0.95 | 1.00 | 0.98 |
| Ball Fault | 1.00 | 1.00 | 1.00 |
| Outer Race | 1.00 | 0.95 | 0.97 |

---

## Features (5)

| Feature | What it measures |
|---|---|
| RMS | Overall vibration energy level |
| Kurtosis | Impulsiveness — healthy bearing ≈ 3.0, faulty bearing > 5 |
| Crest Factor | Peak amplitude relative to RMS — detects early-stage faults |
| Spectral Centroid | Energy-weighted mean frequency of the vibration spectrum |
| Band Energy Ratio | Fraction of energy in the 0–3 kHz fault-frequency zone |

---

## Project structure

```
bearing-fault-detection/
├── bearing_fault_detection.py   Single script — full pipeline
├── requirements.txt
├── .gitignore
├── README.md
└── results/
    ├── confusion_matrix.png
    └── feature_importance.png
```

---

## How to run

```bash
git clone https://github.com/karthikeyan-raja/bearing-fault-detection.git
cd bearing-fault-detection
pip install -r requirements.txt
python bearing_fault_detection.py
```

Output saved to `results/`.

---

## Dataset

Uses the **CWRU Bearing Dataset** (Case Western Reserve University).  
Source: https://engineering.case.edu/bearingdatacenter

The current version runs on synthetic signals that reproduce the physics of each fault class (impulse timing, frequency content). To use real CWRU data, download the `.mat` files from the link above and update the `load_data()` function to read from disk using `scipy.io.loadmat`.

---

## Why I built this

My background is in electromechanical systems — grippers, actuators, industrial sensors. In that domain, mechanical degradation is often invisible until it becomes a failure. A bearing running with a developing fault produces a measurable change in vibration long before it stops working.

This project is a practical exercise in applying signal processing and machine learning to that problem — extracting the right features from raw measurements, building a classifier that's interpretable (not a black box), and understanding which physical quantities actually drive the classification.

The kurtosis result in particular maps directly to what I see in hardware: a healthy system has smooth, low-kurtosis vibration; an impulsive fault makes it spiky and high-kurtosis. Being able to quantify that automatically is useful in any system health monitoring context.

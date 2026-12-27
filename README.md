<div align="center">

# 🛰️ BEAMLOCK
### 28 GHz mmWave Beam Prediction for Moving Users

*Can a base station aim its beam where you will be, 0.5 seconds from now?*

[![Live App](https://img.shields.io/badge/▶_Live_App-Open_BEAMLOCK-b14cff?style=for-the-badge)](https://6g-beamlock-027.streamlit.app/)

![Python](https://img.shields.io/badge/Python-3.12-07060f?logo=python&logoColor=00e5ff)
![Streamlit](https://img.shields.io/badge/Streamlit-app-ff3ea5?logo=streamlit&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-GRU-ee4c2c?logo=pytorch&logoColor=white)
![ONNX](https://img.shields.io/badge/ONNX-inference-00e5ff?logo=onnx&logoColor=black)
![Series](https://img.shields.io/badge/6G_%2B_AI-Project_4_of_8-c6ff3d)

**By Deepak**

</div>

---

## ✨ Highlights

| 🎯 Within 3 dB of best | 📡 Beams measured | 🛰️ Plain GPS pointing | 🌫️ With 8 m GPS error |
|:---:|:---:|:---:|:---:|
| **96.3%** | **11 of 64** | **46.8%** | **85.9%** |
| AI fusion, top-3 | instead of a full sweep | top-3 | AI fusion, top-3 |

## 🖥️ Inside the app

| Tab | What you see |
|---|---|
| **Live lock** | AI, GPS and true best beams following moving users |
| **Arena** | Accuracy against airtime for every method |
| **Airtime** | Which method wins as the frame length changes |
| **Stress test** | GPS noise, a new street, adaptive beam count |
| **Truth** | What this project does not claim |

## 🧠 How it works

```mermaid
flowchart LR
    A[📍 Noisy GPS<br>0.8 s history] --> C[🤖 GRU]
    B[📶 8 wide-beam<br>probes] --> C
    C --> D[🎯 Top-3 beams]
    D --> E[📡 Measure and pick<br>the strongest]
```

The data comes from a geometric street simulator: line of sight, wall reflections, scatterers, and blockage by buildings and vehicles.

## 📊 Results
Kaggle T4 run · 1,500 test trajectories · 20 ms frame

| Method | Within 3 dB | Beams measured | Throughput (bit/s/Hz) |
|---|:---:|:---:|:---:|
| GRU, GPS only, top-3 | 86.2% | 3 | **10.13** |
| GRU fusion, top-3 | 96.3% | 11 | 10.03 |
| Hierarchical sweep | 98.9% | 20 | 9.52 |
| Lookup table, top-3 | 76.4% | 3 | 9.52 |
| GPS pointing, top-3 | 46.8% | 3 | 7.99 |
| Exhaustive sweep | **99.7%** | 64 | 6.54 |

### 🚧 When line of sight is blocked (within 3 dB)

| GRU fusion | GRU, GPS only | Lookup table | GPS pointing |
|:---:|:---:|:---:|:---:|
| **94.5%** | 91.6% | 86.6% | 15.4% |

### 🏙️ Moving to a new street (GRU fusion)

| Site B trajectories | Fine-tuned from site A | Trained from scratch |
|:---:|:---:|:---:|
| 0 | 59.8% | – |
| 100 | **88.7%** | 56.7% |
| 400 | **92.2%** | 80.2% |
| 2000 | **95.3%** | 87.7% |

## ⚠️ Honest limitations

- At 20 ms, the **GPS-only GRU has higher throughput** than the fusion model. Fusion wins on accuracy and robustness.
- The **hierarchical sweep is more accurate** than the AI models and needs no training.
- The models are **site-specific** and need fine-tuning on a new street.
- 2D geometric simulator: no ray tracing and no measured data.
- Throughput depends on assumed airtime (0.125 ms per beam measurement).

## 🚀 Run locally

```bash
git clone https://github.com/D0027/6g-beamlock.git
cd 6g-beamlock
pip install -r requirements.txt
streamlit run app.py
```

Tests: `pip install pytest && python -m pytest -q`

## 📁 Project structure

```text
├── app.py          # Streamlit app
├── beamlock/       # simulator and animated scene
├── models/         # GRU models (ONNX)
├── data/           # results from the Kaggle run
├── notebooks/      # training notebook
└── tests/          # reproduction and app tests
```

📓 Training notebook: [`p4-mmwave-beam-prediction.ipynb`](notebooks/p4-mmwave-beam-prediction.ipynb)
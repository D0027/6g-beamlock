<div align="center">

# 🛰️ BEAMLOCK
**28 GHz mmWave beam prediction for moving users** · Project 4 of 8 · by **Deepak**
</div>

Predicts the best of 64 beams 0.5 s ahead from noisy GPS history and 8 wide-beam probes.

## Results (Kaggle T4, 1,500 test trajectories, 20 ms frame)
| Method | Within 3 dB | Beams measured | Throughput (bit/s/Hz) |
|---|:---:|:---:|:---:|
| GRU, GPS only, top-3 | 86.2% | 3 | **10.13** |
| GRU fusion, top-3 | 96.3% | 11 | 10.03 |
| Hierarchical sweep | **98.9%** | 20 | 9.52 |
| Lookup table, top-3 | 76.4% | 3 | 9.52 |
| Exhaustive sweep | 99.7% | 64 | 6.54 |
| GPS pointing, top-3 | 46.8% | 3 | 7.99 |

- **GPS error 8 m:** fusion 85.9% vs GPS-only GRU 61.8%.
- **New street:** 59.8% untouched, 88.7% after fine-tuning on 100 trajectories (from scratch: 56.7%).

## Honest limitations
- The fusion model is not the throughput winner at 20 ms; the GPS-only GRU is. Fusion wins on accuracy and robustness.
- The hierarchical sweep is more accurate than both and needs no training.
- 2D geometric simulator: no ray tracing, no measured data. Models are site-specific.

## Run
```bash
pip install -r requirements.txt
streamlit run app.py
python -m pytest -q
```

## Deploy
```bash
git init && git add . && git commit -m "BEAMLOCK: mmWave beam prediction"
git branch -M main
git remote add origin https://github.com/D0027/6g-beamlock.git
git push -u origin main
```
Create the empty repo `6g-beamlock` first, then on share.streamlit.io choose `app.py`.

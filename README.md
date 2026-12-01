# PolyLoop-AI — code and simulators

Code that produces every number, table and figure in the conference paper
*"PolyLoop-AI: An Edge-Intelligent Closed-Loop Drain-to-Polymer Recovery System Integrating
Contamination-Robust Spectral Polymer Identification and Physics-Informed Reinforcement-Learned
Extrusion Control."*

All results come from a **semi-synthetic NIR benchmark** and **simulated** extrusion and capture plants.
No field data are included. Treat the absolute numbers as indicative; field validation is still pending
(see Limitations in the paper).

## Files

| File | Purpose |
|---|---|
| `spectra_sim.py` | NIR spectral generator (Gaussian C-H band templates, thin films, dark pigments, water/soil/turbidity/biofilm contamination, instrument line shape and drift); domains S, T1–T4; physics-consistent augmentation (Eq. 1); SNV + Savitzky–Golay features |
| `spectral_models.py` | 1D-CNN and patch-transformer encoders, CORAL loss, training loop with optional augmentation, CORAL and contamination head |
| `run_spectral.py` | Experiment A: 12 identification variants × 5 seeds, routing rule, PVC leakage, severity sweep, unsupervised backbone selection |
| `extrusion_sim.py` | Extruder plant (Arrhenius log-mixing, filler factor, degradation, Cross model, thermal lag, transport delay), soft sensors (Eq. 2), controllers, shield, Lagrangian cross-entropy policy search (Eq. 3) |
| `conveyor_sim.py` | Storm inflow generator and belt policies (always-on, level on/off, level-proportional, vision feed-forward) |
| `run_control.py` | Experiments B and C: controller comparison, ablations, end-to-end sorter × controller, capture policies |
| `retune_pi.py` | Re-tunes the PI baseline on a wider gain grid (the first grid optimum lay on its edge) and updates the results |
| `aggregate.py` | Means, SDs, paired t-tests with Holm correction, McNemar tests → `summary.json` |
| `make_figures.py` | Figs. 2 and 3 (and an extra capture figure not used in the paper) |
| `fig_architecture.py` | Fig. 1 |
| `results_*.json`, `summary.json` | Raw and aggregated results used in the paper |

## Reproduce

```bash
pip install -r requirements.txt
python run_spectral.py 0,1,2,3,4        # ~12 min on 2 CPU cores
python run_control.py 0,1,2              # run in parallel with the next line
python run_control.py 3,4
python retune_pi.py
python aggregate.py
python make_figures.py
python fig_architecture.py
```

Seeds 0–4 regenerate data, network initialisation and simulated batches. The tested environment was
Python 3.13, PyTorch 2.x (CPU), scikit-learn 1.9, SciPy 1.18, NumPy 2.5 and Matplotlib 3.11.

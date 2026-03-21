# Semiconductor Fabrication Process Simulation

A Python-based TCAD-inspired simulation of semiconductor fabrication processes.
Built as a Masters project using simplified physical models.

## Modules

- **Module 1 — Oxide Growth:** Deal-Grove model for dry and wet thermal oxidation
- **Module 2 — Doping Profiles:** ERFC diffusion and Gaussian ion implantation profiles
- **Module 3 — PN Junction Formation:** Depletion approximation, I-V characteristics, electric field and potential profiles
- **Module 4 — Process Variation:** Monte Carlo simulation with 5000 samples, sensitivity analysis

## Physics Models

- Deal-Grove: x² + Ax = B(t + τ)
- ERFC diffusion: N(x,t) = Cs · erfc(x / 2√Dt)
- Gaussian implant: N(x) = Q/√(2π)·ΔRp · exp(-(x-Rp)²/2ΔRp²)
- Built-in voltage: Vbi = (kT/q) · ln(Na·Nd/ni²)
- Ideal diode: I = I0 · (exp(qV/kT) - 1)

## Installation (Ubuntu)
```bash
git clone https://github.com/YOUR_USERNAME/semiconductor-fabrication-simulation.git
cd semiconductor-fabrication-simulation
python3 -m venv semisim_env
source semisim_env/bin/activate
pip install -r requirements.txt
python main_simulation.py
```

## Project Structure
```
semiconductor_sim/
├── main_simulation.py
├── requirements.txt
├── README.md
├── modules/
│   ├── oxide_growth.py
│   ├── doping_profiles.py
│   ├── pn_junction.py
│   └── process_variation.py
└── notebooks/
    └── semiconductor_simulation.ipynb
```

## Output

Running main_simulation.py generates:
- 7 PNG plots in plots/
- 4 CSV data files in results/

## Tools Used

- Python 3.10+
- NumPy, SciPy, Matplotlib, Pandas, Jupyter

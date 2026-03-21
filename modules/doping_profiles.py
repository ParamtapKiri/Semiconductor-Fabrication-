import numpy as np
import matplotlib.pyplot as plt
from scipy.special import erfc, erfinv
import pandas as pd

k_B = 8.617e-5

DIFFUSION_PARAMS = {
    'Boron':      {'D0': 0.76,  'Ea': 3.46},
    'Phosphorus': {'D0': 3.85,  'Ea': 3.66},
    'Arsenic':    {'D0': 24.0,  'Ea': 4.08},
    'Antimony':   {'D0': 0.214, 'Ea': 3.65},
}

def diffusion_coefficient(dopant, T_celsius):
    if dopant not in DIFFUSION_PARAMS:
        raise ValueError(f"Unknown dopant. Choose from: {list(DIFFUSION_PARAMS.keys())}")
    T_K = T_celsius + 273.15
    p = DIFFUSION_PARAMS[dopant]
    return p['D0'] * np.exp(-p['Ea'] / (k_B * T_K))

def diffusion_length(D, t_sec):
    return 2 * np.sqrt(D * t_sec)

def erfc_profile(x_cm, Cs, D, t_sec):
    if t_sec <= 0 or D <= 0:
        raise ValueError("D and t must be positive")
    return Cs * erfc(x_cm / (2 * np.sqrt(D * t_sec)))

def erfc_junction_depth(Cs, Nb, D, t_sec):
    ratio = Nb / Cs
    if ratio >= 1:
        return 0.0
    xj = 2 * np.sqrt(D * t_sec) * erfinv(1 - ratio)
    return xj

def gaussian_profile(x_cm, Q, Rp_cm, dRp_cm, D=0, t_sec=0):
    dRp_eff = np.sqrt(dRp_cm**2 + 2 * D * t_sec)
    N = (Q / (np.sqrt(2 * np.pi) * dRp_eff)) * \
        np.exp(-(x_cm - Rp_cm)**2 / (2 * dRp_eff**2))
    return N

def gaussian_junction_depth(Q, Rp_cm, dRp_cm, Nb, D=0, t_sec=0):
    dRp_eff = np.sqrt(dRp_cm**2 + 2 * D * t_sec)
    Npeak = Q / (np.sqrt(2 * np.pi) * dRp_eff)
    if Nb >= Npeak:
        return Rp_cm
    xj = Rp_cm + dRp_eff * np.sqrt(2 * np.log(Npeak / Nb))
    return xj

def simulate_diffusion_temperature(dopant='Boron', Cs=1e20,
                                    temperatures=[900, 1000, 1100],
                                    t_sec=3600, x_max_cm=2e-4, Nb=1e15):
    x = np.linspace(1e-8, x_max_cm, 1000)
    results = {}
    for T in temperatures:
        D  = diffusion_coefficient(dopant, T)
        N  = erfc_profile(x, Cs, D, t_sec)
        xj = erfc_junction_depth(Cs, Nb, D, t_sec)
        Ld = diffusion_length(D, t_sec)
        results[T] = {
            'x': x, 'N': N, 'D': D,
            'xj_cm': xj, 'xj_um': xj * 1e4,
            'Ld_cm': Ld, 'Ld_um': Ld * 1e4
        }
    return results

def simulate_implant_dose_effect(dopant='Phosphorus', doses=[1e12, 1e13, 1e14, 1e15],
                                  T_celsius=1000, t_sec=1800, Rp_um=0.14,
                                  dRp_ratio=0.28, x_max_cm=1e-3, Nb=1e15):
    x = np.linspace(0, x_max_cm, 2000)
    Rp_cm  = Rp_um * 1e-4
    dRp_cm = Rp_cm * dRp_ratio
    D = diffusion_coefficient(dopant, T_celsius)
    results = {}
    for Q in doses:
        N  = gaussian_profile(x, Q, Rp_cm, dRp_cm, D, t_sec)
        xj = gaussian_junction_depth(Q, Rp_cm, dRp_cm, Nb, D, t_sec)
        results[Q] = {
            'x': x, 'N': N,
            'xj_cm': xj, 'xj_um': xj * 1e4,
            'peak': N.max(), 'peak_depth_um': x[np.argmax(N)] * 1e4
        }
    return results

def plot_doping_profiles(results_erfc, results_gaussian,
                          dopant_erfc='Boron', dopant_gauss='Phosphorus',
                          Nb=1e15, save_path=None):
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Doping Profile Simulation', fontsize=14, fontweight='bold')

    temperatures = list(results_erfc.keys())
    doses        = list(results_gaussian.keys())
    colors_T = plt.cm.hot(np.linspace(0.25, 0.85, len(temperatures)))
    colors_D = plt.cm.viridis(np.linspace(0.1, 0.9, len(doses)))

    ax1 = axes[0, 0]
    for i, T in enumerate(temperatures):
        r = results_erfc[T]
        ax1.semilogy(r['x'] * 1e4, np.maximum(r['N'], 1e10), color=colors_T[i],
                     linewidth=2, label=f"{T}C | xj={r['xj_um']:.3f} um")
    ax1.axhline(Nb, color='black', linestyle='--', linewidth=1.5, label=f'Nb={Nb:.0e}')
    ax1.set_xlabel('Depth [um]'); ax1.set_ylabel('Concentration [cm-3]')
    ax1.set_title(f'ERFC Diffusion Profile - {dopant_erfc}')
    ax1.legend(fontsize=8); ax1.grid(True, alpha=0.3, which='both')
    ax1.set_ylim([1e13, 1e21])

    ax2 = axes[0, 1]
    for i, Q in enumerate(doses):
        r = results_gaussian[Q]
        ax2.semilogy(r['x'] * 1e4, np.maximum(r['N'], 1e8), color=colors_D[i],
                     linewidth=2, label=f"Q={Q:.0e} | xj={r['xj_um']:.3f} um")
    ax2.axhline(Nb, color='black', linestyle='--', linewidth=1.5, label=f'Nb={Nb:.0e}')
    ax2.set_xlabel('Depth [um]'); ax2.set_ylabel('Concentration [cm-3]')
    ax2.set_title(f'Gaussian Implant Profile - {dopant_gauss}')
    ax2.legend(fontsize=8); ax2.grid(True, alpha=0.3, which='both')

    ax3 = axes[1, 0]
    xj_vals = [results_erfc[T]['xj_um'] for T in temperatures]
    D_vals  = [results_erfc[T]['D'] for T in temperatures]
    ax3_twin = ax3.twinx()
    ax3.plot(temperatures, xj_vals, 'o-', color='crimson', linewidth=2, markersize=8, label='xj')
    ax3_twin.semilogy(temperatures, D_vals, 's--', color='navy', linewidth=2, markersize=7, label='D')
    ax3.set_xlabel('Temperature [C]')
    ax3.set_ylabel('Junction Depth [um]', color='crimson')
    ax3_twin.set_ylabel('Diffusivity [cm2/s]', color='navy')
    ax3.set_title('Junction Depth & Diffusivity vs Temperature')
    ax3.grid(True, alpha=0.3)
    lines1, labels1 = ax3.get_legend_handles_labels()
    lines2, labels2 = ax3_twin.get_legend_handles_labels()
    ax3.legend(lines1 + lines2, labels1 + labels2, fontsize=9, loc='upper left')

    ax4 = axes[1, 1]
    T_range = np.linspace(800, 1200, 100)
    colors4 = ['red', 'blue', 'green', 'orange']
    for j, (dop, clr) in enumerate(zip(DIFFUSION_PARAMS.keys(), colors4)):
        D_arr = [diffusion_coefficient(dop, T) for T in T_range]
        ax4.semilogy(T_range, D_arr, color=clr, linewidth=2, label=dop)
    ax4.set_xlabel('Temperature [C]'); ax4.set_ylabel('Diffusion Coefficient [cm2/s]')
    ax4.set_title('Diffusion Coefficients - All Dopants')
    ax4.legend(fontsize=9); ax4.grid(True, alpha=0.3, which='both')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[OK] Doping profile plot saved: {save_path}")
    plt.show()

def print_doping_summary(results_erfc, results_gaussian):
    print(f"\n{'='*65}")
    print(f"  ERFC DIFFUSION PROFILE - Junction Depths")
    print(f"{'='*65}")
    print(f"  {'Temp (C)':<12} {'D (cm2/s)':<16} {'xj (um)':<12} {'Ld (um)':<12}")
    print(f"  {'-'*52}")
    for T, r in results_erfc.items():
        print(f"  {T:<12} {r['D']:<16.3e} {r['xj_um']:<12.4f} {r['Ld_um']:<12.4f}")
    print(f"\n{'='*65}")
    print(f"  GAUSSIAN PROFILE - Dose Effect")
    print(f"{'='*65}")
    print(f"  {'Dose (cm-2)':<16} {'Peak (cm-3)':<16} {'Peak Depth (um)':<18} {'xj (um)':<12}")
    print(f"  {'-'*60}")
    for Q, r in results_gaussian.items():
        print(f"  {Q:<16.2e} {r['peak']:<16.3e} {r['peak_depth_um']:<18.4f} {r['xj_um']:<12.4f}")
    print(f"{'='*65}\n")

if __name__ == '__main__':
    print("Running Doping Profile Simulation...")
    results_erfc = simulate_diffusion_temperature(dopant='Boron', Cs=1e20,
                    temperatures=[900, 1000, 1100], t_sec=3600, Nb=1e15)
    results_gaussian = simulate_implant_dose_effect(dopant='Phosphorus',
                        doses=[1e12, 1e13, 1e14, 1e15], T_celsius=1000, t_sec=1800, Nb=1e15)
    print_doping_summary(results_erfc, results_gaussian)
    plot_doping_profiles(results_erfc, results_gaussian, save_path='../plots/doping_profiles.png')

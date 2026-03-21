import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
import pandas as pd
import sys, os
sys.path.append(os.path.dirname(__file__))
from oxide_growth import deal_grove_thickness, compute_deal_grove_constants
from doping_profiles import erfc_junction_depth, diffusion_coefficient
from pn_junction import depletion_widths, built_in_voltage

k_B = 8.617e-5
q = 1.602e-19
eps0 = 8.854e-14
eps = 11.7 * eps0

def monte_carlo_oxide_growth(T_nominal=1000, t_nominal_hr=2.0, T_sigma_pct=1.0,
                              t_sigma_pct=2.0, oxidation_type='dry', n_samples=5000, seed=42):
    rng = np.random.default_rng(seed)
    T_sigma = T_nominal * T_sigma_pct / 100
    t_sigma = t_nominal_hr * t_sigma_pct / 100
    T_samples = np.clip(rng.normal(T_nominal, T_sigma, n_samples), 700, 1200)
    t_samples = np.clip(rng.normal(t_nominal_hr, t_sigma, n_samples), 0.01, None)
    x_samples_nm = np.array([
        float(deal_grove_thickness(t, T, oxidation_type=oxidation_type)) * 1000
        for T, t in zip(T_samples, t_samples)
    ])
    x_nominal_nm = float(deal_grove_thickness(t_nominal_hr, T_nominal, oxidation_type=oxidation_type)) * 1000
    return {
        'T_samples': T_samples,
        't_samples': t_samples,
        'x_nm': x_samples_nm,
        'x_nominal_nm': x_nominal_nm,
        'mean': x_samples_nm.mean(),
        'std': x_samples_nm.std(),
        'cv_pct': x_samples_nm.std() / x_samples_nm.mean() * 100,
        'p_3sigma_low':  x_nominal_nm - 3 * x_samples_nm.std(),
        'p_3sigma_high': x_nominal_nm + 3 * x_samples_nm.std(),
        'n_samples': n_samples
    }

def monte_carlo_junction_depth(T_nominal=1000, t_nominal_sec=3600, Cs_nominal=1e20,
                                Nb=1e15, dopant='Boron', T_sigma_pct=1.5,
                                t_sigma_pct=2.0, Cs_sigma_pct=5.0, n_samples=5000, seed=99):
    rng = np.random.default_rng(seed)
    T_samples  = np.clip(rng.normal(T_nominal, T_nominal * T_sigma_pct / 100, n_samples), 700, 1200)
    t_samples  = np.clip(rng.normal(t_nominal_sec, t_nominal_sec * t_sigma_pct / 100, n_samples), 1, None)
    Cs_samples = np.clip(rng.normal(Cs_nominal, Cs_nominal * Cs_sigma_pct / 100, n_samples), 1e18, 1e22)
    xj_samples = np.array([
        erfc_junction_depth(Cs, Nb, diffusion_coefficient(dopant, T), t) * 1e4
        for T, t, Cs in zip(T_samples, t_samples, Cs_samples)
    ])
    xj_nominal = erfc_junction_depth(
        Cs_nominal, Nb, diffusion_coefficient(dopant, T_nominal), t_nominal_sec
    ) * 1e4
    return {
        'T_samples': T_samples,
        't_samples': t_samples,
        'xj_um': xj_samples,
        'xj_nominal': xj_nominal,
        'mean': xj_samples.mean(),
        'std': xj_samples.std(),
        'cv_pct': xj_samples.std() / xj_samples.mean() * 100,
        'n_samples': n_samples
    }

def monte_carlo_depletion_width(Na_nominal=1e16, Nd_nominal=1e16, Na_sigma_pct=5.0,
                                 Nd_sigma_pct=5.0, T_K=300, n_samples=5000, seed=77):
    rng = np.random.default_rng(seed)
    Na_samples = np.clip(rng.normal(Na_nominal, Na_nominal * Na_sigma_pct / 100, n_samples), 1e13, 1e20)
    Nd_samples = np.clip(rng.normal(Nd_nominal, Nd_nominal * Nd_sigma_pct / 100, n_samples), 1e13, 1e20)
    W_samples   = np.array([
        depletion_widths(Na, Nd, 0, T_K)[2] * 1e4
        for Na, Nd in zip(Na_samples, Nd_samples)
    ])
    Vbi_samples = np.array([
        built_in_voltage(Na, Nd, T_K)
        for Na, Nd in zip(Na_samples, Nd_samples)
    ])
    _, _, W_nominal, Vbi_nominal = depletion_widths(Na_nominal, Nd_nominal, 0, T_K)
    return {
        'Na_samples': Na_samples,
        'Nd_samples': Nd_samples,
        'W_um': W_samples,
        'Vbi': Vbi_samples,
        'W_nominal': W_nominal * 1e4,
        'Vbi_nominal': Vbi_nominal,
        'W_mean': W_samples.mean(),
        'W_std': W_samples.std(),
        'Vbi_mean': Vbi_samples.mean(),
        'Vbi_std': Vbi_samples.std(),
        'n_samples': n_samples
    }

def sensitivity_oxide_vs_temperature(T_range=None, t_hr=2.0, oxidation_type='dry'):
    if T_range is None:
        T_range = np.linspace(850, 1150, 60)
    x_nm = np.array([
        float(deal_grove_thickness(t_hr, T, oxidation_type=oxidation_type)) * 1000
        for T in T_range
    ])
    return T_range, x_nm

def sensitivity_junction_vs_temperature(T_range=None, t_sec=3600, Cs=1e20, Nb=1e15, dopant='Boron'):
    if T_range is None:
        T_range = np.linspace(850, 1150, 60)
    xj_um = np.array([
        erfc_junction_depth(Cs, Nb, diffusion_coefficient(dopant, T), t_sec) * 1e4
        for T in T_range
    ])
    return T_range, xj_um

def plot_process_variation(mc_oxide, mc_junction, mc_depletion, save_path=None):
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    fig.suptitle('Process Variation Study - Monte Carlo Simulation',
                 fontsize=14, fontweight='bold')

    ax = axes[0, 0]
    data = mc_oxide['x_nm']
    ax.hist(data, bins=80, density=True, color='steelblue', alpha=0.7,
            edgecolor='white', linewidth=0.3)
    xfit = np.linspace(data.min(), data.max(), 300)
    ax.plot(xfit, norm.pdf(xfit, data.mean(), data.std()), 'r-', linewidth=2.5, label='Gaussian fit')
    ax.axvline(mc_oxide['x_nominal_nm'], color='black', linewidth=2, linestyle='--',
               label=f"Nominal={mc_oxide['x_nominal_nm']:.2f} nm")
    ax.axvline(data.mean() - 3*data.std(), color='orange', linestyle=':', linewidth=1.5, label='+-3sigma')
    ax.axvline(data.mean() + 3*data.std(), color='orange', linestyle=':', linewidth=1.5)
    ax.set_xlabel('Oxide Thickness [nm]')
    ax.set_ylabel('Probability Density')
    ax.set_title(f'Oxide Thickness\nmean={data.mean():.2f} std={data.std():.2f} nm  CV={mc_oxide["cv_pct"]:.2f}%')
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    ax = axes[0, 1]
    data = mc_junction['xj_um']
    ax.hist(data, bins=80, density=True, color='tomato', alpha=0.7,
            edgecolor='white', linewidth=0.3)
    xfit = np.linspace(data.min(), data.max(), 300)
    ax.plot(xfit, norm.pdf(xfit, data.mean(), data.std()), 'k-', linewidth=2.5)
    ax.axvline(mc_junction['xj_nominal'], color='black', linewidth=2, linestyle='--',
               label=f"Nominal={mc_junction['xj_nominal']:.4f} um")
    ax.set_xlabel('Junction Depth [um]')
    ax.set_ylabel('Probability Density')
    ax.set_title(f'Junction Depth\nmean={data.mean():.4f} std={data.std():.4f} um  CV={mc_junction["cv_pct"]:.2f}%')
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    ax = axes[0, 2]
    data = mc_depletion['W_um']
    ax.hist(data, bins=80, density=True, color='mediumseagreen', alpha=0.7,
            edgecolor='white', linewidth=0.3)
    xfit = np.linspace(data.min(), data.max(), 300)
    ax.plot(xfit, norm.pdf(xfit, data.mean(), data.std()), 'k-', linewidth=2.5)
    ax.axvline(mc_depletion['W_nominal'], color='black', linewidth=2, linestyle='--',
               label=f"Nominal={mc_depletion['W_nominal']:.4f} um")
    ax.set_xlabel('Depletion Width [um]')
    ax.set_ylabel('Probability Density')
    ax.set_title(f'Depletion Width\nmean={data.mean():.4f} std={data.std():.4f} um')
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    ax = axes[1, 0]
    T_range, x_nm = sensitivity_oxide_vs_temperature()
    ax.plot(T_range, x_nm, 'b-', linewidth=2.5, label='Dry oxide')
    T_range2, x_nm2 = sensitivity_oxide_vs_temperature(oxidation_type='wet')
    ax.plot(T_range2, x_nm2, 'r--', linewidth=2.5, label='Wet oxide')
    ax.set_xlabel('Temperature [C]')
    ax.set_ylabel('Oxide Thickness [nm]')
    ax.set_title('Sensitivity: Oxide vs Temperature (t=2hr)')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    ax = axes[1, 1]
    for dopant, clr in zip(['Boron', 'Phosphorus', 'Arsenic'], ['blue', 'red', 'green']):
        T_r, xj = sensitivity_junction_vs_temperature(dopant=dopant)
        ax.plot(T_r, xj, color=clr, linewidth=2, label=dopant)
    ax.set_xlabel('Temperature [C]')
    ax.set_ylabel('Junction Depth xj [um]')
    ax.set_title('Sensitivity: Junction Depth vs Temperature')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    ax = axes[1, 2]
    sc = ax.scatter(
        mc_depletion['Na_samples'] / 1e16,
        mc_depletion['Vbi'],
        c=mc_depletion['W_um'],
        cmap='plasma', alpha=0.3, s=5
    )
    plt.colorbar(sc, ax=ax, label='W [um]')
    ax.set_xlabel('Na [x1e16 cm-3]')
    ax.set_ylabel('Built-in Voltage Vbi [V]')
    ax.set_title('Vbi vs Na (Monte Carlo scatter)')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[OK] Process variation plot saved: {save_path}")
    plt.show()

def print_variation_summary(mc_oxide, mc_junction, mc_depletion):
    print(f"\n{'='*70}")
    print(f"  PROCESS VARIATION SUMMARY - Monte Carlo ({mc_oxide['n_samples']} samples)")
    print(f"{'='*70}")
    print(f"\n  OXIDE THICKNESS")
    print(f"    Nominal        : {mc_oxide['x_nominal_nm']:.3f} nm")
    print(f"    Mean +/- std   : {mc_oxide['mean']:.3f} +/- {mc_oxide['std']:.3f} nm")
    print(f"    CV (std/mean)  : {mc_oxide['cv_pct']:.2f}%")
    print(f"    3-sigma range  : [{mc_oxide['mean'] - 3*mc_oxide['std']:.3f}, "
          f"{mc_oxide['mean'] + 3*mc_oxide['std']:.3f}] nm")
    print(f"\n  JUNCTION DEPTH")
    print(f"    Nominal        : {mc_junction['xj_nominal']:.4f} um")
    print(f"    Mean +/- std   : {mc_junction['mean']:.4f} +/- {mc_junction['std']:.4f} um")
    print(f"    CV (std/mean)  : {mc_junction['cv_pct']:.2f}%")
    print(f"\n  DEPLETION WIDTH")
    print(f"    Nominal        : {mc_depletion['W_nominal']:.4f} um")
    print(f"    Mean +/- std   : {mc_depletion['W_mean']:.4f} +/- {mc_depletion['W_std']:.4f} um")
    print(f"    Vbi            : {mc_depletion['Vbi_mean']:.4f} +/- {mc_depletion['Vbi_std']:.4f} V")
    print(f"{'='*70}\n")

if __name__ == '__main__':
    print("Running Process Variation Study...")
    mc_oxide    = monte_carlo_oxide_growth(n_samples=5000)
    mc_junction = monte_carlo_junction_depth(n_samples=5000)
    mc_dep      = monte_carlo_depletion_width(n_samples=5000)
    print_variation_summary(mc_oxide, mc_junction, mc_dep)
    plot_process_variation(mc_oxide, mc_junction, mc_dep,
                           save_path='../plots/process_variation.png')

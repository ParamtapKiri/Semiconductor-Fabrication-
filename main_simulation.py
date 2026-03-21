"""
MAIN SIMULATION RUNNER
========================
Semiconductor Fabrication Process Simulation
Master's Project

Runs all modules in sequence and generates:
1. Oxide growth plots
2. Doping profile plots
3. PN junction plots
4. Process variation study
5. Complete simulation report (CSV)

Usage:
    python main_simulation.py
"""

import os
import sys
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for batch runs
import matplotlib.pyplot as plt

# Ensure modules are importable
sys.path.append(os.path.join(os.path.dirname(__file__), 'modules'))

from modules.oxide_growth      import (simulate_oxide_growth, plot_oxide_growth,
                                        print_summary_table)
from modules.doping_profiles   import (simulate_diffusion_temperature,
                                        simulate_implant_dose_effect,
                                        plot_doping_profiles,
                                        print_doping_summary)
from modules.pn_junction       import (simulate_junction_formation,
                                        simulate_temperature_effect,
                                        plot_junction, plot_iv_temperature_effect,
                                        print_junction_summary,
                                        built_in_voltage, depletion_widths,
                                        saturation_current_density)
from modules.process_variation import (monte_carlo_oxide_growth,
                                        monte_carlo_junction_depth,
                                        monte_carlo_depletion_width,
                                        plot_process_variation,
                                        print_variation_summary)


# ─────────────────────────────────────────────────────────────────────────────
# SETUP
# ─────────────────────────────────────────────────────────────────────────────

def setup_directories():
    """Create output directories if they don't exist."""
    for d in ['plots', 'results']:
        os.makedirs(d, exist_ok=True)
    print("[✓] Output directories ready: plots/, results/")


def banner(title):
    """Print a section banner."""
    print(f"\n{'═'*65}")
    print(f"  {title}")
    print(f"{'═'*65}")


# ─────────────────────────────────────────────────────────────────────────────
# MODULE RUNNERS
# ─────────────────────────────────────────────────────────────────────────────

def run_oxide_growth():
    banner("MODULE 1: OXIDE GROWTH SIMULATION")
    all_params = {}

    for ox_type in ['dry', 'wet']:
        results, params = simulate_oxide_growth(
            temperatures=[900, 1000, 1100],
            t_max_hr=5,
            oxidation_type=ox_type
        )
        print_summary_table(params, ox_type)
        plot_oxide_growth(results, params, ox_type,
                          save_path=f'plots/oxide_growth_{ox_type}.png')
        all_params[ox_type] = params

    # Save results to CSV
    rows = []
    for ox_type, params in all_params.items():
        for T, p in params.items():
            rows.append({'oxidation_type': ox_type, 'temperature_C': T,
                         'A_um': p['A'], 'B_um2hr': p['B'], 'B_over_A_umhr': p['B/A']})
    df = pd.DataFrame(rows)
    df.to_csv('results/oxide_growth_constants.csv', index=False)
    print("[✓] Saved: results/oxide_growth_constants.csv")
    return df


def run_doping_profiles():
    banner("MODULE 2: DOPING PROFILE SIMULATION")

    results_erfc = simulate_diffusion_temperature(
        dopant='Boron', Cs=1e20,
        temperatures=[900, 1000, 1100],
        t_sec=3600, Nb=1e15
    )
    results_gaussian = simulate_implant_dose_effect(
        dopant='Phosphorus',
        doses=[1e12, 1e13, 1e14, 1e15],
        T_celsius=1000, t_sec=1800, Nb=1e15
    )
    print_doping_summary(results_erfc, results_gaussian)
    plot_doping_profiles(results_erfc, results_gaussian,
                         save_path='plots/doping_profiles.png')

    # Save junction depths to CSV
    rows = []
    for T, r in results_erfc.items():
        rows.append({'temperature_C': T, 'D_cm2s': r['D'],
                     'xj_um': r['xj_um'], 'Ld_um': r['Ld_um']})
    df = pd.DataFrame(rows)
    df.to_csv('results/junction_depths_erfc.csv', index=False)
    print("[✓] Saved: results/junction_depths_erfc.csv")
    return df


def run_pn_junction():
    banner("MODULE 3: PN JUNCTION FORMATION")

    # Main junction diagram
    plot_junction(Na=1e16, Nd=1e16, V_applied=0, T_K=300,
                  save_path='plots/pn_junction_profiles.png')

    # Doping concentration sweep
    results_doping = simulate_junction_formation(
        Na_list=[1e15, 1e16, 1e17], Nd=1e16
    )
    print_junction_summary(results_doping)

    # Temperature sweep on I-V
    results_temp = simulate_temperature_effect(
        Na=1e16, Nd=1e16,
        temperatures=[250, 300, 350, 400]
    )
    plot_iv_temperature_effect(results_temp, save_path='plots/iv_temperature.png')

    # Save junction parameters
    rows = []
    for Na, r in results_doping.items():
        rows.append({
            'Na_cm3': Na, 'Nd_cm3': 1e16,
            'Vbi_V': r['Vbi'],
            'xp_um': r['xp'] * 1e4,
            'xn_um': r['xn'] * 1e4,
            'W_um':  r['W'] * 1e4,
            'Emax_kVcm': abs(r['E_max']) / 1e3,
            'J0_Acm2': r['J0']
        })
    df = pd.DataFrame(rows)
    df.to_csv('results/pn_junction_params.csv', index=False)
    print("[✓] Saved: results/pn_junction_params.csv")
    return df


def run_process_variation():
    banner("MODULE 4: PROCESS VARIATION STUDY")

    print("  Running Monte Carlo simulations (n=5000 each)...")
    t0 = time.time()

    mc_oxide    = monte_carlo_oxide_growth(n_samples=5000)
    mc_junction = monte_carlo_junction_depth(n_samples=5000)
    mc_dep      = monte_carlo_depletion_width(n_samples=5000)

    print(f"  Monte Carlo completed in {time.time()-t0:.2f}s")
    print_variation_summary(mc_oxide, mc_junction, mc_dep)
    plot_process_variation(mc_oxide, mc_junction, mc_dep,
                           save_path='plots/process_variation.png')

    # Save MC distributions
    df = pd.DataFrame({
        'oxide_thickness_nm': mc_oxide['x_nm'],
        'junction_depth_um':  mc_junction['xj_um'],
        'depletion_width_um': mc_dep['W_um'],
        'built_in_voltage_V': mc_dep['Vbi']
    })
    df.to_csv('results/monte_carlo_distributions.csv', index=False)
    print("[✓] Saved: results/monte_carlo_distributions.csv")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# COMBINED SUMMARY PLOT
# ─────────────────────────────────────────────────────────────────────────────

def plot_full_process_flow():
    """
    Create a combined figure showing the full fabrication process flow:
    Oxidation → Doping → Junction Formation
    """
    from modules.oxide_growth    import deal_grove_thickness
    from modules.doping_profiles import (erfc_profile, diffusion_coefficient,
                                          erfc_junction_depth)
    from modules.pn_junction     import (electric_field_profile,
                                          potential_profile, depletion_widths,
                                          built_in_voltage)

    fig = plt.figure(figsize=(18, 14))
    fig.suptitle('Complete Semiconductor Fabrication Process Simulation',
                 fontsize=16, fontweight='bold', y=0.98)

    gs = fig.add_gridspec(3, 3, hspace=0.45, wspace=0.38)

    # ── Row 1: Oxide Growth ────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    for T, clr in zip([900, 1000, 1100], ['#4a9eff', '#ff6b35', '#ff2d55']):
        t_arr = np.linspace(0, 5, 200)
        x_nm  = deal_grove_thickness(t_arr, T, oxidation_type='dry') * 1000
        ax1.plot(t_arr, x_nm, color=clr, linewidth=2, label=f'{T}°C')
    ax1.set_xlabel('Time [hr]'); ax1.set_ylabel('Thickness [nm]')
    ax1.set_title('① Oxide Growth\n(Deal-Grove Model)', fontsize=11)
    ax1.legend(fontsize=7); ax1.grid(True, alpha=0.3)

    ax2 = fig.add_subplot(gs[0, 1])
    t_arr = np.linspace(0, 5, 200)
    for ox_type, clr, ls in zip(['dry', 'wet'], ['blue', 'red'], ['-', '--']):
        x_nm = deal_grove_thickness(t_arr, 1000, oxidation_type=ox_type) * 1000
        ax2.plot(t_arr, x_nm, color=clr, linestyle=ls, linewidth=2.5,
                 label=f'{ox_type.capitalize()} @ 1000°C')
    ax2.set_xlabel('Time [hr]'); ax2.set_ylabel('Thickness [nm]')
    ax2.set_title('① Dry vs Wet Oxidation\n(1000°C)', fontsize=11)
    ax2.legend(fontsize=9); ax2.grid(True, alpha=0.3)

    ax3 = fig.add_subplot(gs[0, 2])
    temps_arr = np.linspace(900, 1100, 40)
    for ox_type, clr in zip(['dry', 'wet'], ['navy', 'crimson']):
        x_final = [deal_grove_thickness(2.0, T, oxidation_type=ox_type) * 1000
                   for T in temps_arr]
        ax3.plot(temps_arr, x_final, color=clr, linewidth=2.5, label=f'{ox_type.capitalize()}')
    ax3.set_xlabel('Temperature [°C]'); ax3.set_ylabel('Thickness [nm]')
    ax3.set_title('① Temperature Sensitivity\n(t=2hr)', fontsize=11)
    ax3.legend(fontsize=9); ax3.grid(True, alpha=0.3)

    # ── Row 2: Doping Profiles ─────────────────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 0])
    x_cm = np.linspace(1e-8, 3e-4, 1000)
    for T, clr in zip([900, 1000, 1100], ['#4a9eff', '#ff6b35', '#ff2d55']):
        D = diffusion_coefficient('Boron', T)
        N = erfc_profile(x_cm, 1e20, D, 3600)
        ax4.semilogy(x_cm * 1e4, np.maximum(N, 1e10), color=clr, linewidth=2, label=f'{T}°C')
    ax4.axhline(1e15, color='black', linestyle='--', linewidth=1.5, label='Nb=1e15')
    ax4.set_xlabel('Depth [µm]'); ax4.set_ylabel('Conc. [cm⁻³]')
    ax4.set_title('② Boron Diffusion Profile\n(ERFC Model)', fontsize=11)
    ax4.legend(fontsize=7); ax4.grid(True, alpha=0.3, which='both')
    ax4.set_ylim([1e13, 1e21])

    ax5 = fig.add_subplot(gs[1, 1])
    from modules.doping_profiles import gaussian_profile
    for Q, clr in zip([1e12, 1e13, 1e14], ['green', 'blue', 'red']):
        N = gaussian_profile(x_cm, Q, 0.14e-4, 0.04e-4)
        ax5.semilogy(x_cm * 1e4, np.maximum(N, 1e8), color=clr, linewidth=2,
                     label=f'Q={Q:.0e}')
    ax5.axhline(1e15, color='black', linestyle='--', linewidth=1.5)
    ax5.set_xlabel('Depth [µm]'); ax5.set_ylabel('Conc. [cm⁻³]')
    ax5.set_title('② Gaussian Implant Profile\n(Phosphorus)', fontsize=11)
    ax5.legend(fontsize=7); ax5.grid(True, alpha=0.3, which='both')

    ax6 = fig.add_subplot(gs[1, 2])
    T_r = np.linspace(900, 1100, 40)
    for dop, clr in zip(['Boron', 'Phosphorus', 'Arsenic'], ['blue', 'red', 'green']):
        xj_arr = [erfc_junction_depth(1e20, 1e15,
                   diffusion_coefficient(dop, T), 3600) * 1e4 for T in T_r]
        ax6.plot(T_r, xj_arr, color=clr, linewidth=2, label=dop)
    ax6.set_xlabel('Temperature [°C]'); ax6.set_ylabel('xj [µm]')
    ax6.set_title('② Junction Depth vs Temperature', fontsize=11)
    ax6.legend(fontsize=9); ax6.grid(True, alpha=0.3)

    # ── Row 3: PN Junction ─────────────────────────────────────────────────
    ax7 = fig.add_subplot(gs[2, 0])
    x_E, E, E_max, _ = electric_field_profile(1e16, 1e16, 0, 300)
    ax7.plot(x_E * 1e4, E / 1e3, 'darkorange', linewidth=2.5)
    ax7.fill_between(x_E * 1e4, E / 1e3, 0, alpha=0.2, color='orange')
    ax7.axvline(0, color='gray', linestyle='--')
    ax7.set_xlabel('Position [µm]'); ax7.set_ylabel('E-field [kV/cm]')
    ax7.set_title('③ Electric Field Profile\n(PN Junction @ 0V)', fontsize=11)
    ax7.grid(True, alpha=0.3)

    ax8 = fig.add_subplot(gs[2, 1])
    x_phi, phi, Vbi = potential_profile(1e16, 1e16, 0, 300)
    ax8.plot(x_phi * 1e4, phi, 'green', linewidth=2.5)
    ax8.axhline(0,   color='blue', linestyle='--', linewidth=1, alpha=0.6)
    ax8.axhline(Vbi, color='red',  linestyle='--', linewidth=1, alpha=0.6,
                label=f'Vbi={Vbi:.3f}V')
    ax8.set_xlabel('Position [µm]'); ax8.set_ylabel('Potential [V]')
    ax8.set_title('③ Electrostatic Potential\n(Na=Nd=1e16 cm⁻³)', fontsize=11)
    ax8.legend(fontsize=8); ax8.grid(True, alpha=0.3)

    ax9 = fig.add_subplot(gs[2, 2])
    from modules.pn_junction import diode_current
    V_iv = np.linspace(-3, 0.7, 500)
    for T, clr in zip([250, 300, 350, 400], ['#4a9eff', '#ff6b35', '#ff2d55', '#9b59b6']):
        I = diode_current(V_iv, 1e16, 1e16, T)
        ax9.semilogy(V_iv, np.abs(I), color=clr, linewidth=2, label=f'{T}K')
    ax9.set_xlabel('Voltage [V]'); ax9.set_ylabel('|I| [A]')
    ax9.set_title('③ I-V Characteristics\n(Temperature Effect)', fontsize=11)
    ax9.legend(fontsize=8); ax9.grid(True, alpha=0.3, which='both')

    plt.savefig('plots/full_process_summary.png', dpi=150, bbox_inches='tight')
    print("[✓] Saved: plots/full_process_summary.png")
    plt.close()


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("\n" + "★"*65)
    print("  SEMICONDUCTOR FABRICATION PROCESS SIMULATION")
    print("  Masters Project — Full Simulation Run")
    print("★"*65)

    setup_directories()
    t_start = time.time()

    # Run all modules
    df_oxide    = run_oxide_growth()
    df_doping   = run_doping_profiles()
    df_junction = run_pn_junction()
    df_mc       = run_process_variation()

    # Combined summary figure
    banner("GENERATING FULL PROCESS SUMMARY FIGURE")
    plot_full_process_flow()

    total_time = time.time() - t_start
    print(f"\n{'★'*65}")
    print(f"  ALL SIMULATIONS COMPLETE  ({total_time:.1f}s total)")
    print(f"{'★'*65}")
    print(f"\n  Generated files:")
    print(f"    plots/oxide_growth_dry.png")
    print(f"    plots/oxide_growth_wet.png")
    print(f"    plots/doping_profiles.png")
    print(f"    plots/pn_junction_profiles.png")
    print(f"    plots/iv_temperature.png")
    print(f"    plots/process_variation.png")
    print(f"    plots/full_process_summary.png")
    print(f"    results/oxide_growth_constants.csv")
    print(f"    results/junction_depths_erfc.csv")
    print(f"    results/pn_junction_params.csv")
    print(f"    results/monte_carlo_distributions.csv\n")


if __name__ == '__main__':
    main()
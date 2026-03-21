import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

k_B = 8.617e-5

DRY_PARAMS = {
    'A': {'A0': 0.0165, 'Ea': 2.0},
    'B': {'A0': 386.0,  'Ea': 1.23},
}

WET_PARAMS = {
    'A': {'A0': 0.0026,  'Ea': 2.05},
    'B': {'A0': 3.86e6,  'Ea': 0.78},
}

def arrhenius(param_dict, T_K):
    return param_dict['A0'] * np.exp(-param_dict['Ea'] / (k_B * T_K))

def compute_deal_grove_constants(T_celsius, oxidation_type='dry'):
    T_K = T_celsius + 273.15
    if oxidation_type == 'dry':
        params = DRY_PARAMS
    elif oxidation_type == 'wet':
        params = WET_PARAMS
    else:
        raise ValueError("oxidation_type must be 'dry' or 'wet'")
    A = arrhenius(params['A'], T_K)
    B = arrhenius(params['B'], T_K)
    return A, B

def deal_grove_thickness(t_hr, T_celsius, xi_um=0.0, oxidation_type='dry'):
    A, B = compute_deal_grove_constants(T_celsius, oxidation_type)
    tau = (xi_um**2 + A * xi_um) / B
    x_um = (-A + np.sqrt(A**2 + 4 * B * (t_hr + tau))) / 2
    return x_um

def oxide_growth_rate(x_um, A, B):
    return B / (2 * x_um + A)

def linear_rate(A, B):
    return B / A

def parabolic_rate(B):
    return B

def simulate_oxide_growth(temperatures=[900, 1000, 1100], t_max_hr=5,
                           n_points=500, oxidation_type='dry', xi_um=0.0):
    t = np.linspace(0, t_max_hr, n_points)
    results = {}
    params = {}
    for T in temperatures:
        A, B = compute_deal_grove_constants(T, oxidation_type)
        x = deal_grove_thickness(t, T, xi_um, oxidation_type)
        results[T] = (t, x)
        params[T] = {'A': A, 'B': B, 'B/A': B/A}
    return results, params

def plot_oxide_growth(results, params, oxidation_type='dry', save_path=None):
    temperatures = list(results.keys())
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle(f'Deal-Grove Oxide Growth Model - {oxidation_type.upper()} Oxidation',
                 fontsize=14, fontweight='bold')
    colors = plt.cm.plasma(np.linspace(0.2, 0.85, len(temperatures)))

    ax1 = axes[0]
    for i, T in enumerate(temperatures):
        t, x = results[T]
        ax1.plot(t, x * 1000, color=colors[i], linewidth=2,
                 label=f'{T}C  (B/A={params[T]["B/A"]:.3f} um/hr)')
    ax1.set_xlabel('Time [hours]'); ax1.set_ylabel('Oxide Thickness [nm]')
    ax1.set_title('Oxide Thickness vs Time')
    ax1.legend(fontsize=8); ax1.grid(True, alpha=0.3)
    ax1.set_xlim(left=0); ax1.set_ylim(bottom=0)

    ax2 = axes[1]
    x_range = np.linspace(0.001, 0.5, 300)
    for i, T in enumerate(temperatures):
        A, B = params[T]['A'], params[T]['B']
        rate = oxide_growth_rate(x_range, A, B)
        ax2.plot(x_range * 1000, rate * 1000, color=colors[i], linewidth=2, label=f'{T}C')
    ax2.set_xlabel('Oxide Thickness [nm]'); ax2.set_ylabel('Growth Rate [nm/hr]')
    ax2.set_title('Growth Rate vs Thickness')
    ax2.legend(fontsize=8); ax2.grid(True, alpha=0.3)

    ax3 = axes[2]
    T_range = np.array(temperatures) + 273.15
    B_over_A = [params[T]['B/A'] for T in temperatures]
    B_vals   = [params[T]['B'] for T in temperatures]
    inv_T = 1000 / T_range
    ax3.semilogy(inv_T, B_over_A, 'o-', color='crimson', linewidth=2, markersize=7, label='B/A (Linear rate)')
    ax3.semilogy(inv_T, B_vals, 's--', color='steelblue', linewidth=2, markersize=7, label='B (Parabolic rate)')
    ax3.set_xlabel('1000/T [1/K]'); ax3.set_ylabel('Rate Constant')
    ax3.set_title('Arrhenius Plot')
    ax3.legend(fontsize=9); ax3.grid(True, alpha=0.3, which='both')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[OK] Oxide growth plot saved: {save_path}")
    plt.show()

def print_summary_table(params, oxidation_type):
    print(f"\n{'='*65}")
    print(f"  DEAL-GROVE CONSTANTS - {oxidation_type.upper()} OXIDATION")
    print(f"{'='*65}")
    print(f"  {'Temp (C)':<12} {'A (um)':<12} {'B (um2/hr)':<14} {'B/A (um/hr)':<14}")
    print(f"  {'-'*50}")
    for T, p in params.items():
        print(f"  {T:<12} {p['A']:<12.5f} {p['B']:<14.5f} {p['B/A']:<14.5f}")
    print(f"{'='*65}\n")

if __name__ == '__main__':
    print("Running Oxide Growth Simulation...")
    for ox_type in ['dry', 'wet']:
        results, params = simulate_oxide_growth(temperatures=[900, 1000, 1100],
                                                 t_max_hr=5, oxidation_type=ox_type)
        print_summary_table(params, ox_type)
        plot_oxide_growth(results, params, ox_type,
                          save_path=f'../plots/oxide_growth_{ox_type}.png')

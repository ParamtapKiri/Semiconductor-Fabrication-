import numpy as np
import matplotlib.pyplot as plt

q      = 1.602e-19
eps0   = 8.854e-14
eps_Si = 11.7
eps    = eps_Si * eps0
k_B    = 8.617e-5
Dp_300 = 13.0
Dn_300 = 25.0
tau_p  = 1e-6
tau_n  = 1e-6

def intrinsic_concentration(T_K):
    Eg = 1.17 - (4.73e-4 * T_K**2) / (T_K + 636)
    return 3.87e16 * (T_K**1.5) * np.exp(-Eg / (2 * k_B * T_K))

def thermal_voltage(T_K):
    return k_B * T_K

def built_in_voltage(Na, Nd, T_K=300):
    ni  = intrinsic_concentration(T_K)
    Vt  = thermal_voltage(T_K)
    Vbi = Vt * np.log(Na * Nd / ni**2)
    return max(Vbi, 0.0)

def depletion_widths(Na, Nd, V_applied=0, T_K=300):
    Vbi   = built_in_voltage(Na, Nd, T_K)
    V_eff = Vbi - V_applied
    if V_eff <= 0:
        return 0, 0, 0, Vbi
    xp = np.sqrt(2 * eps * V_eff * Nd / (q * Na * (Na + Nd)))
    xn = np.sqrt(2 * eps * V_eff * Na / (q * Nd * (Na + Nd)))
    W  = xp + xn
    return xp, xn, W, Vbi

def electric_field_profile(Na, Nd, V_applied=0, T_K=300, n_points=1000):
    xp, xn, W, Vbi = depletion_widths(Na, Nd, V_applied, T_K)
    if W == 0:
        return np.array([0]), np.array([0]), 0, Vbi
    E_max = -q * Nd * xn / eps
    x = np.linspace(-xp * 1.5, xn * 1.5, n_points)
    E = np.zeros_like(x)
    mask_p = (x >= -xp) & (x <= 0)
    E[mask_p] = -q * Na / eps * (x[mask_p] + xp)
    mask_n = (x > 0) & (x <= xn)
    E[mask_n] = q * Nd / eps * (x[mask_n] - xn)
    return x, E, E_max, Vbi

def potential_profile(Na, Nd, V_applied=0, T_K=300, n_points=1000):
    xp, xn, W, Vbi = depletion_widths(Na, Nd, V_applied, T_K)
    if W == 0:
        return np.array([-1e-4, 0, 1e-4]), np.array([0, 0, 0]), Vbi
    x = np.linspace(-xp * 1.5, xn * 1.5, n_points)
    phi = np.zeros_like(x)
    mask_p = (x >= -xp) & (x <= 0)
    phi[mask_p] = q * Na / (2 * eps) * (x[mask_p] + xp)**2
    mask_n = (x > 0) & (x <= xn)
    phi[mask_n] = Vbi - q * Nd / (2 * eps) * (x[mask_n] - xn)**2
    phi[x > xn] = Vbi
    return x, phi, Vbi

def charge_density_profile(Na, Nd, V_applied=0, T_K=300, n_points=1000):
    xp, xn, W, Vbi = depletion_widths(Na, Nd, V_applied, T_K)
    x   = np.linspace(-xp * 1.5, xn * 1.5, n_points)
    rho = np.zeros_like(x)
    rho[(x >= -xp) & (x < 0)]  = -q * Na
    rho[(x >= 0)   & (x <= xn)] = +q * Nd
    return x, rho

def saturation_current_density(Na, Nd, T_K=300):
    ni     = intrinsic_concentration(T_K)
    Dp     = Dp_300 * (300 / T_K)**1.5
    Dn     = Dn_300 * (300 / T_K)**1.5
    Lp     = np.sqrt(Dp * tau_p)
    Ln     = np.sqrt(Dn * tau_n)
    return q * ni**2 * (Dp / (Lp * Nd) + Dn / (Ln * Na))

def diode_current(V, Na, Nd, T_K=300, ideality=1.0, area_cm2=1e-4):
    Vt = thermal_voltage(T_K)
    J0 = saturation_current_density(Na, Nd, T_K)
    I0 = J0 * area_cm2
    return I0 * (np.exp(V / (ideality * Vt)) - 1)

def junction_capacitance(Na, Nd, V_range, T_K=300, area_cm2=1e-4):
    C = []
    for V in V_range:
        xp, xn, W, Vbi = depletion_widths(Na, Nd, V, T_K)
        C.append(eps * area_cm2 / W if W > 0 else np.inf)
    return np.array(C)

def simulate_junction_formation(Na_list=[1e15, 1e16, 1e17], Nd=1e16, T_K=300, V_range=None):
    if V_range is None:
        V_range = np.linspace(-5, 0.65, 500)
    results = {}
    for Na in Na_list:
        xp, xn, W, Vbi = depletion_widths(Na, Nd, 0, T_K)
        _, E, E_max, _ = electric_field_profile(Na, Nd, 0, T_K)
        I  = diode_current(V_range, Na, Nd, T_K)
        Cj = junction_capacitance(Na, Nd, V_range, T_K)
        J0 = saturation_current_density(Na, Nd, T_K)
        results[Na] = {'xp': xp, 'xn': xn, 'W': W, 'Vbi': Vbi,
                       'E_max': E_max, 'J0': J0, 'V': V_range, 'I': I, 'Cj': Cj}
    return results

def simulate_temperature_effect(Na=1e16, Nd=1e16, temperatures=[250, 300, 350, 400], V_range=None):
    if V_range is None:
        V_range = np.linspace(-2, 0.65, 500)
    results = {}
    for T in temperatures:
        Vbi = built_in_voltage(Na, Nd, T)
        I   = diode_current(V_range, Na, Nd, T)
        J0  = saturation_current_density(Na, Nd, T)
        ni  = intrinsic_concentration(T)
        results[T] = {'V': V_range, 'I': I, 'Vbi': Vbi, 'J0': J0, 'ni': ni}
    return results

def plot_junction(Na=1e16, Nd=1e16, V_applied=0, T_K=300, save_path=None):
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    fig.suptitle(f'PN Junction | Na={Na:.1e}, Nd={Nd:.1e} | T={T_K}K | V={V_applied}V',
                 fontsize=13, fontweight='bold')
    xp, xn, W, Vbi = depletion_widths(Na, Nd, V_applied, T_K)

    ax1 = axes[0, 0]
    x_rho, rho = charge_density_profile(Na, Nd, V_applied, T_K)
    ax1.plot(x_rho * 1e4, rho / q, color='purple', linewidth=2)
    ax1.axhline(0, color='black', linewidth=0.8)
    ax1.axvline(0, color='gray', linestyle='--', linewidth=1)
    ax1.fill_between(x_rho * 1e4, rho / q, 0, where=(x_rho >= -xp) & (x_rho <= 0), alpha=0.3, color='blue')
    ax1.fill_between(x_rho * 1e4, rho / q, 0, where=(x_rho >= 0) & (x_rho <= xn), alpha=0.3, color='red')
    ax1.set_xlabel('Position [um]'); ax1.set_ylabel('Charge Density [cm-3]')
    ax1.set_title('Space Charge Density'); ax1.grid(True, alpha=0.3)

    ax2 = axes[0, 1]
    x_E, E, E_max, _ = electric_field_profile(Na, Nd, V_applied, T_K)
    ax2.plot(x_E * 1e4, E / 1e3, color='darkorange', linewidth=2)
    ax2.fill_between(x_E * 1e4, E / 1e3, 0, alpha=0.2, color='orange')
    ax2.axvline(0, color='gray', linestyle='--')
    ax2.set_xlabel('Position [um]'); ax2.set_ylabel('Electric Field [kV/cm]')
    ax2.set_title(f'Electric Field  |Emax|={abs(E_max)/1e3:.2f} kV/cm')
    ax2.grid(True, alpha=0.3)

    ax3 = axes[1, 0]
    x_phi, phi, _ = potential_profile(Na, Nd, V_applied, T_K)
    ax3.plot(x_phi * 1e4, phi, color='green', linewidth=2)
    ax3.axhline(Vbi, color='red', linestyle='--', linewidth=1, alpha=0.6, label=f'Vbi={Vbi:.3f}V')
    ax3.axvline(0, color='gray', linestyle='--')
    ax3.set_xlabel('Position [um]'); ax3.set_ylabel('Potential [V]')
    ax3.set_title(f'Electrostatic Potential  Vbi={Vbi:.3f}V')
    ax3.legend(fontsize=8); ax3.grid(True, alpha=0.3)

    ax4 = axes[1, 1]
    V_iv = np.linspace(-5, 0.7, 1000)
    I_iv = diode_current(V_iv, Na, Nd, T_K)
    ax4.semilogy(V_iv, np.abs(I_iv), color='steelblue', linewidth=2)
    ax4.set_xlabel('Voltage [V]'); ax4.set_ylabel('|Current| [A]')
    ax4.set_title('Diode I-V Characteristic')
    ax4.grid(True, alpha=0.3, which='both')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[OK] Junction plot saved: {save_path}")
    plt.show()

def plot_iv_temperature_effect(results_temp, save_path=None):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle('Temperature Effect on PN Junction I-V', fontsize=14, fontweight='bold')
    temps  = list(results_temp.keys())
    colors = plt.cm.inferno(np.linspace(0.2, 0.85, len(temps)))
    ax1, ax2 = axes
    for i, T in enumerate(temps):
        r = results_temp[T]
        mask = r['V'] >= -0.1
        ax1.plot(r['V'][mask], r['I'][mask] * 1e3, color=colors[i], linewidth=2, label=f'T={T}K')
        ax2.semilogy(r['V'], np.abs(r['I']), color=colors[i], linewidth=2,
                     label=f'T={T}K | J0={r["J0"]:.2e}')
    ax1.set_xlabel('Voltage [V]'); ax1.set_ylabel('Current [mA]')
    ax1.set_title('Forward I-V (Linear)'); ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3); ax1.set_xlim([-0.1, 0.7])
    ax2.set_xlabel('Voltage [V]'); ax2.set_ylabel('|Current| [A]')
    ax2.set_title('I-V Characteristic (Log Scale)'); ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3, which='both')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[OK] I-V temperature plot saved: {save_path}")
    plt.show()

def print_junction_summary(results):
    print(f"\n{'='*80}")
    print(f"  PN JUNCTION PARAMETERS")
    print(f"{'='*80}")
    print(f"  {'Na (cm-3)':<14} {'Vbi (V)':<10} {'xp (um)':<10} {'xn (um)':<10} {'W (um)':<10} {'|Emax| kV/cm':<14} {'J0 (A/cm2)'}")
    print(f"  {'-'*75}")
    for Na, r in results.items():
        print(f"  {Na:<14.2e} {r['Vbi']:<10.4f} {r['xp']*1e4:<10.4f} {r['xn']*1e4:<10.4f} "
              f"{r['W']*1e4:<10.4f} {abs(r['E_max'])/1e3:<14.3f} {r['J0']:.3e}")
    print(f"{'='*80}\n")

if __name__ == '__main__':
    print("Running PN Junction Simulation...")
    plot_junction(Na=1e16, Nd=1e16, V_applied=0, T_K=300,
                  save_path='../plots/pn_junction_profiles.png')
    results_doping = simulate_junction_formation(Na_list=[1e15, 1e16, 1e17], Nd=1e16)
    print_junction_summary(results_doping)
    results_temp = simulate_temperature_effect(Na=1e16, Nd=1e16, temperatures=[250, 300, 350, 400])
    plot_iv_temperature_effect(results_temp, save_path='../plots/iv_temperature.png')

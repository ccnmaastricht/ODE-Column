import torch
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpecFromSubplotSpec
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.cm as cm
import matplotlib.colors as mcolors

from src.brain_network import BrainNetwork
from src.utils.paths import config_path, models_path, results_path, data_path



def compute_wsi_and_divt(firing_rates, winner_idx, dt=1e-3, divt_threshold=0.1, divt_window=0.025):

    fr_results = torch.Tensor(3, 3000, firing_rates.shape[1], 2)
    fr_results[0, :, :, :] = firing_rates[500:3500, :, [0, 8]]  # layer 2/3e
    fr_results[1, :, :, :] = firing_rates[500:3500, :, [4, 12]]  # layer 5e
    fr_results[2, :, :, :] = firing_rates[500:3500, :, [6, 14]]  # layer 6e

    divt_window = int(round(divt_window / dt))  # convert from seconds to time steps

    wsi_results = torch.zeros((fr_results.shape[0], fr_results.shape[2]))
    divt_results = torch.zeros((fr_results.shape[0], fr_results.shape[2]))

    for i_layer in range(fr_results.shape[0]):
        for i_coh in range(0, fr_results.shape[2]):
            winner_column = fr_results[i_layer, :, i_coh, winner_idx]
            loser_column = fr_results[i_layer, :, i_coh, (1 - winner_idx)]

            # Compute WSI (winner-selectivity index)
            wsi = (winner_column - loser_column) / (winner_column + loser_column)
            wsi_mean = torch.mean(wsi)
            wsi_results[i_layer, i_coh] = wsi_mean

            # Compute divergence time
            max_diff = torch.max(torch.abs(fr_results[i_layer, :, :, 0] - fr_results[i_layer, :, :, 1]))  # max difference of all coherence levels
            abs_difference = torch.abs(winner_column - loser_column)

            for t_i in range(len(abs_difference) - divt_window):
                fr_window = abs_difference[t_i:t_i+divt_window]
                if torch.all(fr_window > max_diff * divt_threshold):
                    divt_results[i_layer, i_coh] = t_i * dt
                    break

    # Ensure non-negative divergence timings (happens when trajectories never intersect and thus never diverge)
    divt_results = torch.clamp(divt_results, min=0.0)
    return wsi_results, divt_results

def plot_divt(divt_results):

    linewidth_mean = 2.0
    x = np.arange(3)

    mean_divt = torch.mean(divt_results, dim=1)
    sd_divt = torch.std(divt_results, dim=1)

    plt.plot(mean_divt, color='black', marker='o', markersize=linewidth_mean*2, linewidth=linewidth_mean)
    plt.errorbar(np.arange(3), mean_divt, yerr=sd_divt, ecolor='black', elinewidth=linewidth_mean,
                         capthick=linewidth_mean, capsize=linewidth_mean*3, barsabove=True)

    # Plotting per coherence level (rainbow)
    colors = plt.get_cmap('rainbow', divt_results.shape[1])
    for i_coh in range(0, divt_results.shape[1]):
        color = colors(i_coh)
        plt.plot(divt_results[:, i_coh], color=color, zorder=1)

    plt.grid(True, linestyle="--", alpha=0.5)
    plt.show()

def compute_divt_empirical_fit(divt_results):

    # ==============================================================================
    # 1. LOAD EMPIRICAL DATA & ASSIGN TO LAYERS
    # ==============================================================================
    # Load the pre-extracted per-unit depth and discrimination times
    df = pd.read_csv(data_path('depth_disc_points.csv'))

    # Drop any NaN values in disc or depth
    df = df.dropna(subset=['depth', 'disc'])

    # Define anatomical laminar depth boundaries for PMd (in mm)
    def assign_layer(depth):
        if 0.15 <= depth <= 1.2:
            return 'L2/3'
        elif 1.35 <= depth <= 1.65:
            return 'L5'
        elif 1.8 <= depth <= 2.40:
            return 'L6'
        return np.nan

    df['layer'] = df['depth'].apply(assign_layer)
    df_clean = df.dropna(subset=['layer'])

    # Compute empirical mean, SEM, and unit count per layer
    layer_order = ['L2/3', 'L5', 'L6']
    emp_stats = df_clean.groupby('layer')['disc'].agg(
        mean='mean',
        std='std',
        count='count'
    ).reindex(layer_order)

    emp_stats['sem'] = emp_stats['std'] / np.sqrt(emp_stats['count'])

    print("--- Empirical Data per Layer ---")
    print(emp_stats[['mean', 'sem', 'count']])

    # ==============================================================================
    # 2. INPUT: YOUR MODEL'S AVERAGE DISCRIMINATION TIMES (ms)
    # ==============================================================================
    mean_divt = torch.mean(divt_results, dim=1)

    model_disc = {
        'L2/3': mean_divt[0].item() * 1000,
        'L5': mean_divt[1].item() * 1000,
        'L6': mean_divt[2].item() * 1000
    }

    # Convert model outputs to aligned numpy array
    T_model = np.array([model_disc[l] for l in layer_order])
    T_emp = emp_stats['mean'].values
    sem_emp = emp_stats['sem'].values

    # ==============================================================================
    # 3. FIT OPTIMAL AFFERENT DELAY (t0) VIA LEAST SQUARES
    # ==============================================================================
    # Analytical minimum MSE: t0 = mean(T_emp - T_model)
    t_0 = np.mean(T_emp - T_model)

    # Model predictions after adding sensory afferent delay
    T_pred = T_model + t_0

    # ==============================================================================
    # 4. EVALUATE GOODNESS-OF-FIT & RELATIVE DELAYS
    # ==============================================================================
    residuals = T_pred - T_emp
    rmse = np.sqrt(np.mean(residuals ** 2))
    chi2 = np.sum((residuals / sem_emp) ** 2)

    print("\n--- Model Fit Results ---")
    print(f"Optimal afferent delay (t0) : {t_0:.1f} ms")
    print(f"Root Mean Square Error (RMSE): {rmse:.2f} ms")
    print(f"Chi-squared (chi^2, dof=2)   : {chi2:.2f}")

    print("\n--- Relative Laminar Delays (relative to L2/3) ---")
    print(f"Empirical ΔT(L5 - L2/3)  : {T_emp[1] - T_emp[0]:.1f} ms")
    print(f"Model ΔT(L5 - L2/3)      : {T_model[1] - T_model[0]:.1f} ms")
    print(f"Empirical ΔT(L6 - L2/3)  : {T_emp[2] - T_emp[0]:.1f} ms")
    print(f"Model ΔT(L6 - L2/3)      : {T_model[2] - T_model[0]:.1f} ms")

    # ==============================================================================
    # 5. VISUALIZATION
    # ==============================================================================
    x = np.arange(len(layer_order))
    width = 0.35

    fig, ax = plt.subplots(figsize=(5.5, 4))

    # Empirical bars with SEM whiskers
    ax.bar(x - width / 2, T_emp, width, yerr=sem_emp, capsize=5,
           label='Empirical (PMd)', color='#4C72B0', alpha=0.9)

    # Fitted model bars
    ax.bar(x + width / 2, T_pred, width,
           label=f'Model ($T_{{model}} + t_0$, $t_0$={t_0:.0f}ms)',
           color='#DD8452', alpha=0.9)

    ax.set_xticks(x)
    ax.set_xticklabels(layer_order, fontsize=11, fontweight='bold')
    ax.set_ylabel('Discrimination Time (ms)', fontsize=11)
    ax.set_ylim(0, max(T_emp.max(), T_pred.max()) * 1.25)
    ax.legend(frameon=True, fontsize=9)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    plt.show()



def plot_firing_rates_per_layer(network):

    winner_input = 35.
    coherences = torch.tensor([1., 2., 3., 4., 5., 6., 7., 8., 9., 10.])

    # Discrimination time
    for winner_idx in [0, 1]:

        inputs = []
        for i, coherence in enumerate(coherences):
            if winner_idx == 0:  # column A wins
                muA = winner_input
                muB = muA - coherence
            elif winner_idx == 1:  # column B wins
                muB = winner_input
                muA = muB - coherence
            inputs.append([muA, muB])

        inputs = torch.tensor(inputs)
        resting_state = network.run(torch.zeros_like(inputs))
        output = network.run(inputs, reset_state=False)

        membrane_potential = output[:, :, 16:32]
        adaptation = output[:, :, 32:]
        firing_rates = network.dynamics.compute_firing_rate(membrane_potential - adaptation)

        # Compute WSI and divergence timing
        wsi, divt = compute_wsi_and_divt(firing_rates, winner_idx)

        if winner_idx == 0:
            compute_divt_empirical_fit(divt)
            plot_divt(divt)

            # Plot
            firing_rates = firing_rates.detach().numpy()

            colors = plt.get_cmap('rainbow', len(inputs))
            pop_labels = ['L23e', 'L23i', 'L4e', 'L4i', 'L5e', 'L5i', 'L6e', 'L6i']

            fig, axes = plt.subplots(4, 2, figsize=(8, 8))
            axes = axes.flatten()

            for pop in range(8):
                for sample in range(len(inputs)):
                    axes[pop].plot(
                        firing_rates[:, sample, pop],
                        color=colors(sample)
                    )
                    axes[pop].plot(
                        firing_rates[:, sample, pop + 8],
                        color=colors(sample),
                        linestyle='--'
                    )

                axes[pop].set_title(f'Population {pop_labels[pop]}')
                axes[pop].set_xlabel('Time')
                axes[pop].set_ylabel('Firing rate')

            plt.tight_layout()
            plt.show()




if __name__ == '__main__':

    network_path = models_path('wta_pmd', f'wta_pmd_1.pt')
    network = BrainNetwork.load(network_path)

    plot_firing_rates_per_layer(network)

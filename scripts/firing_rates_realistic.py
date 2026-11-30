import torch
from src.brain_network import BrainNetwork
from src.utils.paths import config_path
import numpy as np
from scipy.special import lambertw

torch.set_default_dtype(torch.float64)

def invert_rate(r, gain, threshold, d):
    r = np.asarray(r, dtype=float)
    R = d * r
    arg = -R * np.exp(-R)
    s = np.where(
        np.isclose(R, 1.0),
        0.0,
        np.where(R < 1.0,
                 R + lambertw(arg, k=-1).real,
                 R + lambertw(arg, k=0).real),
    )
    u = s / d
    return (u + threshold) / gain



AREA = 'mt'



if AREA == 'pmd':
    target_firing_rates = torch.tensor([[
        0.014, 0.227, 0.0, 0.0, 0.017, 0.248, 0.100, 0.655
    ]])

    model_config_path = config_path('pmd_wta_params.toml')
    general_config_path = config_path('general_params_agranular.toml')

    network = BrainNetwork.from_toml(model_config_path, general_config_path)
    network.add_area('pmd', 1)

elif AREA == 'mt':
    target_firing_rates = torch.tensor([[
        0.223, 1.669, 4.958, 2.634, 0.199, 4.266, 0.0005, 3.755
    ]])

    model_config_path = config_path('wta_params.toml')
    general_config_path = config_path('general_params_wta.toml')

    network = BrainNetwork.from_toml(model_config_path, general_config_path)
    network.add_area('mt', 1)


l23e_scale = 0.5 / 1000.0
network.connections[f'recurrent_{AREA}_{AREA}'].weights[0::8, :] *= l23e_scale

network.finalize()
network.constrain_weights()


# Compute optimal background weights
x_target = invert_rate(target_firing_rates, gain=network.gain, threshold=network.threshold, d=network.noise_factor)
target_current = x_target / network.resistance
target_total_drive = target_current / network.synapse_time_constant[:, :8]

drive_rec_target = network.dynamics._compute_currents(0.0, target_firing_rates, ext_input=None, input_windows=None)
target_bg_drive = target_total_drive - drive_rec_target

target_bg_weights = target_bg_drive / 8.0
target_bg_synapse_counts = target_bg_weights / 0.0878
target_bg_synapse_counts[:, 0] = target_bg_synapse_counts[:, 0] / l23e_scale
print(target_bg_synapse_counts)


# Eigenvalues check
dtype = next(network.parameters()).dtype   # or connection.W.dtype
state0 = torch.cat([x_target, target_current], dim=1).to(dtype)
bg = target_bg_drive.reshape(-1)

def step(state):
    n = len(state[0]) // 2
    V = state[:, :n]
    I = state[:, n:]

    # 1. rate from membrane potential, using YOUR forward function
    r = network.dynamics.compute_firing_rate(V.reshape(1, -1))  # shape (1, n)
    r[:, 2], r[:, 3] = 0.0, 0.0

    # 2. recurrent drive from those rates, using YOUR drive code
    rec = network.dynamics._compute_currents(
        0.0, r, ext_input=None, input_windows=None
    )                                                   # shape (1, n)

    total_drive = rec.reshape(-1) + bg

    # 3. the two derivatives, copied from your dynamics
    dV = (-V + I * network.resistance.reshape(-1)) / network.membrane_time_constant.reshape(-1)
    dI = -I / network.synapse_time_constant[:, :8].reshape(-1) + total_drive
    return torch.cat((dV, dI), dim=1)

J = torch.autograd.functional.jacobian(step, torch.cat((x_target, target_current), dim=1))
J = J.reshape(16, 16)                                  # or state0.numel(), state0.numel()
print(J.shape)                                         # torch.Size([16, 16])

eig, vec = torch.linalg.eig(J)
i = eig.real.argmax()
print(eig.real.max())
print(vec[:, i].abs())


# Test
target_bg_reshape = (target_bg_drive / 8.0).reshape(-1, 1)
bg_check = torch.full((1, 1), 8.0, dtype=target_bg_reshape.dtype) @ target_bg_reshape.T
total = drive_rec_target + bg_check
delta_I = -(target_current) / network.synapse_time_constant[:, :8] + total
print(delta_I)

delta_x = -x_target + target_current * network.resistance
print(delta_x)

fr_test = network.dynamics.compute_firing_rate(x_target)
print(fr_test)

import numpy as np
import matplotlib.pyplot as plt
import pennylane as qml
import matplotlib.animation as animation

# To generate the plots in the paper, modify "params" and "N".

params = [
    # {"alpha": 0.0, "beta": 0.00},
    # {"alpha": 0.0, "beta": 0.001},
    # {"alpha": 0.0, "beta": 0.002},
    {"alpha": 0.2, "beta": 0.003},
]

all_results = []

for param_set in params:
    N = 4
    dt = 1 / 44100
    T = 0.16
    steps = int(T / dt)
    endpoint_damping_factor = 10.0
    alpha = param_set["alpha"]
    beta = param_set["beta"]

    # Metadata
    param_result = {
        "alpha": alpha,
        "beta": beta,
        "norms_history": [],
        "velocity_history": [],
        "position_history": []
    }

    # String initial condition (pluck)
    x0 = N // 3
    A = 1.0
    v_initial = np.zeros(N)
    nu_initial = np.zeros(N)
    for i in range(N):
        if i <= x0:
            nu_initial[i] = A * (i / x0)
        else:
            nu_initial[i] = A * (1 - (i - x0) / (N - 1 - x0))

    # Construct Q matrix
    spring_stiffness_factor = 25000.0
    beta_scaled = beta / spring_stiffness_factor
    q0 = spring_stiffness_factor * (1 + 1 / np.sqrt(3)) / 2
    q1 = -1 * spring_stiffness_factor
    q2 = spring_stiffness_factor * (1 - 1 / np.sqrt(3)) / 2

    # Define masses
    masses = np.random.uniform(1.0, 1.0, size=N)
    M = np.diag(masses)
    M_sqrt = np.diag(np.sqrt(masses))
    M_inv_sqrt = np.diag(1 / np.sqrt(masses))

    # Construct Q
    num_interactions = 2
    Q_base = np.zeros((N, N + num_interactions))
    for i in range(N):
        Q_base[i, i] = q0
        Q_base[i, i + 1] = q1
        Q_base[i, i + 2] = q2

    Q = M_inv_sqrt @ Q_base

    K = Q @ Q.T
    dim1 = N
    dim2 = N + num_interactions
    total_dim = dim1 + dim2

    H_0_top = np.hstack([np.zeros((dim1, dim1)), 1j * Q])
    H_0_bottom = np.hstack([-1j * Q.T, np.zeros((dim2, dim2))])
    H_0 = np.vstack([H_0_top, H_0_bottom])
    print("H0 Hermitian:", np.allclose(H_0, H_0.conj().T))

    M_inv = np.linalg.inv(M)

    Gamma = alpha * M + beta_scaled * K
    Gamma[0, 0] += endpoint_damping_factor * M[0, 0]
    Gamma[-1, -1] += endpoint_damping_factor * M[-1, -1]

    D_top = np.hstack([M_inv_sqrt @ Gamma @ M_inv_sqrt, np.zeros((dim1, dim2))])
    D_bottom = np.zeros((dim2, total_dim))
    D = np.vstack([D_top, D_bottom])
    print("D Hermitian:", np.allclose(D, D.conj().T))

    H_dilated = np.block([[H_0, 1j * D],
                          [1j * D, -H_0]])

    # Initial state
    psi_undamped = np.concatenate([v_initial, Q.T @ nu_initial])
    psi_undamped_normalized = psi_undamped / np.linalg.norm(psi_undamped)
    psi_dilated = np.concatenate([psi_undamped_normalized,
                                  psi_undamped_normalized]) / np.sqrt(2)

    # PennyLane setup
    state_dim = len(psi_dilated)
    num_qubits = int(np.ceil(np.log2(state_dim)))
    print(f"\nNumber of required qubits: {num_qubits}")
    total_dim = 2 ** num_qubits

    # Pad the initial state
    psi_padded = np.zeros(total_dim, dtype=complex)
    psi_padded[:state_dim] = psi_dilated
    psi_padded = psi_padded / np.linalg.norm(psi_padded)

    # Pad the Hamiltonian
    H_padded = np.zeros((total_dim, total_dim), dtype=complex)
    H_padded[:H_dilated.shape[0], :H_dilated.shape[1]] = H_dilated

    # Create device and QNode
    dev = qml.device("default.qubit", wires=num_qubits)


    @qml.qnode(dev)
    def time_evolution_circuit(time):
        qml.StatePrep(psi_padded, wires=range(num_qubits))
        U_total = qml.math.expm(-1j * time * H_padded)
        qml.QubitUnitary(U_total, wires=range(num_qubits))
        return qml.state()


    print(f"Simulating {steps} time steps for alpha={alpha}, beta={beta}...")

    for step in range(steps):
        current_state = time_evolution_circuit(step * dt)

        system_dim = state_dim // 2
        psi_current = current_state[:system_dim]
        current_norm = np.linalg.norm(psi_current)
        param_result["norms_history"].append(current_norm)

        v = psi_current[:N].real
        z = psi_current[N:].real
        u = np.linalg.lstsq(Q.T, z)[0]

        param_result["velocity_history"].append(v)
        param_result["position_history"].append(u)

        if step % 500 == 0:
            print(f"  Step {step}/{steps} completed")

    param_result["velocity_history"] = np.array(param_result["velocity_history"])
    param_result["position_history"] = np.array(param_result["position_history"])
    param_result["norms_history"] = np.array(param_result["norms_history"])

    all_results.append(param_result)

last_result = all_results[-1]
velocity_history = last_result["velocity_history"]
position_history = last_result["position_history"]
time_steps = np.arange(len(velocity_history)) * dt

colors = ['b', 'r', 'g', 'm']
linestyles = ['-', '--', '-.', ':']

window_duration = 0.02
window_size = int(window_duration / dt)
center_time = 0.03
center_sample = int(center_time / dt)

print(f"Window parameters:")
print(f"  Window duration: {window_duration * 1000:.1f} ms")
print(f"  Window size: {window_size} samples")
print(f"  Center time: {center_time:.3f} s")
print(f"  Center sample: {center_sample}")
print(f"  Frequency resolution: {1 / window_duration:.1f} Hz")

fft_times = [0.01, 0.05, 0.09, 0.13]
fig_fft, ax_fft = plt.subplots(figsize=(7, 5))

result = all_results[-1]
avg_velocity = np.mean(result["velocity_history"], axis=1)

colors = ['b', 'r', 'g', 'm']

for T, color in zip(fft_times, colors):

    center_sample = int(T / dt)
    start_idx = center_sample - window_size // 2
    end_idx = start_idx + window_size
    window = np.hanning(window_size)
    segment = avg_velocity[start_idx:end_idx] * window

    fft_vals = np.fft.fft(segment)
    fft_mag = np.abs(fft_vals)
    freq = np.fft.fftfreq(window_size, d=dt)

    mask = freq >= 0

    ax_fft.plot(
        freq[mask],
        fft_mag[mask],
        color=color,
        linewidth=2,
        label=f"T = {T:.2f} s"
    )

ax_fft.set_xlabel("Frequency (Hz)")
ax_fft.set_ylabel("Amplitude")
ax_fft.set_title(
    f"Frequency Spectrum over Time"
)
ax_fft.set_xlim([0, min(5000, 1/(2*dt))])
ax_fft.set_yscale("log")
ax_fft.grid(True, which="both", alpha=0.3)
ax_fft.legend()


colors_lines = ['b-', 'r-', 'g-', 'm-']
fig_norm, ax_norm = plt.subplots(figsize=(7, 5))

for i, result in enumerate(all_results):
    time_array = np.arange(len(result["norms_history"])) * dt
    label = f"α={result['alpha']}, β={result['beta']}"
    ax_norm.plot(time_array, result["norms_history"],
                     colors_lines[i], ls=linestyles[i], linewidth=2, label=label)

ax_norm.set_ylim(0.05, 1)
ax_norm.set_yscale('log')
ax_norm.set_xlabel('Time (s)')
ax_norm.set_ylabel('State Norm')
ax_norm.set_title('State Norm Decay for Different β')
ax_norm.grid(True, alpha=0.3)
ax_norm.legend()

fig_pos, ax_pos = plt.subplots(figsize=(7, 5))

line2, = ax_pos.plot([], [], 'r-', linewidth=2)
ax_pos.set_xlim(0, N - 1)
ax_pos.set_ylim(position_history.min()*1.1, position_history.max()*1.1)
ax_pos.set_xlabel('Atom index')
ax_pos.set_ylabel('Displacement')
ax_pos.set_title('Vibrating String Animation')
ax_pos.grid(True, alpha=0.3)
ax_pos.axhline(0, color='k', linestyle=':', alpha=0.5)

time_text2 = ax_pos.text(
    0.02, 0.95, '', transform=ax_pos.transAxes, fontsize=10,
    bbox=dict(boxstyle="round", facecolor="white", alpha=0.8)
)


def animate(frame):
    if frame < len(position_history):
        line2.set_data(range(N), position_history[frame])
        time_text2.set_text(
            f'Time: {frame*dt:.4f}s\nFrame: {frame}/{len(position_history)}'
        )
    return line2, time_text2


ani = animation.FuncAnimation(
    fig_pos, animate,
    frames=len(position_history),
    interval=20, blit=True, repeat=True
)


fig_vel, ax_vel = plt.subplots(figsize=(7, 5))

mass_to_track = N // 2
ax_vel.plot(time_steps, velocity_history[:, mass_to_track],
            'b-', linewidth=2)

ax_vel.set_xlabel('Time (s)')
ax_vel.set_ylabel(f'Velocity of Mass {mass_to_track}')
ax_vel.set_title('Velocity of Single Mass Over Time')
ax_vel.grid(True, alpha=0.3)

plt.show()

print(f"\nKey dimensions summary:")
print(f"  N (masses): {N}")
print(f"  Q matrix: {Q.shape}")
print(f"  Dilated state dim: {state_dim}")
print(f"  Required qubits: {num_qubits}")

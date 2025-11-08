import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch as pytorch

# Optional: initialize NN parameters from gen_u.py for a good starting point
try:
    import gen_u as nn_init
    INIT_FROM_GEN_U = True
except Exception:
    INIT_FROM_GEN_U = False


def softplus_positive(x):
    return pytorch.nn.functional.softplus(x) + 1e-6


def lorenz_f_torch(s, phi):
    x, y, z = s[..., 0], s[..., 1], s[..., 2]
    sigma, rho, beta = phi
    dx = sigma * (y - x)
    dy = x * (rho - z) - y
    dz = x * y - beta * z
    return pytorch.stack([dx, dy, dz], dim=-1)


def rk4_step_torch(s, phi, dt):
    k1 = lorenz_f_torch(s, phi)
    k2 = lorenz_f_torch(s + 0.5 * dt * k1, phi)
    k3 = lorenz_f_torch(s + 0.5 * dt * k2, phi)
    k4 = lorenz_f_torch(s + dt * k3, phi)
    return s + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


def forward_simulate_states(s0, phi, dt, T):
    states = [s0]
    s = s0
    for _ in range(T - 1):
        s = rk4_step_torch(s, phi, dt)
        states.append(s)
    return pytorch.stack(states, dim=0)


def nn_measurement(s, W1, b1, W2, b2):
    h = pytorch.tanh(s @ W1 + b1)
    u = (h @ W2) + b2
    return u.squeeze(-1)


def main():
    df = pd.read_csv("lorenz_with_u.csv")
    t = df["t"].values
    X = df[["x", "y", "z"]].values
    u_obs = df["u"].values

    dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.01

    # Downsample for speed if desired
    stride = 5
    t = t[::stride]
    X = X[::stride]
    u_obs = u_obs[::stride]
    T = len(t)
    split_idx = int(0.7 * T)

    device = pytorch.device("cpu")

    # Parameters to learn (positive via softplus)
    sigma_raw = pytorch.tensor(10.0, dtype=pytorch.float32, requires_grad=True, device=device)
    rho_raw = pytorch.tensor(28.0, dtype=pytorch.float32, requires_grad=True, device=device)
    beta_raw = pytorch.tensor(8.0 / 3.0, dtype=pytorch.float32, requires_grad=True, device=device)

    # Neural network parameters
    H = 8
    if INIT_FROM_GEN_U:
        W1 = pytorch.tensor(nn_init.W1, dtype=pytorch.float32, device=device, requires_grad=True)
        b1 = pytorch.tensor(nn_init.b1, dtype=pytorch.float32, device=device, requires_grad=True)
        W2 = pytorch.tensor(nn_init.W2.reshape(-1, 1), dtype=pytorch.float32, device=device, requires_grad=True)
        b2 = pytorch.tensor(nn_init.b2, dtype=pytorch.float32, device=device, requires_grad=True)
    else:
        pytorch.manual_seed(0)
        W1 = pytorch.randn((3, H), dtype=pytorch.float32, device=device) * 0.1; W1.requires_grad_()
        b1 = pytorch.zeros((H,), dtype=pytorch.float32, device=device); b1.requires_grad_()
        W2 = pytorch.randn((H, 1), dtype=pytorch.float32, device=device) * 0.1; W2.requires_grad_()
        b2 = pytorch.zeros((), dtype=pytorch.float32, device=device); b2.requires_grad_()

    # Initial state from first sample (can also be learned if needed)
    s0 = pytorch.tensor(X[0], dtype=pytorch.float32, device=device)

    # Optimizer
    params = [sigma_raw, rho_raw, beta_raw, W1, b1, W2, b2]
    opt = pytorch.optim.Adam(params, lr=1e-2)

    u_train = pytorch.tensor(u_obs[:split_idx], dtype=pytorch.float32, device=device)
    num_epochs = 10

    for epoch in range(num_epochs):
        opt.zero_grad()

        sigma = softplus_positive(sigma_raw)
        rho = softplus_positive(rho_raw)
        beta = softplus_positive(beta_raw)
        phi = pytorch.stack([sigma, rho, beta])

        states = forward_simulate_states(s0, phi, dt, split_idx)
        u_hat = nn_measurement(states, W1, b1, W2, b2)

        loss_mse = pytorch.mean((u_hat - u_train) ** 2)
        # Small regularization to keep parameters reasonable
        reg = 1e-6 * (W1.pow(2).sum() + b1.pow(2).sum() + W2.pow(2).sum() + b2.pow(2))
        loss = loss_mse + reg

        loss.backward()
        opt.step()

        if (epoch + 1) % 50 == 0:
            print(f"Epoch {epoch+1:4d}  loss={loss.item():.6f}  mse={loss_mse.item():.6f}  sigma={sigma.item():.4f} rho={rho.item():.4f} beta={beta.item():.4f}")

    # Final learned parameters
    sigma = softplus_positive(sigma_raw).item()
    rho = softplus_positive(rho_raw).item()
    beta = softplus_positive(beta_raw).item()
    print(f"Learned parameters: sigma={sigma:.6f}, rho={rho:.6f}, beta={beta:.6f}")

    # Evaluate on train and test
    with pytorch.no_grad():
        phi_final = pytorch.tensor([sigma, rho, beta], dtype=pytorch.float32, device=device)

        # Train rollout
        states_train = forward_simulate_states(s0, phi_final, dt, split_idx)
        u_hat_train = nn_measurement(states_train, W1, b1, W2, b2).cpu().numpy()

        # Test rollout starts from last train state
        s0_test = states_train[-1]
        T_test = T - split_idx
        states_test = forward_simulate_states(s0_test, phi_final, dt, T_test)
        u_hat_test = nn_measurement(states_test, W1, b1, W2, b2).cpu().numpy()

    # Plot train fit
    plt.figure()
    plt.plot(t[:split_idx], u_obs[:split_idx], label="u_obs (train)")
    plt.plot(t[:split_idx], u_hat_train, label="u_hat (opt train)", alpha=0.8)
    plt.legend(); plt.title("Train observation fit"); plt.xlabel("t"); plt.ylabel("u")
    plt.tight_layout()

    # Plot test fit
    plt.figure()
    plt.plot(t[split_idx:], u_obs[split_idx:], label="u_obs (test)")
    plt.plot(t[split_idx:], u_hat_test, label="u_hat (opt test)", alpha=0.8)
    plt.legend(); plt.title("Test observation fit"); plt.xlabel("t"); plt.ylabel("u")
    plt.tight_layout()

    plt.show()


if __name__ == "__main__":
    main()



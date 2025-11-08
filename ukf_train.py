import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Ground-truth signal provider: u_true(t) = sin(t)
import true_u

df = pd.read_csv("lorenz_with_u.csv")
t = df['t'].values
X = df[['x','y','z']].values
# Use ground-truth u as sin(t) regardless of what's in the CSV
u_obs = true_u.u_true_of_t(t)

# If t is uniform, dt is constant:
dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.01

# (Optional) downsample to speed up first runs
stride = 5  # try 5 or 10 if it's slow; set to 1 later
t = t[::stride]
X = X[::stride]
u_obs = u_obs[::stride]
T = len(t)
split_idx = int(0.7 * T)

# ----------------- Lorenz dynamics (fixed params) -----------------
def lorenz_f(s, phi):
    sigma, rho, beta = phi
    x, y, z = s
    dx = sigma * (y - x)
    dy = x * (rho - z) - y
    dz = x * y - beta * z
    return np.array([dx, dy, dz], dtype=float)

def rk4_step(s, phi, dt):
    k1 = lorenz_f(s, phi)
    k2 = lorenz_f(s + 0.5*dt*k1, phi)
    k3 = lorenz_f(s + 0.5*dt*k2, phi)
    k4 = lorenz_f(s + dt*k3, phi)
    return s + (dt/6.0)*(k1 + 2*k2 + 2*k3 + k4)

def discrete_F_numeric(s, phi, dt, eps=1e-5):
    """Numerical Jacobian F_ss = d s_{k+1} / d s_k for RK4 with params phi."""
    s0 = s.astype(float)
    g0 = rk4_step(s0, phi, dt)
    F = np.zeros((3,3), dtype=float)
    for i in range(3):
        ds = np.zeros(3); ds[i] = eps
        g1 = rk4_step(s0 + ds, phi, dt)
        F[:, i] = (g1 - g0) / eps
    return F

def discrete_F_sphi_numeric(s, phi, dt, eps=1e-5):
    """Numerical cross-Jacobian F_sphi = d s_{k+1} / d phi for RK4."""
    s0 = s.astype(float)
    phi0 = phi.astype(float)
    g0 = rk4_step(s0, phi0, dt)
    J = np.zeros((3,3), dtype=float)
    for i in range(3):
        dphi = np.zeros(3); dphi[i] = eps
        g1 = rk4_step(s0, phi0 + dphi, dt)
        J[:, i] = (g1 - g0) / eps
    return J

# ----------------- Measurement NN parameterization (packed theta) -----------------
H = 8
theta_len = 3*H + H + H + 1

def pack_theta(W1, b1, W2, b2):
    return np.concatenate([W1.reshape(-1), b1.reshape(-1), W2.reshape(-1), np.array([b2])])

def unpack_theta(theta):
    off = 0
    W1 = theta[off:off+3*H].reshape(3, H); off += 3*H
    b1 = theta[off:off+H];                 off += H
    W2 = theta[off:off+H];                 off += H
    b2 = theta[off];
    return W1, b1, W2, b2

def meas_u_with_theta(s, theta):
    W1, b1, W2, b2 = unpack_theta(theta)
    h = np.tanh(s @ W1 + b1)
    return float(h @ W2 + b2)

def H_s_analytic_with_theta(s, theta):
    W1, b1, W2, b2 = unpack_theta(theta)
    a = s @ W1 + b1
    tanh_a = np.tanh(a)
    sech2 = 1.0 - tanh_a**2
    grad = W1 @ (W2 * sech2)
    return grad.reshape(1, 3)

def hx_aug(x_aug):
    s = x_aug[0:3]
    theta = x_aug[6:6+theta_len]
    return np.array([meas_u_with_theta(s, theta)])

def H_aug_numeric(x_aug, eps=1e-5):
    y0 = hx_aug(x_aug)
    H = np.zeros((1, x_aug.shape[0]))
    for i in range(x_aug.shape[0]):
        dx = np.zeros_like(x_aug); dx[i] = eps
        y1 = hx_aug(x_aug + dx)
        H[:, i] = (y1 - y0) / eps
    return H

# ----------------- Kalman optimizer training (70%): estimate s, phi, theta -----------------
s_init = X[0].astype(float)
phi_init = np.array([10.0, 28.0, 8.0/3.0], dtype=float)

# Initialize NN parameters randomly (no dependence on gen_u)
rng = np.random.default_rng(123)
W1_init = rng.normal(0, 0.3, size=(3, H))
b1_init = rng.normal(0, 0.3, size=(H,))
W2_init = rng.normal(0, 0.3, size=(H,))
b2_init = rng.normal(0, 0.3, size=())
theta_init = pack_theta(W1_init, b1_init, W2_init, b2_init)

x = np.zeros(3 + 3 + theta_len, dtype=float)
x[0:3] = s_init
x[3:6] = phi_init
x[6:6+theta_len] = theta_init

P = np.eye(x.shape[0]) * 1e-2
P[3:6, 3:6] = np.eye(3) * 1.0
P[6:, 6:] = np.eye(theta_len) * 0.5

Q = np.eye(x.shape[0]) * 1e-8
Q[0:3,0:3] = np.eye(3) * 1e-5
Q[3:6,3:6] = np.eye(3) * 1e-6
Q[6:,6:] = np.eye(theta_len) * 1e-6

R = np.array([[max(1e-4, np.var(u_obs[:split_idx])*0.01)]], dtype=float)

u_hat_train = np.zeros(split_idx)
phi_traj = np.zeros((split_idx, 3))

I = np.eye(x.shape[0])
for k in range(split_idx):
    s = x[0:3]
    phi = x[3:6]
    theta = x[6:6+theta_len]

    # Predict
    s_pred = rk4_step(s, phi, dt)
    F_ss = discrete_F_numeric(s, phi, dt)
    F_sphi = discrete_F_sphi_numeric(s, phi, dt)
    F_top = np.hstack([F_ss, F_sphi, np.zeros((3, theta_len))])
    F_mid = np.hstack([np.zeros((3,3)), np.eye(3), np.zeros((3, theta_len))])
    F_bot = np.hstack([np.zeros((theta_len,3)), np.zeros((theta_len,3)), np.eye(theta_len)])
    F_aug = np.vstack([F_top, F_mid, F_bot])
    x_pred = x.copy()
    x_pred[0:3] = s_pred
    # phi, theta unchanged deterministically
    P = F_aug @ P @ F_aug.T + Q

    # Update
    z = np.array([[u_obs[k]]], dtype=float)
    z_hat = hx_aug(x_pred)
    H_jac = H_aug_numeric(x_pred)
    S = H_jac @ P @ H_jac.T + R
    K = P @ H_jac.T @ np.linalg.inv(S)
    x = x_pred + (K @ (z - z_hat)).ravel()
    P = (I - K @ H_jac) @ P

    u_hat_train[k] = z_hat.item()
    phi_traj[k] = x[3:6]

phi_est = x[3:6].copy()
theta_est = x[6:6+theta_len].copy()
print("Training finished. Learned phi:", phi_est)

# ----------------- EKF evaluation on 30% with parameters frozen -----------------
phi_fixed = phi_est.copy()
theta_fixed = theta_est.copy()
s_est_test = x[0:3].copy()
P_s = np.eye(3) * 1e-2
Q_s = np.eye(3) * 1e-5
R_s = np.array([[max(1e-4, np.var(u_obs[split_idx:])*0.01)]], dtype=float)

u_hat_test = np.zeros(T - split_idx)
I3 = np.eye(3)
for i, k in enumerate(range(split_idx, T)):
    # Predict
    s_pred = rk4_step(s_est_test, phi_fixed, dt)
    F = discrete_F_numeric(s_est_test, phi_fixed, dt)
    P_s = F @ P_s @ F.T + Q_s

    # Update
    z = np.array([[u_obs[k]]], dtype=float)
    z_hat = np.array([[meas_u_with_theta(s_pred, theta_fixed)]], dtype=float)
    H_jac = H_s_analytic_with_theta(s_pred, theta_fixed)
    S = H_jac @ P_s @ H_jac.T + R_s
    K = P_s @ H_jac.T @ np.linalg.inv(S)
    s_est_test = s_pred + (K @ (z - z_hat)).ravel()
    P_s = (I3 - K @ H_jac) @ P_s

    u_hat_test[i] = z_hat.item()

# ----------------- plots: train/test fit and parameter trajectories -----------------
plt.figure()
plt.plot(t[:split_idx], u_obs[:split_idx], label='u_obs (train)')
plt.plot(t[:split_idx], u_hat_train, label='u_hat (Kalman train)', alpha=0.8)
plt.legend(); plt.title('Train observation fit'); plt.xlabel('t'); plt.ylabel('u')
plt.tight_layout()

plt.figure()
plt.plot(t[split_idx:], u_obs[split_idx:], label='u_obs (test)')
plt.plot(t[split_idx:], u_hat_test, label='u_hat (Kalman test)', alpha=0.8)
plt.legend(); plt.title('Test observation fit'); plt.xlabel('t'); plt.ylabel('u')
plt.tight_layout()

plt.figure()
plt.plot(t[:split_idx], phi_traj[:,0], label='sigma')
plt.plot(t[:split_idx], phi_traj[:,1], label='rho')
plt.plot(t[:split_idx], phi_traj[:,2], label='beta')
plt.legend(); plt.title('Parameter trajectories (train)'); plt.xlabel('t')
plt.tight_layout()
plt.show()

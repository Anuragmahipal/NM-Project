import numpy as np
import pandas as pd

df = pd.read_csv("lorenz.csv")  
N = len(df)

dt = 0.01
t = np.arange(N) * dt

# synthetic tiny NN for u(t) (replace later with your real u)
# one-hidden-layer tanh: u = tanh([x,y,z]·W1 + b1)·W2 + b2 + noise
rng = np.random.default_rng(42)
H = 8  # hidden size (kept small so UKF state stays tractable)

W1 = rng.normal(0, 0.3, size=(3, H))
b1 = rng.normal(0, 0.3, size=(H,))
W2 = rng.normal(0, 0.3, size=(H,))
b2 = rng.normal(0, 0.3, size=())

X = df[['x','y','z']].values  # [N,3]
h = np.tanh(X @ W1 + b1)      # [N,H]
u_clean = h @ W2 + b2         # [N]
u = u_clean + rng.normal(0, 0.05, size=N)  # small measurement noise

out = pd.DataFrame(dict(t=t, x=df.x, y=df.y, z=df.z, u=u))
out.to_csv("lorenz_with_u.csv", index=False)

print("Wrote lorenz_with_u.csv  (synthetic u).")
print("If you have real u(t), overwrite the 'u' column and keep the same headers.")

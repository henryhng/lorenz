import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d import Axes3D  # noqa

# Lorenz System
sigma, rho, beta = 10.0, 28.0, 8.0 / 3.0


def lorenz(state):
    x, y, z = state
    return np.array([sigma * (y - x), x * (rho - z) - y, x * y - beta * z])


def rk4(state, dt):
    k1 = lorenz(state)
    k2 = lorenz(state + 0.5 * dt * k1)
    k3 = lorenz(state + 0.5 * dt * k2)
    k4 = lorenz(state + dt * k3)
    return state + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0


# gen trajectory
print("Computing trajectory...")
dt = 0.01
n_steps = 6000
burn = 1000

traj = np.zeros((n_steps, 3))
state = np.array([0.1, 0.0, 0.0])
for i in range(n_steps):
    traj[i] = state
    state = rk4(state, dt)

traj = traj[burn:]
x, y, z = traj[:, 0], traj[:, 1], traj[:, 2]
N = len(x)
print(f"Trajectory points: {N}")

# setup figure
print("Setting up figure...")
fig = plt.figure(figsize=(6, 6))
bg = '#ffffff'
fig.patch.set_facecolor(bg)

ax = fig.add_subplot(111, projection='3d')
ax.set_facecolor(bg)
ax.set_position([0, 0, 1, 1])  #fil entire figure


# hide axes
ax.set_axis_off()

ax.set_xlim(x.min(), x.max())
ax.set_ylim(y.min(), y.max())
ax.set_zlim(z.min(), z.max())
ax.set_box_aspect([1, 1, 0.8])  
ax.dist = 7 

ax.plot(x, y, z, lw=0.6, color='#6080b0', alpha=0.35, zorder=1)

tail_len = 300


ax.view_init(elev=30, azim=45)

trail, = ax.plot([], [], [], lw=2, color='#3366cc', alpha=0.8, zorder=10)
head, = ax.plot([], [], [], 'o', ms=6, color='#ff4422', mew=0, zorder=20)


def animate(frame):
    # map frame to trajectory index
    idx = int((frame / (total_frames - 1)) * (N - 1)) if total_frames > 1 else 0

    start = max(0, idx - tail_len)
    tx, ty, tz = x[start:idx+1], y[start:idx+1], z[start:idx+1]

    trail.set_data(tx, ty)
    trail.set_3d_properties(tz)

    hx, hy, hz = x[idx], y[idx], z[idx]
    head.set_data([hx], [hy])
    head.set_3d_properties([hz])

    # camera rotation
    azim = 45 + frame * 0.3
    elev = 30 + 8 * np.sin(frame * 0.02)
    ax.view_init(elev=elev, azim=azim)

    return trail, head


total_frames = 450

print(f"Frames: {total_frames}")
print("Rendering...")

anim = FuncAnimation(
    fig,
    animate,
    interval=1,
    cache_frame_data=False,
    frames=total_frames
)

out = "lorenz_light.gif"
anim.save(out, writer='ffmpeg', fps=30)

import os
size = os.path.getsize(out) / (1024 * 1024)
print(f"Saved {out} ({size:.1f} MB)")
plt.close()

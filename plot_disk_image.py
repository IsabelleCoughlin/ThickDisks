import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# input/output paths relative to the fenrir/ directory
fn = Path("outputs/test_a05_i60_mdot01_img30.txt")
out = Path("outputs/test_disk_image.png")

data = np.loadtxt(fn)

x = data[:, 0]
y = data[:, 1]
g = data[:, 2]

n = int(np.sqrt(len(g)))

print(f"loaded {len(g)} rays")
print(f"guessed image size: {n} x {n}")

if n * n != len(g):
    raise ValueError("number of rows is not a perfect square, so reshape may fail")

g_img = g.reshape(n, n).T

plt.figure(figsize=(7, 6))
plt.imshow(
    g_img,
    origin="lower",
    extent=[x.min(), x.max(), y.min(), y.max()],
    aspect="equal",
)
plt.colorbar(label="g = E_obs / E_emit")
plt.xlabel("image-plane x")
plt.ylabel("image-plane y")
plt.title("Fenrir redshift map")
plt.tight_layout()
plt.savefig(out, dpi=200)
print(f"saved plot to {out}")



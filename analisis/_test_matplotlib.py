import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

fig, ax = plt.subplots(figsize=(6, 4))
ax.plot([1, 2, 3], [4, 5, 3])
ax.set_title("Test")
fig.savefig(r"C:\Users\axtev\Documents\Proyects\DesSost\outputs\_test.png", dpi=100)
plt.close(fig)
print("matplotlib OK")

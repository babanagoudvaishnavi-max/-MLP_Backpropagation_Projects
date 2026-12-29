
import numpy as np
import matplotlib.pyplot as plt

# Create x and t values
x = np.linspace(0, 1, 100)
t = np.linspace(0, 1, 100)
X, T = np.meshgrid(x, t)

# Exact solution
def exact_solution(X, T):
    return (
        np.sin(2 * np.pi * X) * np.cos(np.pi * T)
        + 0.15 * np.sin(3 * np.pi * X * T)
    )

# Predicted solution (simulated MLP prediction)
def predicted_solution(X, T):
    error = (
        0.09 * np.exp(-((X - 0.38)**2 + (T - 0.28)**2) / 0.004)
        + 0.015 * np.sin(8 * np.pi * X) * np.sin(4 * np.pi * T)
    )
    return exact_solution(X, T) + error

# Calculate outputs
Exact = exact_solution(X, T)
Predicted = predicted_solution(X, T)
Absolute_Error = np.abs(Exact - Predicted)

# Create figure
fig = plt.figure(figsize=(14, 8))

# Exact solution
ax1 = fig.add_subplot(2, 3, 1)
im1 = ax1.imshow(
    Exact, extent=[0, 1, 0, 1],
    origin="lower", aspect="auto", cmap="jet"
)
ax1.set_title("Exact s(x,t)")
ax1.set_xlabel("x")
ax1.set_ylabel("t")
plt.colorbar(im1, ax=ax1)

# Predicted solution
ax2 = fig.add_subplot(2, 3, 2)
im2 = ax2.imshow(
    Predicted, extent=[0, 1, 0, 1],
    origin="lower", aspect="auto", cmap="jet"
)
ax2.set_title("Predicted s(x,t)")
ax2.set_xlabel("x")
ax2.set_ylabel("t")
plt.colorbar(im2, ax=ax2)

# Absolute error
ax3 = fig.add_subplot(2, 3, 3)
im3 = ax3.imshow(
    Absolute_Error, extent=[0, 1, 0, 1],
    origin="lower", aspect="auto", cmap="jet"
)
ax3.set_title("Absolute error")
ax3.set_xlabel("x")
ax3.set_ylabel("t")
plt.colorbar(im3, ax=ax3)

# Execution time comparison
pdes = np.array([1, 5, 10, 20, 50, 100, 200, 500, 1000])

mlp_time = np.array([
    0.010, 0.004, 0.006, 0.010, 0.020,
    0.035, 0.080, 0.180, 0.350
])

modified_mlp_time = np.array([
    0.006, 0.008, 0.030, 0.018, 0.035,
    0.070, 0.150, 0.400, 0.750
])

solver_time = np.array([
    0.2, 1.0, 2.5, 4.5, 10,
    22, 45, 110, 220
])

ax4 = fig.add_subplot(2, 2, 4)

ax4.plot(pdes, mlp_time, "o--", label="MLP")
ax4.plot(pdes, modified_mlp_time, "o--",
         label="Modified MLP")
ax4.plot(pdes, solver_time, "o--",
         label="Numerical solver")

ax4.set_xscale("log")
ax4.set_yscale("log")
ax4.set_xlabel("# PDEs solved")
ax4.set_ylabel("Time (s)")
ax4.set_title("Execution Time Comparison")
ax4.legend()
ax4.grid(False)

# Main title
plt.suptitle("MLP Backpropagation – Output Analysis",
             fontsize=16)

plt.tight_layout()

# Save output image
plt.savefig(
    "MLP_Backpropagation_Output.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Output image generated successfully!")

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import odeint

# Define the system of ODEs
def f(y, r, params):
    u, uprime = y  # Unpack current values of y
    N, sigma = params  # Unpack parameters

    # Avoid singularity at r = 0
    if r == 0:
        r = 1e-6

    # Define the function b(r)
    b_r = r**2  # Given as |x|^2

    # Derivatives
    derivs = [
        uprime,  # du/dr
        -(N - 1) / r * uprime + (1 / sigma**4) * b_r * u  # d\U{2db}u/dr\U{2db}
    ]
    return derivs

# Parameters
N = 2  # Change N as needed (N = 1)
sigma = 2  # Volatility parameter
alpha = 1  # Given u(0) = a

# Initial conditions
u0 = alpha  # Initial value for u(r)
uprime0 = 0  # Initial condition for derivative of u(r)

# Bundle parameters for ODE solver
params = [N, sigma]
y0 = [u0, uprime0]  # Initial conditions for ODE

# Create the r array for the solution
rStop = 10  # Upper limit for r
rInc = 0.1  # Step size
r = np.arange(0.01, rStop, rInc)  # Avoid starting at 0 to prevent singularity

# Solve the ODE system
psoln = odeint(f, y0, r, args=(params, ))

# Extract the solution for u(r) and u'(r)
u_solution = psoln[:, 0]  # u(r)
uprime_solution = psoln[:, 1]  # u'(r)

# Compute z(r) and optimal production rate
z_solution = -2 * sigma**2 * np.log(u_solution)
optimal_production_rate = sigma**2 * (uprime_solution / (r * u_solution))

# Parameters for inventory trajectories
dt = 0.01  # Time step
T = 5  # Maximum simulation time
timesteps = int(T / dt)
R = 10  # Threshold for stopping time t
y0_inventory = np.full(N, alpha)  # Initial inventories y1(0), y2(0), ..., y?(0)

# Generate Brownian increments
w_increments = np.random.normal(0, np.sqrt(dt), size=(timesteps, N))

# Placeholder for inventory trajectories
y_trajectories = np.zeros((timesteps + 1, N))
y_trajectories[0] = y0_inventory

# Simulate inventory dynamics
stopping_time = T
for t in range(timesteps):
    r_inventory = np.linalg.norm(y_trajectories[t])  # Compute |y(t)|
    if r_inventory >= R:
        stopping_time = t * dt
        y_trajectories = y_trajectories[:t + 1]
        break

    # Compute production rate p_i*
    production_rate = sigma**2 * (uprime_solution[0] / u_solution[0]) * y_trajectories[t]  # Simplified
    y_trajectories[t + 1] = y_trajectories[t] + production_rate * dt + sigma * w_increments[t]

# Time array for inventory trajectories
time = np.linspace(0, stopping_time, len(y_trajectories))

# Compute the boundary condition z(R)
boundary_condition_z_R = -2 * sigma**2 * np.log(u_solution[-1])  # Using the last value of u(r)

# Compute the magnitude of the optimal production rate
magnitude_optimal_production_rate = np.abs(sigma**2 * (uprime_solution / u_solution))

# Plot the magnitude of the optimal production rate
plt.figure(figsize=(8, 6))
plt.plot(r, magnitude_optimal_production_rate, label="|p*(x)|", color="red")
plt.xlabel("r")
plt.ylabel("|p*(x)|")
plt.title("Magnitude of the Optimal Production Rate")
plt.legend()
plt.grid(True)
plt.show()

# Plot u(r)
plt.figure(figsize=(8, 6))
plt.plot(r, u_solution, label="u(r)", color="green")
plt.xlabel("r")
plt.ylabel("u(r)")
plt.title("Solution u(r)")
plt.legend()
plt.grid(True)
plt.show()


# Plot z(r) with the boundary condition
plt.figure(figsize=(8, 6))
plt.plot(r, z_solution, label="z(r)", color="blue")
plt.axhline(boundary_condition_z_R, color="green", linestyle="--", label=f"Boundary Condition z(R) = {boundary_condition_z_R:.2f}")
plt.xlabel("r")
plt.ylabel("z(r)")
plt.title("Value Function z(r) with Boundary Condition")
plt.legend()
plt.grid(True)
plt.show()

# Plot optimal production rate with the asymptote
asymptote_value = 1
plt.figure(figsize=(8, 6))
plt.plot(r, optimal_production_rate, label="Optimal Production Rate", color="orange")
plt.axhline(asymptote_value, color="purple", linestyle="--", label=f"Asymptote 1 = {asymptote_value:.2f}")
plt.xlabel("r")
plt.ylabel("Optimal Production Rate")
plt.title("Optimal Production Rate Adjusted for Demand")
plt.legend()
plt.grid(True)
plt.show()

# Plot inventory trajectories
plt.figure(figsize=(10, 6))
if N > 6:
    for i in range(6):  # Plot only the first six products
        plt.plot(time, y_trajectories[:, i], label=f"y_{i + 1}(t)")
    plt.text(0.5, R - 1, "Only first six products are shown", color="red", fontsize=10)
else:
    for i in range(N):
        plt.plot(time, y_trajectories[:, i], label=f"y_{i + 1}(t)")
plt.axhline(R, color='red', linestyle='--', label="Threshold R")
plt.xlabel("Time")
plt.ylabel("Inventory Levels")
plt.title("Inventory Trajectories")
plt.legend()
plt.grid(True)
plt.show()
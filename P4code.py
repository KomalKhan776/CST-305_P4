"""
CST-305:Project 4 — Degradation of Data Integrity
Programmers:Thi Nguyen and Komal Khan
Packages: numpy, scipy, matplotlib
Building system of ODEs modeling data flow between processors,
using scipy solve_ivp (RK45), visualizing results
"""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm
import matplotlib.pyplot as plt

# ─────────────────────────────────────────────────────────────
#  COLOR PALETTE
# ─────────────────────────────────────────────────────────────
BG     = "#0d1117"
PANEL  = "#161b22"
BORDER = "#30363d"
BLUE   = "#58a6ff"
GREEN  = "#3fb950"
ORANGE = "#f0883e"
RED    = "#ff7b72"
PURPLE = "#bc8cff"
TEXT   = "#e6edf3"
SUBTEXT= "#8b949e"

# ═══════════════════════════════════════════════════════════════
#  PART 1 — THREE PROCESSORS A, B, C
# ═══════════════════════════════════════════════════════════════
"""
Flow rates (MB/sec):
  A -> B (bottom/forward):  6 MB/s    B -> A (top/feedback): 2 MB/s
  B -> C (bottom/forward):  5 MB/s    C -> B (top/feedback): 1 MB/s
  C -> network:             4 MB/s

All rates divided by 100 MB to get fractional coefficients.

ODEs:
  x1' = -0.06*x1 + 0.02*x2
  x2' =  0.06*x1 - 0.07*x2 + 0.01*x3
  x3' =             0.05*x2 - 0.05*x3
"""

A1 = np.array([
    [-0.06,  0.02,  0.00],
    [ 0.06, -0.07,  0.01],
    [ 0.00,  0.05, -0.05]
])

x0_part1 = [25.0, 25.0, 25.0]
t_span1  = (0, 200)
t_eval1  = np.linspace(0, 200, 1000)

def system_part1(t, x):
    """ODE for Part 1 (3 processors)"""
    return A1 @ x

sol1 = solve_ivp(system_part1, t_span1, x0_part1, t_eval=t_eval1, method='RK45')
eigenvalues1, _ = np.linalg.eig(A1)

print("=" * 55)
print("  PART 1 — THREE PROCESSORS (A, B, C)")
print("=" * 55)
print("\nMatrix A:")
print(A1)
print("\nEigenvalues of A:")
for i, lam in enumerate(eigenvalues1):
    print(f"  lambda{i+1} = {lam:.6f}")
print(f"\nInitial conditions: x1(0)={x0_part1[0]}, x2(0)={x0_part1[1]}, x3(0)={x0_part1[2]} MB")
print(f"\nFinal values at t=200s:")
print(f"  x1 = {sol1.y[0,-1]:.4f} MB")
print(f"  x2 = {sol1.y[1,-1]:.4f} MB")
print(f"  x3 = {sol1.y[2,-1]:.4f} MB")

# ═══════════════════════════════════════════════════════════════
#  PART 2 — TWO PROCESSORS A, B
# ═══════════════════════════════════════════════════════════════
"""
Flow rates (MB/sec):
  A -> B (bottom): 2 MB/s  -> coefficient = 0.02
  B -> A (top):    3 MB/s  -> coefficient = 0.03

ODEs:
  x1' = -0.02*x1 + 0.03*x2
  x2' =  0.02*x1 - 0.03*x2
"""

A2 = np.array([
    [-0.02,  0.03],
    [ 0.02, -0.03]
])

x0_part2 = [1.0, -1.0]
t_span2  = (0, 150)
t_eval2  = np.linspace(0, 150, 1000)

def system_part2(t, x):
    """ODE for Part 2 (2 processors)"""
    return A2 @ x

sol2 = solve_ivp(system_part2, t_span2, x0_part2, t_eval=t_eval2, method='RK45')
eigenvalues2, _ = np.linalg.eig(A2)

t_check = [0, 10, 50, 100]
print("\n" + "=" * 55)
print("  PART 2 — TWO PROCESSORS (A, B)")
print("=" * 55)
print("\nMatrix A:")
print(A2)
print("\nEigenvalues of A:")
for i, lam in enumerate(eigenvalues2):
    print(f"  lambda{i+1} = {lam:.6f}")
print("\nMatrix exponential e^(At) verification:")
for t_val in t_check:
    eAt = expm(A2 * t_val)
    x_t = eAt @ np.array(x0_part2)
    print(f"  t={t_val:4d}s: x1={x_t[0]:.6f}, x2={x_t[1]:.6f}")
print(f"\nInitial conditions: x1(0)={x0_part2[0]}, x2(0)={x0_part2[1]}")

# ═══════════════════════════════════════════════════════════════
#  FIGURE 1 — Part 1: Three Processors
# ═══════════════════════════════════════════════════════════════
fig1, ax1 = plt.subplots(figsize=(10, 6), facecolor=BG)
ax1.set_facecolor(PANEL)
for spine in ax1.spines.values():
    spine.set_edgecolor(BORDER)

ax1.plot(sol1.t, sol1.y[0], color=BLUE,   lw=2.2, label='Processor A  (x1)')
ax1.plot(sol1.t, sol1.y[1], color=GREEN,  lw=2.2, label='Processor B  (x2)')
ax1.plot(sol1.t, sol1.y[2], color=ORANGE, lw=2.2, label='Processor C  (x3)')

ax1.set_title("Part 1 - Three Processors: I/O Data Degradation Over Time",
              color=TEXT, fontsize=13, fontweight='bold', pad=12)
ax1.set_xlabel("Time (seconds)", color=SUBTEXT, fontsize=11)
ax1.set_ylabel("I/O Data (MB)", color=SUBTEXT, fontsize=11)
ax1.tick_params(colors=SUBTEXT)
ax1.legend(facecolor=PANEL, edgecolor=BORDER, labelcolor=TEXT, fontsize=10)
ax1.grid(True, color=BORDER, linestyle='--', alpha=0.5)

eig_text = (f"Eigenvalues:  L1={eigenvalues1[0]:.4f}   "
            f"L2={eigenvalues1[1]:.4f}   L3={eigenvalues1[2]:.4f}")
ax1.text(0.02, 0.04, eig_text, transform=ax1.transAxes,
         fontsize=9, color=SUBTEXT, fontfamily='monospace',
         bbox=dict(facecolor=BG, edgecolor=BORDER, boxstyle='round,pad=0.4'))

fig1.tight_layout()
plt.show()

# ═══════════════════════════════════════════════════════════════
#  FIGURE 2 — Part 2: IVP Solution
# ═══════════════════════════════════════════════════════════════
fig2, ax2 = plt.subplots(figsize=(10, 6), facecolor=BG)
ax2.set_facecolor(PANEL)
for spine in ax2.spines.values():
    spine.set_edgecolor(BORDER)

ax2.plot(sol2.t, sol2.y[0], color=BLUE, lw=2.2, label='Processor A  (x1)')
ax2.plot(sol2.t, sol2.y[1], color=RED,  lw=2.2, label='Processor B  (x2)')
ax2.axhline(y=0, color=BORDER, lw=1, linestyle='--')

ax2.set_title("Part 2 - Two Processors: IVP Solution  x(0)=1, x'(0)=-1",
              color=TEXT, fontsize=13, fontweight='bold', pad=12)
ax2.set_xlabel("Time (seconds)", color=SUBTEXT, fontsize=11)
ax2.set_ylabel("I/O Data (MB)", color=SUBTEXT, fontsize=11)
ax2.tick_params(colors=SUBTEXT)
ax2.legend(facecolor=PANEL, edgecolor=BORDER, labelcolor=TEXT, fontsize=10)
ax2.grid(True, color=BORDER, linestyle='--', alpha=0.5)

eig2_text = f"Eigenvalues:  L1={eigenvalues2[0]:.4f}   L2={eigenvalues2[1]:.4f}"
ax2.text(0.02, 0.04, eig2_text, transform=ax2.transAxes,
         fontsize=9, color=SUBTEXT, fontfamily='monospace',
         bbox=dict(facecolor=BG, edgecolor=BORDER, boxstyle='round,pad=0.4'))

fig2.tight_layout()
plt.show()

# ═══════════════════════════════════════════════════════════════
#  FIGURE 3 — Part 2: Matrix Exponential e^(At)
# ═══════════════════════════════════════════════════════════════
fig3, ax3 = plt.subplots(figsize=(10, 6), facecolor=BG)
ax3.set_facecolor(PANEL)
for spine in ax3.spines.values():
    spine.set_edgecolor(BORDER)

eAt_11 = np.array([expm(A2 * t)[0, 0] for t in t_eval2])
eAt_12 = np.array([expm(A2 * t)[0, 1] for t in t_eval2])
eAt_21 = np.array([expm(A2 * t)[1, 0] for t in t_eval2])
eAt_22 = np.array([expm(A2 * t)[1, 1] for t in t_eval2])

ax3.plot(t_eval2, eAt_11, color=BLUE,   lw=2, label='e^(At)[1,1]')
ax3.plot(t_eval2, eAt_12, color=GREEN,  lw=2, label='e^(At)[1,2]')
ax3.plot(t_eval2, eAt_21, color=ORANGE, lw=2, label='e^(At)[2,1]')
ax3.plot(t_eval2, eAt_22, color=PURPLE, lw=2, label='e^(At)[2,2]')
ax3.axhline(y=0, color=BORDER, lw=1, linestyle='--')

ax3.set_title("Part 2 - Matrix Exponential  e^(At)  Components",
              color=TEXT, fontsize=13, fontweight='bold', pad=12)
ax3.set_xlabel("Time (seconds)", color=SUBTEXT, fontsize=11)
ax3.set_ylabel("e^(At) value", color=SUBTEXT, fontsize=11)
ax3.tick_params(colors=SUBTEXT)
ax3.legend(facecolor=PANEL, edgecolor=BORDER, labelcolor=TEXT, fontsize=10)
ax3.grid(True, color=BORDER, linestyle='--', alpha=0.5)

fig3.tight_layout()
plt.show()

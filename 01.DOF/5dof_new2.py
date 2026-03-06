import numpy as np
import yroots as yr
from time import time

# ----------------------------
# Vehicle parameters (Table 1)
# ----------------------------
m = 1500
I_z = 3000
l_f = 1.2
l_r = 1.3
C_x = 0.3
C_y = 0.4
A_x = 1.7
A_y = 3.5
J = 2.0
R_e = 0.224
density = 1.226

# ----------------------------
# Tire parameters (Table 2)
# [B, C, D, E]
# ----------------------------
lf_val = [11.275, 1.56, 2574.8, 0.4109]   # longitudinal front
lr_val = [18.631, 1.56, 1749.6, 0.4108]   # longitudinal rear
sf_val = [11.275, 1.56, 2574.7, -1.999]   # lateral front
sr_val = [18.631, 1.56, 1749.7, -1.7908]  # lateral rear

# ----------------------------
# Controls / parameters
# ----------------------------
df = 0.008
alpha = 0.5
T_bf = 0.0
T_br = 0.0

# Choose the driving torque you want (Table 3 uses 10,20,...,80)
T_d = 30  # <-- change this to reproduce a row

# Initial guess (can be anything reasonable; rolling is paper-consistent initialization)
vx0, vy0, w0 = 20.0, -0.2, 0.04
wf0, wr0 = vx0 / R_e, vx0 / R_e

# ----------------------------
# Slip angles
# ----------------------------
alpha_f = lambda vx, vy, w: df - np.arctan((vy + w*l_f) / vx)
alpha_r = lambda vx, vy, w: - np.arctan((vy - w*l_r) / vx)

# ----------------------------
# Magic Formula
# ----------------------------
F = lambda B, C, D, E, x: D * np.sin(C * np.arctan((1 - E) * B * x + E * np.arctan(B * x)))

F_lf = lambda vx, vy, w: F(*lf_val, alpha_f(vx, vy, w))
F_sf = lambda vx, vy, w: F(*sf_val, alpha_f(vx, vy, w))
F_lr = lambda vx, vy, w: F(*lr_val, alpha_r(vx, vy, w))
F_sr = lambda vx, vy, w: F(*sr_val, alpha_r(vx, vy, w))

# ----------------------------
# Equilibrium equations (Eq. 2 set to zero)
# ----------------------------
f_v_x = lambda vx, vy, w, wf, wr: (
    vy*w
    + (F_lf(vx, vy, w)*np.cos(df) - F_sf(vx, vy, w)*np.sin(df)
       + F_lr(vx, vy, w)
       - np.sign(vx)*C_x*A_x*density*0.5*vx**2) / m
)

f_v_y = lambda vx, vy, w, wf, wr: (
    -vx*w
    + (F_lf(vx, vy, w)*np.sin(df) + F_sf(vx, vy, w)*np.cos(df)
       + F_sr(vx, vy, w)
       - np.sign(vy)*C_y*A_y*density*0.5*vy**2) / m
)

f_w = lambda vx, vy, w, wf, wr: (
    ((F_lf(vx, vy, w)*np.sin(df) + F_sf(vx, vy, w)*np.cos(df)) * l_f
     - F_sr(vx, vy, w) * l_r) / I_z
)

# Wheel-speed equilibrium conditions from Eq. (2):
# dot(omega_f)=0 and dot(omega_r)=0
f_w_f = lambda vx, vy, w, wf, wr: (
    (alpha*T_d - np.sign(wf)*T_bf - R_e*(F_lf(vx, vy, w)/2)) / J
)

f_w_r = lambda vx, vy, w, wf, wr: (
    (((1-alpha)*T_d) - np.sign(wr)*T_br - R_e*(F_lr(vx, vy, w)/2)) / J
)

funcs = [f_v_x, f_v_y, f_w, f_w_f, f_w_r]

# point = [19.4717, -0.1796, 0.0433, 86.6071, 87.1773]

# for func in funcs:
#     print(abs(func(*point)))


x0 = np.array([vx0, vy0, w0, wf0, wr0])

# Optional: bounds like the paper’s trust-region width when t=1
# (paper describes this bound strategy) :contentReference[oaicite:3]{index=3}
t = 1.0
a = [vx0 - 10*t, vy0 - 2*t, w0 - 2*t, wf0 - 30*t, wr0 - 30*t]
b = [vx0 + 10*t, vy0 + 2*t, w0 + 2*t, wf0 + 30*t, wr0 + 30*t]

# Solve
start = time()
sol = yr.solve(funcs, a, b)
print(time() - start)

start = time()
sol = yr.solve(funcs, a, b)
print(time() - start)

print(sol)

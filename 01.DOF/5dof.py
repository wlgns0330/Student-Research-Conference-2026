import numpy as np
import yroots as yr
from time import time


# Variables
# vx, vy, w, wf, wr

# Control Parameter
df = 0.008
alpha = 0.5
T_bf = 0
T_br = 0
vx0, vy0, w0 = 20, -0.19185052, 0.04338104
T_d = 10

# Vehicle Sturcture Parameters
m = 1500        # mass
I_z = 3000      # moment of inertia
l_f = 1.2       # distance from front wheel to center of mass
l_r = 1.3       # distance from rear wheel to center of mass
C_x = 0.3       # longitudinal wind resistance coefficient
C_y = 0.4       # lateral wind resistance coefficient
A_x = 1.7       # longitudinal windward area
A_y = 3.5       # lateral windward area
J = 2.0         # individual wheel moment of inertia
R_e = 0.224
density = 1.226 # air density

# Tire Force Parameter
# [B, C, D, E]
longitudinal_front = [11.275, 1.56, 2576.8, 0.4109]
longitudinal_rear = [18.631, 1.56, 1749.6, 0.4108]
lateral_front = [11.275, 1.56, 2574.7, -1.999]
lateral_rear = [18.631, 1.56, 1749.7, -1.7908]

# Tire slip angle
alpha_f = lambda vx, vy, w: df - np.arctan((vy + w*l_f) / vx)
alpha_r = lambda vx, vy, w: - np.arctan((vy - w*l_r) / vx)

# Tire Force Parameter ([B, C, D, E])
lf_val = [11.275, 1.56, 2576.8, 0.4109]
sf_val = [11.275, 1.56, 2574.7, -1.999]
lr_val = [18.631, 1.56, 1749.6, 0.4108]
sr_val = [18.631, 1.56, 1749.7, -1.7908]

# Magic Formula
F = lambda B, C, D, E, alpha: D*np.sin(C*np.arctan((1 - E)*B*alpha + E*np.arctan(B*alpha)))

F_lf = lambda vx, vy, w: F(*lf_val, alpha_f(vx, vy, w))          # longitudinal tire force of the front wheels
F_sf = lambda vx, vy, w: F(*sf_val, alpha_f(vx, vy, w))          # lateral tire force of the front wheels
F_lr = lambda vx, vy, w: F(*lr_val, alpha_r(vx, vy, w))          # longitudinal tire force of the rear wheels
F_sr = lambda vx, vy, w: F(*sr_val, alpha_r(vx, vy, w))          # lateral tire force of the rear wheels

# Driving Torque
Td = lambda vx, w: (m*vy0*w + np.sign(vx)*C_x*A_x*density*.5*vx0**2 - F_sf(vx0, vy0, w0)*np.sin(df)) * R_e

# Equilibrium System
f_v_x = lambda vx, vy, w, wf, wr: vy*w + (F_lf(vx, vy, w)*np.cos(df) - F_sf(vx, vy, w)*np.sin(df) + F_lr(vx, vy, w) - np.sign(vx)*C_x*A_x*density*.5*vx**2) / m
f_v_y = lambda vx, vy, w, wf, wr: - vx*w + (F_lf(vx, vy, w)*np.sin(df) + F_sf(vx, vy, w)*np.cos(df) + F_sr(vx, vy, w) - np.sign(vy)*C_y*A_y*density*.5*vy**2) / m
f_w =   lambda vx, vy, w, wf, wr: ((F_lf(vx, vy, w)*np.sin(df) + F_sf(vx, vy, w)*np.cos(df)) * l_f  - F_sr(vx, vy, w) * l_r) / I_z
f_w_f = lambda vx, vy, w, wf, wr: ((alpha*T_d) - np.sign(wf)*T_bf - R_e*F_lf(vx, vy, w)*.5) / J
f_w_r = lambda vx, vy, w, wf, wr: (((1 - alpha)*T_d) - np.sign(wr)*T_br - R_e*F_lr(vx, vy, w)*.5) / J

# # Starting yroots
# a = [10, -5, -1, 0, 0]
# b = [30, 5, 1, 180, 180]
# funcs = [f_v_x, f_v_y, f_w, f_w_f, f_w_r]

# start = time()
# roots = yr.solve(funcs, a, b)
# print("Time took =", time() - start)

test_point = [11.7013, -0.0194, 0.0315, 51.7857, 52.2854]

for f in [f_v_x, f_v_y, f_w, f_w_f, f_w_r]:
    print(abs(f(*test_point)))
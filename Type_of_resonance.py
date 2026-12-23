########################################
#      Poincare-Surface section        #
########################################
# Tiago Francisco, Giovana Ramon, Lucas Soares
# Data: 18/01/2024
# Python3
# Read me: This code identifies the type of spin-orbit resonance (p:q)

#####################################
#              Packages             #
#####################################
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

####################################
#         Initial Conditions       #
####################################

omega = 0.3 
eccentricity = [0.172]
Thetadot = [2.779]
f0= 0.
x0= 0.
p = 11
q = 4
tempo_de_integracao = 2.*np.pi

##############################
#       Integrations         #
##############################

# ODE of the model
def model(t, IC, e, omega):
    x, f, x_dot = IC

    r = (1 - e**2) / (1 + e * np.cos(f))
    dxdt = x_dot
    dfdt = ((1 + e * np.cos(f))**2) / ((1 - e**2)**(3 / 2))
    x_dot_dt = ((omega**2) / (2 * r**3)) * np.sin(2 * (f - x))

    return [dxdt, dfdt, x_dot_dt]

# Creating the variable lists
time = []
f = []
theta = []
theta_dot = []

# Generate time points for at least n output points
t_eval = np.linspace(0, tempo_de_integracao, 360)

# Integrate the model
for i, (e, vx0) in enumerate(zip(eccentricity, Thetadot)):
    initial_conditions_vector = [x0, f0, vx0]
    t_span = (0.0, tempo_de_integracao)
    solution = solve_ivp(model, t_span, initial_conditions_vector, args=(e, omega), method='Radau', atol=1e-12, rtol=1e-12, t_eval=t_eval)

    f = solution.y[1]
    theta = solution.y[0]
    psi = p*f - q*theta

    # Generate plot
    fig, (ax1, ax2) = plt.subplots(2, 1)
    
    ax1.plot(f / (2. * np.pi), theta / (2. * np.pi), '.', color='black', linewidth=1)
    ax1.set_ylabel(r'$\theta \ (2\pi\ \mathrm{unit})$', fontsize=12)
    
    ax2.plot(f / (2. * np.pi), psi / (2. * np.pi), '.', color='gray', linewidth=1)
    ax2.set_ylabel(r'$\psi \ (2\pi \ \mathrm{unit})$', fontsize=12)
    ax2.set_xlabel(r'$f \ (2\pi \ \mathrm{unit})$', fontsize=12)

    plt.savefig(f'Evolution_of_Psi.png')
    plt.close()
    
    
    



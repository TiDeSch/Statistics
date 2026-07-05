import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad
from scipy.optimize import root_scalar
from scipy.optimize import curve_fit

import scienceplots
plt.style.use('science')
plt.rcParams.update({'font.size': 14})

# plt.rc('font', size=16)          # controls default text sizes
# plt.rc('axes', titlesize=16)     # fontsize of the axes title
# plt.rc('axes', labelsize=18)    # fontsize of the x and y labels
# plt.rc('xtick', labelsize=16)    # fontsize of the tick labels
# plt.rc('ytick', labelsize=16)    # fontsize of the tick labels
# plt.rc('legend', fontsize=16)    # legend fontsize
# plt.rc('figure', titlesize=19)  # fontsize of the figure title

    ### Parameters
N_sim = 1000
N_points = 100000
x_aim = 2.5
sig_x = 1.0
prop_min, prop_max = 0, 1
aim_min, aim_max = -4, 4
# --------- Accept/Reject

def f(hit):
    x_accept = np.abs(hit) < 4 # When to accept (hit)
    prop = np.abs(hit[x_accept]) / 4 # function to investigate
    random = np.random.uniform(prop_min, prop_max, size=len(prop))
    scores = random < prop
    return random, prop, scores

prop_N = []
for n in range(N_sim):
    hit = np.random.normal(loc=x_aim, scale=sig_x, size=N_points)
    random, prop, scores = f(hit)
    prop_aim = np.sum(scores) / N_points
    prop_N.append(prop_aim) 
print(f'Mean and standard diviation of {N_sim} simulations of {N_points} points: mean = {np.mean(prop_N):.2f}, std = {np.std(prop_N):.4f}')

# ----

aim = np.linspace(aim_min, aim_max, 100)
prop_aim = []
for x_aim in aim:
    hit = np.random.normal(loc=x_aim, scale=sig_x, size=N_points)
    random, prop, scores = f(hit)
    
    P = np.sum(scores) / N_points
    prop_aim.append(P)

opt_aim_index = np.argmax(prop_aim)
opt_aim = aim[opt_aim_index]
p_aim_max = prop_aim[opt_aim_index]
print(f'The optimal position at +/-{np.abs(opt_aim):.3} with a proporbility of scoring of {p_aim_max:.3}')



# --------- Inverse CDF sampling
xmin, xmax = -3, 3
def unnormalised_PDF(x):
    return np.arctan(x) + np.pi / 2

normalization_integral, _ = quad(unnormalised_PDF, xmin, xmax)
C_PDF = 1 / normalization_integral
def normalised_PDF(x):
    return C_PDF * unnormalised_PDF(x)

def cdf(x):
    integral, _ = quad(normalised_PDF, xmin, x)
    return integral

def inverse_cdf(u, cdf_func, x_min=xmin, x_max=xmax):
    result = root_scalar(lambda x: cdf_func(x) - u, bracket=[x_min, x_max])
    return result.root

random_uniforms = np.random.uniform(0, 1, N_sim)
random_samples = [inverse_cdf(u, cdf) for u in random_uniforms]

print(f'The nomalization constant C_PDF = {C_PDF:.3f}')
print(f'{N_sim} random numbers following f(x), {np.round(random_samples[:N_sim],2)}')
# ----

# Define the normalized PDF for fitting
def fit_pdf(x, C_fit):
    return C_fit * (np.arctan(x) + np.pi / 2)

def plot(xmin, xmax):
    Nbins = np.linspace(xmin, xmax, 20)  # Define bin edges
    hist, bin_edges = np.histogram(random_samples, bins=Nbins, density=True)

    # Bin centers for fitting
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

    # Fit the histogram data to the PDF
    popt, pcov = curve_fit(fit_pdf, bin_centers, hist, p0=[1.0])  # Initial guess for C_fit
    C_fit = popt[0]

    # Plot the histogram and fitted PDF
    x_vals = np.linspace(-3, 3, N_points)

    plt.hist(random_samples, bins=Nbins, color='blue', density=True, alpha=0.7, label='RNG')
    plt.plot(x_vals, fit_pdf(x_vals, C_fit), label=f'Fitted PDF ($C_{{fit}}={C_fit:.3f}$)', color='red', linewidth=2)
    plt.plot(x_vals, normalised_PDF(x_vals), label=f'Original PDF ($C_{{PDF}}={C_PDF:.3f}$)', color='blue', linestyle='--', linewidth=2)
    plt.xlabel('x')
    plt.ylabel('Frequency')
    plt.title('PDF and Fitted PDF ')
    plt.legend()
    plt.grid()
    print(f'Compare the calculated normalization constant to the fitted, C_PDF = {C_PDF:.3f}, C_fit = {C_fit:.3f}')

fig = plt.figure(figsize=(8, 6))
plot(xmin, xmax)


# --------- Markov Chain Monte Carlo (MCMC) 
    # Metropolis–Hastings

def f(x): # unnormalized target function
    return np.exp(-x**4 + x**2)

# Metropolis-Hastings MCMC
def MCMC(step_size=1):
    samples = np.zeros(N_points)
    x = 0.0 # initial value

    for i in range(N_points):
        x_new = x + np.random.normal(0, step_size) # Gaussian random walk

        A = min(1, f(x_new) / f(x)) #Accept propability

        if np.random.rand() < A: # accept/reject
            x = x_new
        
        samples[i] = x
    return samples

samples = MCMC(step_size=0.1)
samples = samples[100:] # First samples are biased 
samples = samples[::5] # Reduce correlation

fig = plt.figure(figsize=(8, 6))
plt.hist(samples, bins=50, color='blue', density=True, alpha=0.7)
plt.title("MCMC sample distribution")




plt.show()
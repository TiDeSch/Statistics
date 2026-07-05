import matplotlib.pyplot as plt 
import numpy as np
np.random.seed(13)

####### Functions 
def weighted_mean(x):
    x = np.array(x)
    weights = x / np.sum(x)
    return np.sum(x * weights)

def bootstrap(data, stat_func=np.mean, n_bootstrap=10000):
    data = np.array(data)
    n = len(data)
    
    results = np.empty(n_bootstrap)
    for i in range(n_bootstrap):
        sample = np.random.choice(data, size=n, replace=True)
        results[i] = stat_func(sample)
    
    return results

def bootstrap_linear_regression(x, y, n_bootstrap=10000):
    n = len(x)
    slopes = np.empty(n_bootstrap)
    intercepts = np.empty(n_bootstrap)

    for i in range(n_bootstrap):
        idx = np.random.choice(n, size=n, replace=True)
        x_sample = x[idx]
        y_sample = y[idx]

        slope, intercept = np.polyfit(x_sample, y_sample, 1)

        slopes[i] = slope
        intercepts[i] = intercept

    return slopes, intercepts

#__________________________________________________________________________________________________________

    # Data
data_mean = 100
data_std = 15
n = 50
data = np.random.normal(data_mean, data_std, n)
# data = np.random.uniform(data_mean, data_std, n)

#__________________________________________________________________________________________________________


percentile = 95
conf_int = [(100-percentile)/2, 100-(100-percentile)/2]
n_bootstrap = int(1e3)

boot_median = bootstrap(data, stat_func=np.median, n_bootstrap=n_bootstrap)
boot_mean = bootstrap(data, stat_func=np.mean, n_bootstrap=n_bootstrap)
boot_var = bootstrap(data, stat_func=np.var, n_bootstrap=n_bootstrap)
boot_range = [bootstrap(data, stat_func=np.min, n_bootstrap=n_bootstrap), bootstrap(data, stat_func=np.max, n_bootstrap=n_bootstrap)]
boot_weighted_mean = bootstrap(data, stat_func=weighted_mean, n_bootstrap=n_bootstrap)

print(f"Original mean = {np.mean(data):.3f}, "
      f"bootstrap mean = {np.mean(boot_mean):.3f}")

print(f"Original median = {np.median(data):.3f}, "
      f"bootstrap median = {np.mean(boot_median):.3f}")

print(f"Original variance = {np.var(data):.3f}, "
      f"bootstrap variance = {np.mean(boot_var):.3f}")

print(f"Original weighted mean = {weighted_mean(data):.3f}, "
      f"bootstrap weighted mean = {np.mean(boot_weighted_mean):.3f}")

print("Mean 95% CI:",
      np.percentile(boot_mean, conf_int))

print("Median 95% CI:",
      np.percentile(boot_median, conf_int))

print("Variance 95% CI:",
      np.percentile(boot_var, conf_int))

print("Min 95% CI:",
      np.percentile(boot_range[0], conf_int))

print("Max 95% CI:",
      np.percentile(boot_range[1], conf_int))


############# Bootstrap regression coefficients
x = data
noise = np.random.normal(0, 2, len(x))
y = 5 + 3*x + noise
slopes, intercepts = bootstrap_linear_regression(x, y)

print("Slope 95% CI:", np.percentile(slopes, conf_int))
print("Intercept 95% CI:", np.percentile(intercepts, conf_int))


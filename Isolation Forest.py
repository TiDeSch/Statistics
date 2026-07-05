import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
seed = 13
np.random.seed(seed)

import scienceplots
plt.style.use('science')
plt.rcParams.update({'font.size': 14})

# Generate data with random outliers
def generate_data(n=100, mean=10, std=2, outlier_rate=0.05, outlier_amp=0.1, outlier_dist="uniform", data_dist="normal"):
    # ----- Data
    # random normal distributed points
    if data_dist in ("norm", "normal", "Gaussian"):
        data = np.random.normal(mean, std, n)

    elif data_dist in ("uni", "uniform"):
        data = np.random.uniform(mean - std, mean + std, n)
    
    elif data_dist in ("standard_t", "t"):
        df = 3
        data = np.random.standard_t(df=df, size=n)

    else:
        raise ValueError("Unknown data_dist")
    #---------------------

    n_outliers = int(n * outlier_rate) # number of outliers
    idx = np.random.choice(n, n_outliers, replace=False) # randomly injection points

    # ----- Outliers
    if outlier_dist in ("norm", "normal", "Gaussian"):
        amplitudes = np.random.normal(0, outlier_amp, n_outliers)

    elif outlier_dist in ("uni", "uniform"):
        amplitudes = np.random.uniform(-outlier_amp, outlier_amp, n_outliers)
    
    elif outlier_dist in ("standard_t", "t"):
        df = 3
        amplitudes = np.random.standard_t(df=df, size=n_outliers) * outlier_amp

    else:
        raise ValueError("Unknown outlier_dist")
    #---------------------
    data[idx] += amplitudes

    return data, idx

data_mean = 100
data_std = 10
n = 1000
outlier_rate = 0.02 # expected percentile of outliers
outlier_amp = 0.4*data_mean # +/- % of mean
data, real_idx = generate_data(n=n, mean=data_mean, std=data_std, outlier_rate=outlier_rate, outlier_amp=outlier_amp, outlier_dist="norm", data_dist="norm")
# _____________________________________________________________________________________________________________________________

n_estimators = 500 # number of trees
X = data.reshape(-1, 1)
model = IsolationForest(n_estimators=n_estimators, contamination='auto', random_state=seed, bootstrap=True, n_jobs=None, warm_start=False)

# Train
model.fit(X)
pred = model.predict(X)
detected_idx = np.where(pred == -1)[0] # -1 = outlier, 1 = normal

real_set = set(real_idx)
detected_set = set(detected_idx)

true_positives = real_set & detected_set # True Positives
false_negatives = real_set - detected_set # False Negatives (missed real outliers)
false_positives = detected_set - real_set # False Positives (wrongly flagged as outliers)

print("Total real outliers:", len(real_set))
print("Detected outliers:", len(detected_set))
print("True positives:", len(true_positives))
print("False positives:", len(false_positives))
print("False negatives:", len(false_negatives))

x = np.arange(len(data))
plt.figure(figsize=(12, 6))
plt.scatter(x, data, color="gray", label="Data")
plt.scatter(real_idx, data[real_idx], color="red", s=100, label="Real Outliers")
plt.scatter(detected_idx, data[detected_idx], color="blue", s=100, marker="x", label="Detected Outliers")
plt.xlabel("Index")
plt.ylabel("Value")
plt.grid()
plt.legend()

# plt.figure(figsize=(12, 6))
# plt.hist(data, bins=50, color='grey', density=True, alpha=1, label="Data")
# plt.hist(data[real_idx], bins=50, color='red', density=True, alpha=0.7, label="Real Outliers")
# plt.hist(data[detected_idx], bins=50, color='blue', density=True, alpha=0.7, label="Detected Outliers")
# plt.title("Distribution of Data and Outliers")
# plt.legend()
plt.show()


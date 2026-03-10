# Import modules
import numpy as np
import matplotlib.pyplot as plt
from numpy.random import default_rng
from sklearn.linear_model import LinearRegression


class SLR_slope_simulator:
    def __init__(self, beta_0, beta_1, x, sigma, seed):
        # Save inputs as attributes
        self.beta_0 = beta_0
        self.beta_1 = beta_1
        self.x = x
        self.sigma = sigma
        self.n = len(x)
        self.rng = default_rng(seed)
        self.slopes = []

    def generate_data(self):
        # Generate one response vector
        errors = self.rng.normal(loc=0, scale=self.sigma, size=self.n)
        y = self.beta_0 + self.beta_1 * self.x + errors
        return self.x, y

    def fit_slope(self, x, y):
        # Fit simple linear regression and return slope
        reg = LinearRegression()
        reg.fit(x.reshape(-1, 1), y)
        return reg.coef_[0]

    def run_simulations(self, num_simulations):
        # Run many simulations and store slope estimates
        slope_list = []

        for i in range(num_simulations):
            x, y = self.generate_data()
            slope = self.fit_slope(x, y)
            slope_list.append(slope)

        self.slopes = np.array(slope_list)

    def plot_sampling_distribution(self):
        # Plot histogram if simulations were run
        if len(self.slopes) == 0:
            print("run_simulations() must be called first")
        else:
            plt.hist(self.slopes, bins=30)
            plt.xlabel("Estimated slope")
            plt.ylabel("Frequency")
            plt.title("Sampling Distribution of the Slope Estimator")
            plt.show()

    def find_prob(self, value, sided):
        # Check if slopes exist
        if len(self.slopes) == 0:
            print("run_simulations() must be called first")
            return None

        if sided == "above":
            return np.mean(self.slopes > value)

        elif sided == "below":
            return np.mean(self.slopes < value)

        elif sided == "two-sided":
            med = np.median(self.slopes)

            if value > med:
                return 2 * np.mean(self.slopes > value)
            else:
                return 2 * np.mean(self.slopes < value)

        else:
            print("sided must be 'above', 'below', or 'two-sided'")
            return None


# Create x values
x = np.array(list(np.linspace(start=0, stop=10, num=11)) * 3)

# Create simulator object
simulator = SLR_slope_simulator(
    beta_0=12,
    beta_1=2,
    x=x,
    sigma=1,
    seed=10
)

# This should print the message
simulator.plot_sampling_distribution()

# Run 10000 simulations
simulator.run_simulations(10000)

# Plot the sampling distribution
simulator.plot_sampling_distribution()

# Approximate the two-sided probability for 2.1
prob_2sided = simulator.find_prob(2.1, "two-sided")
print("Two-sided probability:", prob_2sided)

# Print the simulated slopes
print(simulator.slopes)
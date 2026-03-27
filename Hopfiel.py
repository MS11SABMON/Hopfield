import numpy as np

def bipolar_activation(vector):
    return np.where(vector >= 0, 1, -1)

class HopfieldNetwork:
    def __init__(self, n_neurons):
        self.n_neurons = n_neurons
        self.W = np.zeros((n_neurons, n_neurons))

    def train(self, patterns):
        for p in patterns:
            self.W += np.outer(p, p)
        np.fill_diagonal(self.W, 0)
        print("Hopfield Weight Matrix (W) Calculated.")

    def recall(self, initial_state, max_iterations=100):
        current_state = np.array(initial_state)
        for iteration in range(max_iterations):
            previous_state = np.copy(current_state)
            idx = np.random.randint(self.n_neurons)
            net_input = np.dot(self.W[idx, :], current_state)
            current_state[idx] = bipolar_activation(net_input)
            if np.array_equal(current_state, previous_state):
                print(f"Converged at iteration {iteration + 1}.")
                break
        else:
            print(f"Did not converge within {max_iterations} iterations.")
        return current_state

P1 = np.array([1, 1, -1, -1])
P2 = np.array([-1, 1, 1, -1])
patterns = [P1, P2]
hopfield_net = HopfieldNetwork(n_neurons=4)
hopfield_net.train(patterns)
noisy_P1 = np.array([-1, 1, -1, -1])
print(f"\nStored Patterns:")
print(f"P1: {P1}")
print(f"P2: {P2}")
print(f"\nInitial Noisy State: {noisy_P1}")
recovered_P = hopfield_net.recall(noisy_P1)
print(f"Recovered State:   {recovered_P}")
print(f"Original Pattern:   {P1}")

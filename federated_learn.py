#!/usr/bin/env python3
"""Federated learning: local training, model averaging, differential privacy."""
import sys, random, math

class SimpleModel:
    def __init__(self, n_features):
        self.weights = [random.gauss(0,0.1) for _ in range(n_features)]
        self.bias = 0.0
    def predict(self, x):
        return sum(w*xi for w,xi in zip(self.weights, x)) + self.bias
    def train_step(self, X, y, lr=0.01):
        for xi, yi in zip(X, y):
            pred = self.predict(xi); error = pred - yi
            for j in range(len(self.weights)):
                self.weights[j] -= lr * error * xi[j]
            self.bias -= lr * error
    def get_params(self): return self.weights[:] + [self.bias]
    def set_params(self, params): self.weights = params[:-1]; self.bias = params[-1]

class FederatedServer:
    def __init__(self, n_features):
        self.global_model = SimpleModel(n_features)
        self.n_features = n_features; self.round = 0
    def aggregate(self, client_params, weights=None):
        n = len(client_params)
        if weights is None: weights = [1/n]*n
        n_params = len(client_params[0])
        averaged = [sum(w*params[i] for w,params in zip(weights,client_params)) for i in range(n_params)]
        self.global_model.set_params(averaged)
        self.round += 1; return averaged

class FederatedClient:
    def __init__(self, client_id, X, y, n_features):
        self.id = client_id; self.X, self.y = X, y
        self.model = SimpleModel(n_features)
    def local_train(self, epochs=5, lr=0.01):
        for _ in range(epochs): self.model.train_step(self.X, self.y, lr)
        return self.model.get_params()
    def add_noise(self, params, epsilon=1.0):
        return [p + random.gauss(0, 1/epsilon) for p in params]

def main():
    random.seed(42); n_feat = 3; n_clients = 5
    clients = []
    for i in range(n_clients):
        X = [[random.gauss(i*0.5, 1) for _ in range(n_feat)] for _ in range(20)]
        y = [sum(x[:2]) + random.gauss(0, 0.5) for x in X]
        clients.append(FederatedClient(i, X, y, n_feat))
    server = FederatedServer(n_feat)
    for round_num in range(5):
        for c in clients: c.model.set_params(server.global_model.get_params())
        client_params = [c.local_train(epochs=3) for c in clients]
        # Add differential privacy noise
        noisy_params = [clients[i].add_noise(p, epsilon=5.0) for i, p in enumerate(client_params)]
        server.aggregate(noisy_params)
        test_x = [1.0, 2.0, 0.5]
        pred = server.global_model.predict(test_x)
        print(f"  Round {round_num+1}: prediction={pred:.3f}, weights={[f'{w:.3f}' for w in server.global_model.weights]}")

if __name__ == "__main__": main()

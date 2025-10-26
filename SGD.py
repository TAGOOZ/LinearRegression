import numpy as np
import random

class LinearRegressionSGD:
    def __init__(self, learning_rate=0.0001, epochs=100):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.weights = None
        self.bias = 0
        self.loss_history = []
    
    def predict(self, X):
        return np.dot(X, self.weights) + self.bias
    
    def calculate_mse(self, X, y):
        predictions = self.predict(X)
        mse = np.mean((y - predictions) ** 2)
        return mse
    
    def calculate_r2(self, X, y):
        predictions = self.predict(X)
        ss_res = np.sum((y - predictions) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        r2 = 1 - (ss_res / ss_tot)
        return r2
    
    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0
        
        print("\nTraining Linear Regression with SGD...")
        print("=" * 60)
        for epoch in range(self.epochs):
            indices = list(range(n_samples))
            random.shuffle(indices)
            for idx in indices:
                x_i = X[idx]
                y_i = y[idx]
                y_pred = np.dot(x_i, self.weights) + self.bias
                error = y_pred - y_i
                self.weights -= self.learning_rate * error * x_i
                self.bias -= self.learning_rate * error
            mse = self.calculate_mse(X, y)
            self.loss_history.append(mse)
            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(f"Epoch {epoch + 1}/{self.epochs} - MSE: {mse:.4f}")
        
        print("=" * 60)
        print("Training completed!\n")
    
    def display_results(self, X, y):
        print("\n" + "=" * 60)
        print("MODEL PARAMETERS")
        print("=" * 60)
        print(f"Bias (w0):     {self.bias:.6f}")
        for i, weight in enumerate(self.weights):
            print(f"Weight w{i+1}:    {weight:.6f}")
        mse = self.calculate_mse(X, y)
        rmse = np.sqrt(mse)
        r2 = self.calculate_r2(X, y)
        
        print("\n" + "=" * 60)
        print("PERFORMANCE METRICS")
        print("=" * 60)
        print(f"Mean Squared Error (MSE):  {mse:.4f}")
        print(f"Root Mean Squared Error:   {rmse:.4f}")
        print(f"R-squared (R²):            {r2:.4f}")
        print("=" * 60)
        print("\n" + "=" * 60)
        print("SAMPLE PREDICTIONS (First 10 samples)")
        print("=" * 60)
        print(f"{'Actual':<12} {'Predicted':<12} {'Error':<12}")
        print("-" * 60)
        
        predictions = self.predict(X)
        for i in range(min(10, len(y))):
            error = abs(y[i] - predictions[i])
            print(f"{y[i]:<12.2f} {predictions[i]:<12.2f} {error:<12.2f}")
        print("=" * 60)


def load_data(filename):
    try:
        data = np.loadtxt(filename, delimiter=',')
        X = data[:, :-1]
        y = data[:, -1]
        return X, y
    except Exception as e:
        print(f"Error loading file: {e}")
        return None, None


def main():
    print("\n" + "=" * 60)
    print("LINEAR REGRESSION WITH STOCHASTIC GRADIENT DESCENT")
    print("Implementation from Scratch (No ML Libraries)")
    print("=" * 60)
    filename = "MultipleLR.csv"
    print(f"\nLoading data from '{filename}'...")
    
    X, y = load_data(filename)
    
    if X is None or y is None:
        print("Failed to load data. Exiting...")
        return
    
    print(f"Dataset loaded successfully!")
    print(f"  - Number of samples: {X.shape[0]}")
    print(f"  - Number of features: {X.shape[1]}")
    print("\n" + "-" * 60)
    print("HYPERPARAMETERS")
    print("-" * 60)
    learning_rate = 0.0001
    epochs = 100
    print(f"\nUsing learning_rate={learning_rate}, epochs={epochs}")
    model = LinearRegressionSGD(learning_rate=learning_rate, epochs=epochs)
    model.fit(X, y)
    model.display_results(X, y)

    print("\nThank you for using the Linear Regression CLI!")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
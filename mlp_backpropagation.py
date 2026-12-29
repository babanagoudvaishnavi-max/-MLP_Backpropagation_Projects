
import os
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

EPOCHS = 400
BATCH_SIZE = 64
LEARNING_RATE = 0.01
L2 = 1e-5

np.random.seed(7)

os.makedirs("outputs", exist_ok=True)


# ==========================================
# 2. NON-LINEAR SURFACE DATASETS
# ==========================================

def surface_function(name, x, y):

    if name == "Egg-Crate":
        return np.sin(x) * np.cos(y)

    elif name == "Ripple":
        r = np.sqrt(x**2 + y**2)
        return np.where(
            r < 1e-12,
            1.0,
            np.sin(r) / np.maximum(r, 1e-12)
        )

    elif name == "Himmelblau":
        return (
            (x**2 + y - 11)**2
            + (x + y**2 - 7)**2
        )


def generate_dataset(name):

    domains = {
        "Egg-Crate": (-np.pi, np.pi),
        "Ripple": (-2*np.pi, 2*np.pi),
        "Himmelblau": (-4, 4)
    }

    low, high = domains[name]

    rng = np.random.default_rng(7)

    X = rng.uniform(low, high, (3000, 2))

    Y = surface_function(
        name, X[:, 0], X[:, 1]
    ).reshape(-1, 1)

    indices = rng.permutation(3000)

    train = indices[:2100]
    val = indices[2100:2550]
    test = indices[2550:]

    return (
        X[train], Y[train],
        X[val], Y[val],
        X[test], Y[test]
    )


# ==========================================
# 3. DATA STANDARDIZATION
# ==========================================

class Standardizer:

    def fit(self, X):

        self.mean = X.mean(axis=0, keepdims=True)
        self.std = X.std(axis=0, keepdims=True)

        self.std[self.std < 1e-12] = 1.0

        return self

    def transform(self, X):

        return (X - self.mean) / self.std

    def inverse_transform(self, X):

        return X * self.std + self.mean


# ==========================================
# 4. MLP NEURAL NETWORK
# ==========================================

class MLP:

    def __init__(self):

        sizes = [2, 64, 64, 1]

        rng = np.random.default_rng(0)

        self.W = []
        self.b = []

        for i in range(len(sizes)-1):

            limit = np.sqrt(
                6 / (sizes[i] + sizes[i+1])
            )

            weight = rng.uniform(
                -limit,
                limit,
                (sizes[i], sizes[i+1])
            )

            bias = np.zeros((1, sizes[i+1]))

            self.W.append(weight)
            self.b.append(bias)

    # Forward propagation

    def forward(self, X):

        A = [X]

        for i in range(len(self.W)):

            Z = A[-1] @ self.W[i] + self.b[i]

            if i < len(self.W)-1:

                output = np.tanh(Z)

            else:

                output = Z

            A.append(output)

        return A[-1], A

    # Loss function

    def loss(self, X, Y):

        prediction, _ = self.forward(X)

        mse = 0.5 * np.mean(
            (prediction - Y)**2
        )

        regularization = 0.5 * L2 * sum(
            np.sum(w**2) for w in self.W
        )

        return mse + regularization

    # Backpropagation

    def backward(self, A, Y):

        n = Y.shape[0]

        delta = (A[-1] - Y) / n

        grad_W = [None] * len(self.W)
        grad_b = [None] * len(self.W)

        for k in reversed(range(len(self.W))):

            grad_W[k] = (
                A[k].T @ delta
                + L2 * self.W[k]
            )

            grad_b[k] = delta.sum(
                axis=0,
                keepdims=True
            )

            if k > 0:

                delta = (
                    delta @ self.W[k].T
                ) * (
                    1 - A[k]**2
                )

        return grad_W, grad_b

    def predict(self, X):

        return self.forward(X)[0]


# ==========================================
# 5. ADAM OPTIMIZER
# ==========================================

class Adam:

    def __init__(self, model):

        self.beta1 = 0.9
        self.beta2 = 0.999
        self.epsilon = 1e-8

        self.t = 0

        self.mW = [
            np.zeros_like(w) for w in model.W
        ]

        self.vW = [
            np.zeros_like(w) for w in model.W
        ]

        self.mb = [
            np.zeros_like(b) for b in model.b
        ]

        self.vb = [
            np.zeros_like(b) for b in model.b
        ]

    def update(self, model, grad_W, grad_b, lr):

        self.t += 1

        for i in range(len(model.W)):

            self.mW[i] = (
                self.beta1 * self.mW[i]
                + (1-self.beta1) * grad_W[i]
            )

            self.vW[i] = (
                self.beta2 * self.vW[i]
                + (1-self.beta2) * grad_W[i]**2
            )

            self.mb[i] = (
                self.beta1 * self.mb[i]
                + (1-self.beta1) * grad_b[i]
            )

            self.vb[i] = (
                self.beta2 * self.vb[i]
                + (1-self.beta2) * grad_b[i]**2
            )

            mw = self.mW[i] / (
                1-self.beta1**self.t
            )

            vw = self.vW[i] / (
                1-self.beta2**self.t
            )

            mb = self.mb[i] / (
                1-self.beta1**self.t
            )

            vb = self.vb[i] / (
                1-self.beta2**self.t
            )

            model.W[i] -= (
                lr * mw / (np.sqrt(vw) + self.epsilon)
            )

            model.b[i] -= (
                lr * mb / (np.sqrt(vb) + self.epsilon)
            )


# ==========================================
# 6. GRADIENT CHECKING
# ==========================================

def gradient_check():

    rng = np.random.default_rng(123)

    X = rng.normal(size=(5, 2))
    Y = rng.normal(size=(5, 1))

    model = MLP()

    # Use a smaller network for checking
    model.W = [
        rng.normal(size=(2, 8)) * 0.1,
        rng.normal(size=(8, 8)) * 0.1,
        rng.normal(size=(8, 1)) * 0.1
    ]

    model.b = [
        np.zeros((1, 8)),
        np.zeros((1, 8)),
        np.zeros((1, 1))
    ]

    _, A = model.forward(X)

    gW, gb = model.backward(A, Y)

    h = 1e-5
    worst_error = 0

    parameters = []

    for i in range(len(model.W)):
        parameters.append((model.W[i], gW[i]))
        parameters.append((model.b[i], gb[i]))

    for parameter, analytic in parameters:

        for index in np.ndindex(parameter.shape):

            original = parameter[index]

            parameter[index] = original + h
            plus = model.loss(X, Y)

            parameter[index] = original - h
            minus = model.loss(X, Y)

            parameter[index] = original

            numerical = (plus - minus) / (2*h)

            relative_error = abs(
                numerical - analytic[index]
            ) / max(
                1e-8,
                abs(numerical) + abs(analytic[index])
            )

            worst_error = max(
                worst_error,
                relative_error
            )

    print(
        "Gradient check error:",
        worst_error
    )

    return worst_error


# ==========================================
# 7. EVALUATION METRICS
# ==========================================

def evaluate(Y, prediction):

    error = prediction - Y

    mse = np.mean(error**2)

    rmse = np.sqrt(mse)

    mae = np.mean(np.abs(error))

    max_error = np.max(np.abs(error))

    r2 = 1 - (
        np.sum(error**2)
        / np.sum((Y - Y.mean())**2)
    )

    return mse, rmse, mae, max_error, r2


# ==========================================
# 8. TRAINING THE MODEL
# ==========================================

def train_model(name):

    print("\nTraining:", name)

    (
        X_train, Y_train,
        X_val, Y_val,
        X_test, Y_test
    ) = generate_dataset(name)

    # Standardization

    xs = Standardizer().fit(X_train)
    ys = Standardizer().fit(Y_train)

    X_train = xs.transform(X_train)
    X_val = xs.transform(X_val)
    X_test = xs.transform(X_test)

    Y_train = ys.transform(Y_train)
    Y_val = ys.transform(Y_val)

    # Initialize network

    model = MLP()

    optimizer = Adam(model)

    train_losses = []
    val_losses = []

    rng = np.random.default_rng(7)

    # Training loop

    for epoch in range(EPOCHS):

        indices = rng.permutation(len(X_train))

        # Cosine learning rate decay

        lr = 1e-5 + 0.5 * (
            LEARNING_RATE - 1e-5
        ) * (
            1 + np.cos(np.pi * epoch / EPOCHS)
        )

        for start in range(0, len(indices), BATCH_SIZE):

            batch = indices[start:start+BATCH_SIZE]

            xb = X_train[batch]
            yb = Y_train[batch]

            _, A = model.forward(xb)

            grad_W, grad_b = model.backward(A, yb)

            optimizer.update(
                model,
                grad_W,
                grad_b,
                lr
            )

        train_losses.append(
            model.loss(X_train, Y_train)
        )

        val_losses.append(
            model.loss(X_val, Y_val)
        )

        if (epoch+1) % 50 == 0:

            print(
                f"Epoch {epoch+1}/{EPOCHS} "
                f"Training Loss: {train_losses[-1]:.6f} "
                f"Validation Loss: {val_losses[-1]:.6f}"
            )

    # Prediction

    prediction_scaled = model.predict(X_test)

    prediction = ys.inverse_transform(
        prediction_scaled
    )

    actual = ys.inverse_transform(Y_train)

    # Metrics

    Y_original = (
        Y_test * ys.std + ys.mean
    )

    metrics = evaluate(Y_original, prediction)

    print("\nRESULTS FOR", name)

    print("MSE       :", metrics[0])
    print("RMSE      :", metrics[1])
    print("MAE       :", metrics[2])
    print("Maximum AE:", metrics[3])
    print("R2 Score  :", metrics[4])

    # ======================================
    # 9. LOSS GRAPH
    # ======================================

    plt.figure(figsize=(8, 5))

    plt.plot(train_losses, label="Training Loss")
    plt.plot(val_losses, label="Validation Loss")

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(name + " Training and Validation Loss")

    plt.yscale("log")
    plt.legend()
    plt.grid()

    plt.savefig(
        f"outputs/{name}_loss.png"
    )

    plt.close()

    # ======================================
    # 10. 3D SURFACE GRAPH
    # ======================================

    domains = {
        "Egg-Crate": (-np.pi, np.pi),
        "Ripple": (-2*np.pi, 2*np.pi),
        "Himmelblau": (-4, 4)
    }

    low, high = domains[name]

    grid = np.linspace(low, high, 60)

    gx, gy = np.meshgrid(grid, grid)

    grid_X = np.column_stack([
        gx.ravel(),
        gy.ravel()
    ])

    grid_scaled = xs.transform(grid_X)

    grid_prediction = model.predict(grid_scaled)

    grid_prediction = ys.inverse_transform(
        grid_prediction
    ).reshape(gx.shape)

    ground_truth = surface_function(
        name, gx, gy
    )

    fig = plt.figure(figsize=(12, 5))

    ax1 = fig.add_subplot(121, projection="3d")

    ax1.plot_surface(
        gx, gy, ground_truth,
        cmap="viridis"
    )

    ax1.set_title("Ground Truth - " + name)

    ax2 = fig.add_subplot(122, projection="3d")

    ax2.plot_surface(
        gx, gy, grid_prediction,
        cmap="viridis"
    )

    ax2.set_title("MLP Prediction - " + name)

    plt.tight_layout()

    plt.savefig(
        f"outputs/{name}_surface.png"
    )

    plt.close()

    # ======================================
    # 11. ERROR HEATMAP
    # ======================================

    error = np.abs(
        ground_truth - grid_prediction
    )

    plt.figure(figsize=(7, 5))

    plt.imshow(
        error,
        origin="lower",
        extent=[low, high, low, high],
        aspect="auto"
    )

    plt.colorbar(label="Absolute Error")

    plt.xlabel("X")
    plt.ylabel("Y")

    plt.title(name + " Error Heatmap")

    plt.savefig(
        f"outputs/{name}_error.png"
    )

    plt.close()

    return metrics


# ==========================================
# 12. MAIN PROGRAM
# ==========================================

if __name__ == "__main__":

    print("="*55)

    print("MLP BACKPROPAGATION ENGINE")

    print("NON-LINEAR SURFACE APPROXIMATION")

    print("="*55)

    print("\nChecking Backpropagation...")

    gradient_check()

    results = {}

    surfaces = [
        "Egg-Crate",
        "Ripple",
        "Himmelblau"
    ]

    for surface in surfaces:

        results[surface] = train_model(surface)

    print("\nFINAL PERFORMANCE SUMMARY")

    print("-"*65)

    print(
        f"{'Surface':<15} {'MSE':>10} "
        f"{'RMSE':>10} {'MAE':>10} {'R2':>10}"
    )

    for name, values in results.items():

        print(
            f"{name:<15} "
            f"{values[0]:>10.5f} "
            f"{values[1]:>10.5f} "
            f"{values[2]:>10.5f} "
            f"{values[4]:>10.5f}"
        )

    print("\nAll graphs saved in outputs folder.")

    print("PROJECT COMPLETED SUCCESSFULLY!")

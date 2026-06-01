# ============================================================
# 04 - Object-Oriented Programming for ML/AI
# ============================================================
# Almost every ML framework (PyTorch, Keras) is built on OOP.
# Understanding classes is essential for building custom models.

# --- 1. Basic Class ---
class NeuralNetwork:
    """A simple neural network skeleton."""

    # Class variable (shared by all instances)
    framework = "pure-python"

    def __init__(self, input_size: int, hidden_size: int, output_size: int):
        """Initialize layer sizes and weights placeholder."""
        self.input_size  = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.weights     = None    # would be numpy arrays in practice
        self.is_trained  = False

    def summary(self):
        """Print model architecture."""
        print(f"Model Architecture:")
        print(f"  Input  layer : {self.input_size}  neurons")
        print(f"  Hidden layer : {self.hidden_size} neurons")
        print(f"  Output layer : {self.output_size}  neurons")

    def train(self, epochs: int = 10):
        """Simulate training."""
        print(f"Training for {epochs} epochs...")
        self.is_trained = True
        print("Training complete.")

    def predict(self, x):
        """Run a forward pass (placeholder)."""
        if not self.is_trained:
            raise RuntimeError("Model must be trained before prediction.")
        return f"Prediction for input of size {len(x)}"

    def __repr__(self):
        """How the object prints."""
        return f"NeuralNetwork({self.input_size} → {self.hidden_size} → {self.output_size})"


# Usage
model = NeuralNetwork(input_size=784, hidden_size=128, output_size=10)
model.summary()
model.train(epochs=5)
print(model.predict([0.1] * 784))
print(model)   # calls __repr__

print("---")

# --- 2. Inheritance ---
class LinearRegression(NeuralNetwork):
    """Inherits from NeuralNetwork, adds regression-specific behavior."""

    def __init__(self, input_size: int):
        # Call parent constructor — output is always 1 for regression
        super().__init__(input_size=input_size, hidden_size=0, output_size=1)
        self.coefficients = []

    def fit(self, X, y):
        """Train the regression model."""
        self.is_trained = True
        print(f"LinearRegression fitted on {len(y)} samples.")

    def summary(self):
        """Override parent summary for regression context."""
        print(f"Linear Regression | Features: {self.input_size}")


lr_model = LinearRegression(input_size=10)
lr_model.summary()

print("---")

# --- 3. Data Class (clean way to store structured data) ---
from dataclasses import dataclass, field

@dataclass
class TrainingConfig:
    """Stores all hyperparameters for a training run."""
    model_name    : str   = "ResNet"
    epochs        : int   = 50
    learning_rate : float = 0.001
    batch_size    : int   = 32
    optimizer     : str   = "adam"
    dropout       : float = 0.3
    tags          : list  = field(default_factory=list)

    def to_dict(self) -> dict:
        return self.__dict__


cfg = TrainingConfig(epochs=100, learning_rate=0.0005)
print(cfg)
print(cfg.to_dict())

print("---")

# --- 4. Static & Class Methods ---
class DataUtils:
    """Utility class — no instance needed."""

    @staticmethod
    def normalize(values: list) -> list:
        """Min-max normalization."""
        min_v = min(values)
        max_v = max(values)
        return [(v - min_v) / (max_v - min_v) for v in values]

    @classmethod
    def from_csv_row(cls, row: str):
        """Alternative constructor from a CSV string."""
        values = list(map(float, row.split(",")))
        return values


data   = [10, 20, 30, 40, 50]
normed = DataUtils.normalize(data)
print(normed)   # [0.0, 0.25, 0.5, 0.75, 1.0]

row    = DataUtils.from_csv_row("1.0,2.5,3.7")
print(row)      # [1.0, 2.5, 3.7]

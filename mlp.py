import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

def f_true(x):
    return np.sin(2 * np.pi * x)

def make_data(num_points=100, x_range=(0.0, 1.0), sigma_y=0.0, seed=0):
    rng = np.random.default_rng(seed)
    x = np.linspace(x_range[0], x_range[1], num_points)
    y = f_true(x)
    if sigma_y > 0:
        y = y + rng.normal(0.0, sigma_y, size=y.shape)
    return x, y

def get_activation(name: str):
    name = name.lower()
    if name == "tanh":
        return nn.Tanh()
    if name == "relu":
        return nn.ReLU()
    if name == "gelu":
        return nn.GELU()
    raise ValueError(f"Unknown activation: {name}")

class FlexibleMLP(nn.Module):
    def __init__(self, hidden_units=32, depth=2, activation="tanh"):
        super().__init__()
        act = get_activation(activation)

        layers = []
        layers.append(nn.Linear(1, hidden_units))
        layers.append(act)

        for _ in range(depth - 1):
            layers.append(nn.Linear(hidden_units, hidden_units))
            layers.append(act)

        layers.append(nn.Linear(hidden_units, 1))
        self.net = nn.Sequential(*layers)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.net(x)

def train_model(x_train, y_train, model_cfg, lr=1e-3, num_epochs=1000, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)

    x_t = torch.tensor(x_train, dtype=torch.float32).view(-1, 1)
    y_t = torch.tensor(y_train, dtype=torch.float32).view(-1, 1)

    model = FlexibleMLP(**model_cfg)
    criterion = nn.MSELoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr)

    loss_history = []
    for _ in range(num_epochs):
        model.train()
        optimizer.zero_grad()
        pred = model(x_t)
        loss = criterion(pred, y_t)
        loss.backward()
        optimizer.step()
        loss_history.append(loss.item())

    return model, loss_history

def predict(model, x):
    with torch.no_grad():
        x_t = torch.tensor(x, dtype=torch.float32).view(-1, 1)
        y = model(x_t).cpu().numpy().reshape(-1)
    return y

def mse(a, b):
    a = np.asarray(a); b = np.asarray(b)
    return float(np.mean((a - b) ** 2))

def run_study(
    study_title,
    configs,
    base_data_cfg,
    lr=1e-3,
    num_epochs=1000,
    seed=42,
    extrapolate=False
):
    x_train, y_train = make_data(**base_data_cfg)

    if extrapolate:
        x_eval = np.linspace(-1, 2, 600)
    else:
        x_eval = np.linspace(base_data_cfg["x_range"][0], base_data_cfg["x_range"][1], 400)

    y_eval_true = f_true(x_eval)

    preds = []
    losses = []
    labels = []
    mses = []

    for label, model_cfg, data_override in configs:
        data_cfg = dict(base_data_cfg)
        data_cfg.update(data_override)
        x_tr, y_tr = make_data(**data_cfg)

        model, loss_hist = train_model(
            x_train=x_tr,
            y_train=y_tr,
            model_cfg=model_cfg,
            lr=lr,
            num_epochs=num_epochs,
            seed=seed
        )

        y_pred = predict(model, x_eval)

        mask_train_domain = (x_eval >= base_data_cfg["x_range"][0]) & (x_eval <= base_data_cfg["x_range"][1])
        mse_in = mse(y_pred[mask_train_domain], y_eval_true[mask_train_domain])

        labels.append(label + f" (MSE_in={mse_in:.4f})")
        preds.append(y_pred)
        losses.append(loss_hist)
        mses.append(mse_in)

    plt.figure(figsize=(12, 5))
    plt.plot(x_eval, y_eval_true, color="black", linewidth=3, label="True y = sin(2πx)")
    for lab, y_pred in zip(labels, preds):
        plt.plot(x_eval, y_pred, linewidth=2, linestyle="--", label=lab)

    if not extrapolate:
        plt.scatter(x_train, y_train, s=15, alpha=0.45, label="Train samples")

    if extrapolate:
        plt.axvline(0, linestyle=":", linewidth=2)
        plt.axvline(1, linestyle=":", linewidth=2)
        plt.axvspan(0, 1, alpha=0.08, label="Train domain [0,1]")

    plt.title(study_title + (" (with extrapolation)" if extrapolate else ""))
    plt.xlabel("x")
    plt.ylabel("y")
    plt.legend()
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(12, 4))
    for lab, loss_hist in zip(labels, losses):
        plt.plot(loss_hist, label=lab)
    plt.title(study_title + " - Training loss")
    plt.xlabel("epoch")
    plt.ylabel("MSE loss")
    plt.legend()
    plt.tight_layout()
    plt.show()

base_data_cfg = dict(
    num_points=100,
    x_range=(0.0, 1.0),
    sigma_y=0.0,
    seed=0
)

configs_width = [
    ("hidden=16",  dict(hidden_units=16,  depth=2, activation="tanh"), {}),
    ("hidden=32",  dict(hidden_units=32,  depth=2, activation="tanh"), {}),
    ("hidden=128", dict(hidden_units=128, depth=2, activation="tanh"), {}),
]

configs_depth = [
    ("depth=1", dict(hidden_units=32, depth=1, activation="tanh"), {}),
    ("depth=2", dict(hidden_units=32, depth=2, activation="tanh"), {}),
    ("depth=4", dict(hidden_units=32, depth=4, activation="tanh"), {}),
]

configs_act = [
    ("act=tanh", dict(hidden_units=32, depth=2, activation="tanh"), {}),
    ("act=relu", dict(hidden_units=32, depth=2, activation="relu"), {}),
    ("act=gelu", dict(hidden_units=32, depth=2, activation="gelu"), {}),
]

configs_points = [
    ("N=50",  dict(hidden_units=32, depth=2, activation="tanh"), {"num_points": 50}),
    ("N=100", dict(hidden_units=32, depth=2, activation="tanh"), {"num_points": 100}),
    ("N=300", dict(hidden_units=32, depth=2, activation="tanh"), {"num_points": 300}),
]

run_study("Width comparison on [0,1]", configs_width, base_data_cfg, num_epochs=1000, extrapolate=False)

run_study("Activation comparison", configs_act, base_data_cfg, num_epochs=1000, extrapolate=True)



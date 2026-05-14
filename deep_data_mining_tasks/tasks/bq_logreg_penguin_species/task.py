import sys
import random
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def get_task_metadata():
    return {
        "id": "bq_logreg_penguin_species",
        "algorithm": "Logistic Regression",
        "source": "BigQuery public dataset",
        "target": "species",
    }


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_bigquery_data():
    """Load penguin data from Google BigQuery public datasets."""
    from google.cloud import bigquery

    query = """
    SELECT
      culmen_length_mm,
      culmen_depth_mm,
      flipper_length_mm,
      body_mass_g,
      species
    FROM `bigquery-public-data.ml_datasets.penguins`
    WHERE
      culmen_length_mm IS NOT NULL
      AND culmen_depth_mm IS NOT NULL
      AND flipper_length_mm IS NOT NULL
      AND body_mass_g IS NOT NULL
      AND species IS NOT NULL
    """

    client = bigquery.Client()
    df = client.query(query).to_dataframe()
    return df


def make_dataloaders(batch_size=16):
    df = load_bigquery_data()

    X = df[["culmen_length_mm", "culmen_depth_mm", "flipper_length_mm", "body_mass_g"]].values.astype(np.float32)
    y_raw = df["species"].astype("category")
    y = y_raw.cat.codes.values.astype(np.int64)

    X = (X - X.mean(axis=0)) / X.std(axis=0)

    X = torch.tensor(X)
    y = torch.tensor(y)

    n = len(X)
    split = int(0.8 * n)

    train_ds = TensorDataset(X[:split], y[:split])
    val_ds = TensorDataset(X[split:], y[split:])

    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True),
        DataLoader(val_ds, batch_size=batch_size),
    )


def build_model():
    return nn.Linear(4, 3)


def train(model, train_loader, device, epochs=200, lr=0.01):
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    for _ in range(epochs):
        model.train()
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            logits = model(X)
            loss = loss_fn(logits, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    return model


def evaluate(model, loader, device):
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            logits = model(X)
            preds = torch.argmax(logits, dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)

    accuracy = correct / total
    return {"accuracy": accuracy}


def predict(model, X, device):
    model.eval()
    with torch.no_grad():
        logits = model(X.to(device))
        return torch.argmax(logits, dim=1).cpu()


def save_artifacts(model, path="bq_logreg_model.pt"):
    torch.save(model.state_dict(), path)


if __name__ == "__main__":
    try:
        set_seed()
        device = get_device()

        train_loader, val_loader = make_dataloaders()
        model = build_model()
        model = train(model, train_loader, device)

        train_metrics = evaluate(model, train_loader, device)
        val_metrics = evaluate(model, val_loader, device)

        print("Train metrics:", train_metrics)
        print("Validation metrics:", val_metrics)

        assert val_metrics["accuracy"] > 0.75

        save_artifacts(model)
        sys.exit(0)

    except Exception as e:
        print("FAILED:", e)
        sys.exit(1)

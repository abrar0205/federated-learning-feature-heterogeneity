"""Entry point: run one federated experiment (FedAvg or FedBN) from a config.

Usage:
    python src/main.py --config configs/fedavg_feature_skew.yaml
    python src/main.py --config configs/fedbn_feature_skew.yaml

The federated loop implemented here:
    1. Server initialises the global model.
    2. Server broadcasts the (shared) parameters to every client.
    3. Each client trains locally on its own styled CIFAR-10 subset.
    4. Clients return their updated weights.
    5. Server aggregates the weights (FedAvg: all; FedBN: all but BatchNorm).
    6. Server broadcasts the aggregated parameters and everyone is evaluated.
    7. Repeat for the configured number of communication rounds.
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import yaml

# Make sibling packages importable when run as `python src/main.py`.
sys.path.append(str(Path(__file__).resolve().parent))

from data.cifar10_clients import make_client_loaders          # noqa: E402
from federated.client import Client                           # noqa: E402
from federated.fedavg import FedAvg                           # noqa: E402
from federated.fedbn import FedBN                              # noqa: E402
from federated.server import Server                           # noqa: E402
from models.simple_cnn import SimpleCNN                       # noqa: E402
from utils import count_parameters, get_device, set_seed      # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
STRATEGIES = {"fedavg": FedAvg, "fedbn": FedBN}


def resolve_path(path_like: str) -> Path:
    """Resolve a config path relative to the repository root if not absolute."""
    p = Path(path_like)
    return p if p.is_absolute() else (REPO_ROOT / p)


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def evaluate_all_clients(clients: List[Client]) -> Dict[str, object]:
    """Evaluate every client and compute both per-client and aggregate metrics.

    * Per-client accuracy uses the model that client would actually deploy:
        - FedAvg -> the shared global model,
        - FedBN  -> shared feature extractor + that client's local BatchNorm.
    * The "global" accuracy/loss is the sample-weighted aggregate over the union
      of all clients' test sets, giving one comparable number for both methods.
    """
    per_client_acc: List[float] = []
    total_correct = 0
    total_loss = 0.0
    total_samples = 0

    for client in clients:
        acc, _avg_loss, correct, sum_loss, n = client.evaluate()
        per_client_acc.append(acc)
        total_correct += correct
        total_loss += sum_loss
        total_samples += n

    return {
        "global_acc": total_correct / total_samples,
        "global_loss": total_loss / total_samples,
        "mean_client_acc": float(np.mean(per_client_acc)),
        "std_client_acc": float(np.std(per_client_acc)),
        "per_client_acc": per_client_acc,
    }


def save_results(csv_path: Path, rows: List[dict], algorithm: str) -> None:
    """Append this run's rows to the CSV, replacing any previous run of the same
    algorithm so re-running does not create duplicates."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df_new = pd.DataFrame(rows)

    if csv_path.exists():
        try:
            df_old = pd.read_csv(csv_path)
            df_old = df_old[df_old.get("algorithm") != algorithm]
            # Only concatenate previous rows if any remain, to avoid the pandas
            # FutureWarning about concatenating empty / all-NA frames.
            df = pd.concat([df_old, df_new], ignore_index=True) if not df_old.empty else df_new
        except pd.errors.EmptyDataError:
            df = df_new
    else:
        df = df_new

    df = df.sort_values(["algorithm", "round"]).reset_index(drop=True)
    df.to_csv(csv_path, index=False)


def run(config_path: str) -> None:
    cfg = load_config(config_path)

    algorithm = cfg["algorithm"].lower()
    if algorithm not in STRATEGIES:
        raise ValueError(f"Unknown algorithm {algorithm!r}. Choose from {list(STRATEGIES)}.")

    seed = int(cfg.get("seed", 42))
    set_seed(seed)
    device = get_device(cfg.get("device", "auto"))

    num_clients = int(cfg.get("num_clients", 5))
    rounds = int(cfg.get("rounds", 10))
    local_epochs = int(cfg.get("local_epochs", 1))
    batch_size = int(cfg.get("batch_size", 64))
    lr = float(cfg.get("lr", 0.01))
    momentum = float(cfg.get("momentum", 0.9))
    data_root = str(resolve_path(cfg.get("data_root", "data")))
    results_csv = resolve_path(cfg.get("results_csv", "experiments/results.csv"))
    train_spc = cfg.get("train_samples_per_client", 2000)
    test_spc = cfg.get("test_samples_per_client", 1000)

    print("=" * 70)
    print(f"Algorithm            : {algorithm.upper()}")
    print(f"Device               : {device}")
    print(f"Clients / Rounds     : {num_clients} / {rounds}")
    print(f"Local epochs / Batch : {local_epochs} / {batch_size}")
    print(f"LR / Momentum        : {lr} / {momentum}")
    print(f"Seed                 : {seed}")
    print("=" * 70)

    # ---- Data ------------------------------------------------------------
    train_loaders, test_loaders, styles = make_client_loaders(
        data_root=data_root,
        num_clients=num_clients,
        batch_size=batch_size,
        train_samples_per_client=train_spc,
        test_samples_per_client=test_spc,
        seed=seed,
    )
    print("Client feature styles:")
    for i, style in enumerate(styles):
        print(f"  client {i}: {style}")

    # ---- Model / strategy / server --------------------------------------
    global_model = SimpleCNN(num_classes=10).to(device)
    print(f"Model trainable parameters: {count_parameters(global_model):,}")

    strategy = STRATEGIES[algorithm](global_model)
    server = Server(global_model)
    if strategy.exclude_keys:
        print(f"FedBN keeps {len(strategy.exclude_keys)} BatchNorm tensors local (not aggregated).")

    # ---- Clients (each with its own persistent model) --------------------
    clients: List[Client] = []
    for i in range(num_clients):
        client_model = SimpleCNN(num_classes=10).to(device)
        clients.append(
            Client(
                client_id=i,
                model=client_model,
                train_loader=train_loaders[i],
                test_loader=test_loaders[i],
                style=styles[i],
                device=device,
                lr=lr,
                momentum=momentum,
            )
        )

    # ---- Federated training loop ----------------------------------------
    rows: List[dict] = []
    for rnd in range(1, rounds + 1):
        # (2) Broadcast shared parameters (BatchNorm withheld under FedBN).
        broadcast_state = server.get_broadcast_state(strategy.exclude_keys)

        client_states: List[Dict[str, torch.Tensor]] = []
        client_weights: List[float] = []
        for client in clients:
            client.set_parameters(broadcast_state)      # (2) receive
            state = client.train(local_epochs)          # (3) local training
            client_states.append(state)                 # (4) return weights
            client_weights.append(client.num_samples)

        # (5) Aggregate.
        aggregated_state = strategy.aggregate(client_states, client_weights)
        server.update(aggregated_state)

        # (6) Broadcast aggregated params, then evaluate everyone.
        eval_state = server.get_broadcast_state(strategy.exclude_keys)
        for client in clients:
            client.set_parameters(eval_state)
        metrics = evaluate_all_clients(clients)

        row = {
            "round": rnd,
            "algorithm": algorithm,
            "global_acc": round(metrics["global_acc"], 4),
            "global_loss": round(metrics["global_loss"], 4),
            "mean_client_acc": round(metrics["mean_client_acc"], 4),
            "std_client_acc": round(metrics["std_client_acc"], 4),
        }
        for i, acc in enumerate(metrics["per_client_acc"]):
            row[f"client{i}_acc"] = round(acc, 4)
        rows.append(row)

        print(
            f"[{algorithm.upper()}] round {rnd:2d}/{rounds} | "
            f"global_acc={row['global_acc']:.4f} | global_loss={row['global_loss']:.4f} | "
            f"mean_client_acc={row['mean_client_acc']:.4f} | std={row['std_client_acc']:.4f}"
        )

    # ---- Persist results -------------------------------------------------
    save_results(results_csv, rows, algorithm)
    print(f"\nSaved results to: {results_csv}")
    print("Done.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Federated learning benchmark: FedAvg vs FedBN.")
    parser.add_argument("--config", required=True, help="Path to a YAML config file.")
    args = parser.parse_args()
    run(args.config)


if __name__ == "__main__":
    main()

import csv
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.model_selection import KFold, train_test_split
from torch.utils.data import DataLoader

from src.ProtoPGTN.gated_transformer_imp import Gated_Transformer
from src.utils.helpers_imp import load_ts_file
from src.utils.settings_imp import (
    args,
    data_length,
    dataset_name,
    experiment_run,
    num_classes,
    num_dimensions,
    test_file,
    train_file,
)
from src.utils.TimeSeriesDataset_imp import TimeSeriesDataset


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class ProtoLayer(nn.Module):
    def __init__(self, n_proto, proto_dim):
        super().__init__()
        self.prototypes = nn.Parameter(torch.randn(n_proto, proto_dim))
        self.n_proto = n_proto
        self.proto_dim = proto_dim
        self.epsilon = 1e-4

    def forward(self, x):
        x_norm = F.normalize(x, p=2, dim=1)
        p_norm = F.normalize(self.prototypes, p=2, dim=1)
        sim_scores = torch.mm(x_norm, p_norm.t())
        return 1 - sim_scores


class ProtoPGTN(nn.Module):
    def __init__(
        self,
        num_classes,
        num_dimensions,
        num_prototypes=None,
        feature_dim=None,
    ):
        super(ProtoPGTN, self).__init__()
        num_prototypes = args.num_prototypes if num_prototypes is None else num_prototypes
        feature_dim = args.feature_dim if feature_dim is None else feature_dim
        self.num_prototypes_per_class = num_prototypes

        self.features = Gated_Transformer(
            d_model=args.d_model,
            d_input=data_length,
            d_channel=num_dimensions,
            d_hidden=args.d_hidden,
            q=args.q,
            v=args.v,
            h=args.h,
            N=args.N,
            device="cuda" if torch.cuda.is_available() else "cpu",
            dropout=args.dropout,
            pe=True,
            mask=False,
        )

        self.feature_adapter = nn.Sequential(
            nn.LazyLinear(feature_dim),
            nn.LayerNorm(feature_dim),
            nn.GELU(),
        )
        self.proto_layer = ProtoLayer(num_classes * num_prototypes, feature_dim)
        self.fc_layer = nn.Linear(num_classes * num_prototypes, num_classes)
        with torch.no_grad():
            self.fc_layer.weight.zero_()
            self.fc_layer.bias.zero_()
            for c in range(num_classes):
                start = c * num_prototypes
                end = start + num_prototypes
                self.fc_layer.weight[c, start:end] = 1.0

    def forward(self, x):
        """
        x: (B, C, L) from the dataloader
        """
        x = x.transpose(1, 2)  # -> (B, L, C)

        encoding = self.features(x, stage="train" if self.training else "test")
        encoding = self.feature_adapter(encoding)

        dist = self.proto_layer(encoding)
        sim_scores = torch.log10((dist + 1.0) / (dist + self.proto_layer.epsilon))
        output = self.fc_layer(sim_scores)
        return output

    def project_prototypes_batched(self, x, y, batch_size=32):
        """
        Project each prototype to the nearest training encoding.
        x: (N, C, L)
        y: (N,)
        """
        x = x.transpose(1, 2)  # -> (N, L, C)

        with torch.no_grad():
            prototypes = F.normalize(self.proto_layer.prototypes, p=2, dim=1)
            n_proto = self.proto_layer.n_proto

            max_sims = torch.full((n_proto,), -float("inf"), device=x.device)
            max_indices = torch.full((n_proto,), -1, dtype=torch.long, device=x.device)

            print("Projecting prototypes (cosine, batched)...")

            num_samples = x.size(0)
            for start in range(0, num_samples, batch_size):
                end = min(start + batch_size, num_samples)
                x_batch = x[start:end]
                y_batch = y[start:end]

                enc = self.features(
                    x_batch, stage="train" if self.training else "test"
                )
                enc = self.feature_adapter(enc)
                enc = F.normalize(enc, p=2, dim=1)

                sim_matrix = torch.mm(enc, prototypes.t())

                for proto_id in range(n_proto):
                    proto_class = proto_id // self.num_prototypes_per_class
                    class_mask = y_batch == proto_class
                    valid_sims = sim_matrix[class_mask, proto_id]
                    batch_valid_idx = torch.where(class_mask)[0]

                    if valid_sims.numel() == 0:
                        continue

                    batch_max_sim, local_idx = torch.max(valid_sims, dim=0)
                    batch_max_idx = batch_valid_idx[local_idx]
                    if batch_max_sim > max_sims[proto_id]:
                        max_sims[proto_id] = batch_max_sim
                        max_indices[proto_id] = start + batch_max_idx

                print(f"{min(end, num_samples)}/{num_samples}", end="\r")

            self.proto_info = []
            for proto_id in range(n_proto):
                max_idx = max_indices[proto_id].item()
                if max_idx < 0:
                    continue
                max_sim = max_sims[proto_id].item()

                raw_feature = self.feature_adapter(
                    self.features(x[[max_idx]], stage="train" if self.training else "test")
                ).squeeze(0)

                self.proto_layer.prototypes.data[proto_id] = raw_feature

                self.proto_info.append(
                    (
                        proto_id,
                        max_idx,
                        y[max_idx].item(),
                        max_sim,
                    )
                )

            print(f"\nProjected {n_proto} prototypes")
            print(
                f"Average max similarity: {np.mean([row[3] for row in self.proto_info]):.4f}"
            )


def check_gpu_usage():
    if torch.cuda.is_available():
        print(
            f"GPU Usage: {torch.cuda.memory_allocated() / 1e6:.2f} MB allocated / "
            f"{torch.cuda.memory_reserved() / 1e6:.2f} MB reserved"
        )
        try:
            print(f"CUDA Memory Cached: {torch.cuda.memory_reserved() / 1e6:.2f} MB")
        except Exception:
            pass
    else:
        print("CUDA is not available. Running on CPU.")


def construct_ProtoPGTN(num_classes, num_dimensions):
    return ProtoPGTN(
        num_classes=num_classes,
        num_dimensions=num_dimensions,
        num_prototypes=args.num_prototypes,
        feature_dim=args.feature_dim,
    )


def train(model, train_loader: DataLoader, epoch, device, optimizer, criterion):
    model.train()
    running_loss = 0.0
    num_batches = 0

    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device).float(), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        num_batches += 1

    avg_loss = running_loss / max(num_batches, 1)
    print(f"Train Epoch: {epoch} \tLoss: {avg_loss:.6f}")
    check_gpu_usage()


def test(model, test_loader, device, criterion, scheduler):
    model.eval()
    test_loss = 0.0
    correct = 0

    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device).float(), target.to(device)
            output = model(data)
            test_loss += criterion(output, target).item()
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()

    test_loss /= max(len(test_loader), 1)
    scheduler.step(test_loss)

    acc = correct / len(test_loader.dataset)
    print(
        f"Test set: Average loss: {test_loss:.4f}, Accuracy: {correct}/{len(test_loader.dataset)} ({100.0 * acc:.0f}%)"
    )
    return acc


def test_tuned_model():
    set_seed(args.random_seed)
    print(f"Running with random seed: {args.random_seed}")
    print("Loading datasets...")

    X_train_full, y_train_full = load_ts_file(train_file)

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full,
        y_train_full,
        test_size=0.2,
        random_state=args.random_seed,
        stratify=y_train_full if len(set(y_train_full)) > 1 else None,
    )

    train_dataset = TimeSeriesDataset(X_train, y_train)
    val_dataset = TimeSeriesDataset(X_val, y_val)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    X_test, y_test = load_ts_file(test_file)
    test_dataset = TimeSeriesDataset(X_test, y_test)
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = construct_ProtoPGTN(
        num_classes=num_classes,
        num_dimensions=num_dimensions,
    ).to(device)

    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5)
    criterion = nn.CrossEntropyLoss()

    projection_interval = 5
    best_val_acc = 0.0
    test_acc_at_best_val = 0.0

    save_name = (
        Path(__file__).resolve().parent
        / f"../../saved_models/protopgtn/best_models/{dataset_name}/{experiment_run}.pt"
    )
    proto_info_name = (
        Path(__file__).resolve().parent
        / f"../../saved_models/protopgtn/prototypes/{dataset_name}/{experiment_run}.csv"
    )

    save_name.parent.mkdir(parents=True, exist_ok=True)
    proto_info_name.parent.mkdir(parents=True, exist_ok=True)

    start_time = time.time()

    for epoch in range(args.num_epochs):
        train(model, train_loader, epoch, device, optimizer, criterion)

        projection = (epoch % projection_interval == 0) and epoch != 0
        if projection:
            x_all = torch.tensor(np.asarray(train_dataset.X), device=device)
            y_all = torch.tensor(np.asarray(train_dataset.y), device=device)
            model.project_prototypes_batched(x_all, y_all, batch_size=args.batch_size)

        val_acc = test(model, val_loader, device, criterion, scheduler)

        if val_acc > best_val_acc and projection:
            best_val_acc = val_acc
            test_acc = test(model, test_loader, device, criterion, scheduler)
            test_acc_at_best_val = test_acc
            print(f"New best validation acc: {best_val_acc:.4f}, Test acc: {test_acc:.4f}")

            torch.save(model.state_dict(), save_name)

            with open(proto_info_name, "w", newline="") as csvfile:
                protowriter = csv.writer(
                    csvfile, delimiter=" ", quotechar="|", quoting=csv.QUOTE_MINIMAL
                )
                protowriter.writerow(["prototype", "train_sample", "label", "similarity"])
                protowriter.writerows(model.proto_info)

    elapsed_time = time.time() - start_time
    print(f"Training time for {dataset_name}: {elapsed_time:.2f} seconds")

    result_file = Path("results/protopgtn/training_results_protopgtn.csv")
    result_file.parent.mkdir(parents=True, exist_ok=True)
    file_exists = result_file.exists()

    with open(result_file, "a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(
                [
                    "Dataset",
                    "Experiment",
                    "Training Time (s)",
                    "Best Val Acc",
                    "Test Acc at Best Val",
                ]
            )
        writer.writerow(
            [
                dataset_name,
                experiment_run,
                elapsed_time,
                best_val_acc,
                test_acc_at_best_val,
            ]
        )


def k_fold_cross_validation(k, model_class, train_data, device, criterion, args):
    X_train, y_train = train_data
    if isinstance(X_train, list):
        X_train = np.array(X_train)
    if isinstance(y_train, list):
        y_train = np.array(y_train)

    kf = KFold(n_splits=k, shuffle=True, random_state=args.random_seed)
    fold_accs = []

    for fold, (train_idx, val_idx) in enumerate(kf.split(X_train)):
        print(f"\n===== Fold {fold + 1} / {k} =====")

        X_train_fold, y_train_fold = X_train[train_idx], y_train[train_idx]
        X_val_fold, y_val_fold = X_train[val_idx], y_train[val_idx]

        train_dataset = TimeSeriesDataset(X_train_fold, y_train_fold)
        val_dataset = TimeSeriesDataset(X_val_fold, y_val_fold)

        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

        model = model_class(
            num_classes=num_classes,
            num_dimensions=num_dimensions,
            num_prototypes=args.num_prototypes,
            feature_dim=args.feature_dim,
        ).to(device)

        optimizer = optim.Adam(model.parameters(), lr=args.lr)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5)

        best_acc = 0.0
        projection_interval = 5

        for epoch in range(args.num_epochs):
            train(model, train_loader, epoch, device, optimizer, criterion)

            projection = (epoch % projection_interval == 0) and epoch != 0
            if projection:
                x_all = torch.tensor(np.asarray(train_dataset.X), device=device)
                y_all = torch.tensor(np.asarray(train_dataset.y), device=device)
                model.project_prototypes_batched(x_all, y_all, batch_size=args.batch_size)

            val_acc = test(model, val_loader, device, criterion, scheduler)
            if val_acc > best_acc:
                best_acc = val_acc
                print(f"Fold {fold + 1} Current Best Accuracy: {best_acc}")

        fold_accs.append(best_acc)

    avg_acc = np.mean(fold_accs)
    std_acc = np.std(fold_accs)
    print(f"\n==== {k}-Fold Results ====")
    print(f"Average Accuracy: {avg_acc:.4f}")
    print(f"Standard Deviation: {std_acc:.4f}")
    return avg_acc, std_acc


def hyperparameter_tuning():
    all_results = []
    d_model_values = [64, 128, 256]
    random_seeds = [0, 21]

    for d_model in d_model_values:
        for seed in random_seeds:
            print(f"\n===== Parameter Combination: d_model={d_model}, random_seed={seed} =====")
            args.d_model = d_model
            args.random_seed = seed
            set_seed(seed)

            X_train, y_train = load_ts_file(train_file)
            train_data = (X_train, y_train)

            avg_acc, std_acc = k_fold_cross_validation(
                k=5,
                model_class=ProtoPGTN,
                train_data=train_data,
                device="cuda" if torch.cuda.is_available() else "cpu",
                criterion=nn.CrossEntropyLoss(),
                args=args,
            )

            all_results.append(
                {
                    "dataset_name": dataset_name,
                    "d_model": d_model,
                    "random_seed": seed,
                    "avg_acc": avg_acc,
                    "std_acc": std_acc,
                }
            )

    print("\n===== Hyperparameter Tuning Results =====")
    for r in all_results:
        print(
            f"dataset={r['dataset_name']}, d_model={r['d_model']}, seed={r['random_seed']}, "
            f"Average Accuracy={r['avg_acc']:.4f}, Standard Deviation={r['std_acc']:.4f}"
        )

    results_file = "results/protopgtn/hyperparameter_tuning_results.csv"
    os.makedirs(Path(results_file).parent, exist_ok=True)
    write_header = not os.path.exists(results_file)

    with open(results_file, "a", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["dataset_name", "d_model", "random_seed", "avg_acc", "std_acc"],
        )
        if write_header:
            writer.writeheader()
        writer.writerows(all_results)


if __name__ == "__main__":
    if not args.hyperparameter_tuning:
        test_tuned_model()
    else:
        hyperparameter_tuning()

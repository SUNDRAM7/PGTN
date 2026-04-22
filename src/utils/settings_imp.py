import argparse
import json
from pathlib import Path

DEFAULT_DATASET_NAME = "ArticularyWordRecognition"


def _str2bool(value):
    if isinstance(value, bool):
        return value
    value = str(value).strip().lower()
    if value in {"true", "1", "yes", "y", "t"}:
        return True
    if value in {"false", "0", "no", "n", "f"}:
        return False
    raise argparse.ArgumentTypeError("Boolean value expected.")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="ProtoPGTN training configuration.")

    parser.add_argument("--dataset_name", type=str, default=DEFAULT_DATASET_NAME)
    parser.add_argument("--experiment_run", type=str, default="001")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_prototypes", type=int, default=2)
    parser.add_argument("--feature_dim", type=int, default=256)

    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--d_hidden", type=int, default=256)
    parser.add_argument("--q", type=int, default=8)
    parser.add_argument("--v", type=int, default=8)
    parser.add_argument("--h", type=int, default=4)
    parser.add_argument("--N", type=int, default=4)

    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--lr", type=float, default=5e-4)

    parser.add_argument("--pe", dest="pe", action="store_true")
    parser.add_argument("--no_pe", dest="pe", action="store_false")
    parser.set_defaults(pe=True)

    parser.add_argument("--mask", dest="mask", action="store_true")
    parser.add_argument("--no_mask", dest="mask", action="store_false")
    parser.set_defaults(mask=False)

    parser.add_argument("--num_runs", type=int, default=1)
    parser.add_argument("--random_seed", type=int, default=21)
    parser.add_argument("--num_epochs", type=int, default=150)
    parser.add_argument("--hyperparameter_tuning", type=int, default=0)

    args = parser.parse_args(argv)
    args.hyperparameter_tuning = bool(args.hyperparameter_tuning)
    return args


def load_config(dataset_name: str):
    base_dir = Path(__file__).resolve().parent
    config_path = base_dir / "dataset_configs.json"

    with open(config_path, "r", encoding="utf-8") as f:
        configs = json.load(f)

    for cfg in configs:
        if cfg["dataset_name"] == dataset_name:
            return cfg

    raise ValueError(f"Dataset '{dataset_name}' not found in dataset_configs.json")


args = parse_args()

dataset_name = args.dataset_name
experiment_run = args.experiment_run

config = load_config(dataset_name)
num_classes = config["num_classes"]
num_dimensions = config["num_dimensions"]
data_path = config["data_path"]
data_length = config["data_length"]

train_file = f"{data_path}{dataset_name}_TRAIN.ts"
test_file = f"{data_path}{dataset_name}_TEST.ts"

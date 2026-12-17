"""Compare frozen GraphCLIP with TRACE on the same test nodes."""

import argparse
import csv
import json
import os
from collections import defaultdict
from itertools import islice
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOCAL_MODEL = ROOT / "cache/hf/all-MiniLM-L6-v2"
DATASETS = json.loads((ROOT / "configs/datasets.json").read_text(encoding="utf-8"))
PROMPTS = json.loads((ROOT / "configs/prompts.json").read_text(encoding="utf-8"))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--dataset", choices=DATASETS, required=True)
    p.add_argument("--attack", choices=["clean", "PGD", "PRBCD"], default="clean")
    p.add_argument("--ratio", type=float, help="Perturbation ratio (0.1, 0.2, 0.3 or 0.4)")
    p.add_argument("--seeds", nargs="+", type=int, default=list(range(5)), help="Test seeds (0-4)")
    p.add_argument("--device", default="auto", help="Use cpu, cuda, cuda:0 or auto")
    p.add_argument("--data-root", type=Path, default=ROOT / "data", help="Extracted data directory")
    p.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "cache/checkpoints/graphclip.pt",
        help="Path to the GraphCLIP weights",
    )
    p.add_argument(
        "--text-model",
        default=os.getenv(
            "TRACE_TEXT_MODEL_PATH",
            str(LOCAL_MODEL) if LOCAL_MODEL.is_dir() else "sentence-transformers/all-MiniLM-L6-v2",
        ),
        help="Hugging Face model ID or local encoder directory",
    )
    p.add_argument("--output", type=Path, help="Write this evaluation to a JSON file")
    p.add_argument("--limit", type=int, help="Use only the first N test nodes per seed")
    p.add_argument("--show-config", action="store_true", help="Print settings and exit")

    overrides = p.add_argument_group("Overrides for configs/datasets.json")
    overrides.add_argument("--threshold", type=float, help="Spectral entropy threshold")
    overrides.add_argument(
        "--drop-edge-ratio", type=float, help="Fraction of eligible edges to drop"
    )
    overrides.add_argument("--add-edge-ratio", type=float, help="Fraction of eligible pairs to add")
    overrides.add_argument("--anti-attack-iters", type=int, help="Number of TRACE iterations")
    overrides.add_argument("--batch-size", type=int, help="Neighborhoods per batch")
    overrides.add_argument("--fine-grain-num", type=int, help="Text descriptions per class")
    args = p.parse_args(argv)
    if args.attack == "clean" and args.ratio is not None:
        p.error("--ratio requires a perturbed graph")
    if args.attack != "clean" and args.ratio not in (0.1, 0.2, 0.3, 0.4):
        p.error("Use --ratio 0.1, 0.2, 0.3 or 0.4 for PGD or PRBCD")
    cfg = DATASETS[args.dataset]
    if cfg.get("clean_only") and args.attack != "clean":
        p.error(f"{args.dataset} supports clean evaluation only")
    args.step = {"PRBCD": 125, "PGD": 200}.get(args.attack) if cfg.get("k") else None
    # Explicit command-line values take precedence over the dataset settings.
    for key, value in cfg.items():
        if getattr(args, key, None) is None:
            setattr(args, key, value)
    ratios = (args.threshold, args.drop_edge_ratio, args.add_edge_ratio)
    if not all(0 <= x <= 1 for x in ratios):
        p.error("Threshold and edge ratios must be between 0 and 1")
    if min(args.batch_size, args.anti_attack_iters, args.fine_grain_num) < 1:
        p.error("Batch size, iterations and description count must be positive")
    if args.limit is not None and args.limit < 1:
        p.error("--limit must be positive")
    if len(set(args.seeds)) != len(args.seeds) or not set(args.seeds).issubset(range(5)):
        p.error("Use distinct seeds from 0 through 4")
    return args


def prompts(cfg):
    """Build class prompts and fine-grained anchors in label order."""
    meta = PROMPTS[cfg.dataset]
    path = ROOT / "fine_grained_descriptions" / f"{cfg.dataset}_fine_grained_descriptions.csv"
    grouped = defaultdict(list)
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            grouped[row["class_name"]].append(row["fine_grained_description"].strip())

    classes, anchors = [], []
    for name, desc in zip(meta["classes"], meta["descriptions"], strict=True):
        prefix = meta["template"].format(c=name)
        desc = desc.strip()
        separator = "" if not desc or desc.startswith((".", ",")) else " "
        classes.append(prefix + separator + desc)
        texts = grouped[name][: cfg.fine_grain_num]
        if len(texts) < cfg.fine_grain_num:
            raise ValueError(f"Only {len(texts)} descriptions available for {name} in {path}")
        anchors.extend(f"{prefix}, {text}" if text else prefix for text in texts)
    return classes, anchors


def load_model(cfg):
    import torch
    from transformers import AutoTokenizer

    from models import GraphCLIP

    if not cfg.checkpoint.is_file():
        raise FileNotFoundError(
            f"Place the GraphCLIP checkpoint at {cfg.checkpoint} or pass --checkpoint"
        )
    model = GraphCLIP(cfg.text_model)
    state = torch.load(cfg.checkpoint, map_location="cpu", weights_only=True)
    missing, extra = model.load_state_dict(state, strict=False)
    if any(not key.endswith((".position_ids", ".token_type_ids")) for key in missing + extra):
        raise RuntimeError(f"Incompatible checkpoint: missing={missing}, extra={extra}")
    model.eval().requires_grad_(False).to(cfg.device)
    tokenizer = AutoTokenizer.from_pretrained(cfg.text_model, use_fast=False)
    return model, tokenizer


def encode(model, tokenizer, texts, device):
    import torch

    with torch.no_grad():
        chunks = []
        for start in range(0, len(texts), 128):
            tokens = tokenizer(
                texts[start : start + 128],
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to(device)
            chunks.append(model.encode_text(**tokens))
        return torch.nn.functional.normalize(torch.cat(chunks))


def evaluate_seed(cfg, seed, model, classes, anchors):
    """Score the initial graph and each subsequent TRACE update."""
    import torch
    from torch.nn.functional import normalize
    from torch_geometric.data import Batch

    from utils.anti_attack import apply_anti_attack_structure
    from utils.graphs import load_graphs

    torch.manual_seed(seed)
    graphs = load_graphs(cfg, seed)
    correct = [0] * (cfg.anti_attack_iters + 1)
    total = 0
    while items := list(islice(graphs, cfg.batch_size)):
        batch = Batch.from_data_list(items).to(cfg.device)
        total += batch.num_graphs
        root_text = normalize(batch.x[batch.root_n_index])
        for iteration in range(len(correct)):
            with torch.no_grad():
                embedding = normalize(model.encode_graph(batch)[0])
                prediction = (100.0 * embedding @ classes.T).argmax(1)
                correct[iteration] += int((prediction == batch.y.flatten()).sum())
            if iteration == cfg.anti_attack_iters:
                break
            if iteration == 0:
                # All updates use the original GraphCLIP embedding as a fixed reference.
                reference = embedding
            batch = apply_anti_attack_structure(model, batch, root_text, reference, anchors, cfg)
    if not total:
        raise ValueError("Empty test split")
    return dict(seed=seed, count=total, accuracy_pct=[100 * x / total for x in correct])


def save_results(cfg, rows):
    """Report mean accuracy and population standard deviation over seeds."""
    import numpy as np

    scores = np.array([row["accuracy_pct"] for row in rows])
    mean, std = scores.mean(0), scores.std(0)
    for i, (m, s) in enumerate(zip(mean, std)):
        print(f"Iteration {i}  {m:.2f} ± {s:.2f}%")
    condition = "clean" if cfg.attack == "clean" else f"{cfg.attack}_{cfg.ratio:.2f}"
    seed_tag = "-".join(map(str, cfg.seeds))
    run = f"{cfg.dataset}_{condition}_seed{seed_tag}"
    if cfg.limit:
        run += f"_limit{cfg.limit}"
    output = cfg.output or ROOT / "results" / (run + ".json")
    output.parent.mkdir(exist_ok=True, parents=True)
    result = dict(config=vars(cfg), runs=rows, mean_pct=mean.tolist(), std_pct=std.tolist())
    output.write_text(json.dumps(result, default=str, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {output}")


def main():
    cfg = parse_args()
    if cfg.show_config:
        print(json.dumps(vars(cfg), default=str, indent=2))
        return
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch

    if cfg.device == "auto":
        cfg.device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.use_deterministic_algorithms(True, warn_only=True)
    if not (cfg.data_root / f"{cfg.dataset}.pt").is_file():
        raise FileNotFoundError(
            f"Missing {cfg.dataset}.pt in {cfg.data_root}. "
            "Extract TRACE-data.tar.gz or pass --data-root."
        )
    model, tokenizer = load_model(cfg)
    classes, anchors = [encode(model, tokenizer, texts, cfg.device) for texts in prompts(cfg)]
    rows = []
    for seed in cfg.seeds:
        row = evaluate_seed(cfg, seed, model, classes, anchors)
        rows.append(row)
        print(
            f"Seed {seed} (n={row['count']})  GraphCLIP {row['accuracy_pct'][0]:.2f}%  "
            f"TRACE {row['accuracy_pct'][-1]:.2f}%",
            flush=True,
        )
    save_results(cfg, rows)


if __name__ == "__main__":
    main()

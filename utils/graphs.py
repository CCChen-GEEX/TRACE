"""Load precomputed walks or extract k-hop neighborhoods for evaluation."""

import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.transforms import AddRandomWalkPE
from torch_geometric.utils import k_hop_subgraph


def test_nodes(n, seed):
    """Reproduce the sorted test split used to generate the perturbed graphs."""
    order = np.random.RandomState(seed).permutation(n)
    return torch.from_numpy(np.sort(order[int(0.8 * n) :])).long()


def ego_graph(graph, root, edges):
    """Map global node IDs to local indices and encode the neighborhood."""
    if not edges.numel():
        edges = torch.tensor([[root], [root]])
    nodes, inverse = torch.unique(edges.long(), return_inverse=True)
    position = (nodes == root).nonzero().flatten()
    if not position.numel():
        raise ValueError(f"Root {root} is missing from its neighborhood")

    data = Data(
        edge_index=inverse, x=graph["x"][nodes], y=graph["y"][root], root_n_index=int(position[0]),
    )
    return AddRandomWalkPE(32, attr_name="pe")(data)


def _load(path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Extract TRACE-data.tar.gz or check --data-root.")
    return torch.load(path, map_location="cpu", weights_only=True)


def _walk_sample(cfg, graph, key):
    if (cfg.walk_steps, cfg.restart) != (graph["walk_steps"], graph["restart"]):
        raise ValueError(f"Walk settings do not match the samples for {cfg.dataset}")
    if cfg.dataset == "children":
        return _load(cfg.data_root / "children" / f"{key or 'clean'}.pt")
    if key is None:
        return graph["clean"]
    if cfg.dataset == "history":
        return _load(cfg.data_root / "history_attacks.pt")[key]
    return graph["attacks"][key]


def _walk_graphs(cfg, graph, key, seed):
    sample = _walk_sample(cfg, graph, key)
    ptr = sample["ptr"]
    # WikiCS and attacked graphs store only the test nodes, in evaluation order.
    if key is None and cfg.dataset != "wikics":
        indices = test_nodes(len(graph["y"]), seed)
    else:
        indices = range(len(sample["roots"]))

    for i in indices[: cfg.limit]:
        root = int(sample["roots"][i])
        edges = sample["edges"][:, ptr[i] : ptr[i + 1]]
        yield ego_graph(graph, root, edges)


def load_graphs(cfg, seed):
    """Yield one graph per test node without materializing the full test split."""
    graph = _load(cfg.data_root / f"{cfg.dataset}.pt")
    if cfg.dataset == "children":
        extra = _load(cfg.data_root / "children/features_2.pt")
        graph["x"] = torch.cat((graph["x"], extra))
    n = len(graph["y"])
    if graph["x"].shape != (n, 384):
        raise ValueError(f"Expected {n} node embeddings of size 384 for {cfg.dataset}")

    key = None if cfg.attack == "clean" else f"{cfg.attack}_{cfg.ratio:.2f}_{cfg.step}_{seed}"
    if getattr(cfg, "sampler", None) == "rw":
        yield from _walk_graphs(cfg, graph, key, seed)
        return

    sample = graph if key is None else graph["attacks"][key]
    roots = test_nodes(n, seed) if key is None else sample["roots"]
    for root in roots[: cfg.limit]:
        edges = k_hop_subgraph(int(root), cfg.k, sample["edge_index"], num_nodes=n)[1]
        yield ego_graph(graph, int(root), edges)

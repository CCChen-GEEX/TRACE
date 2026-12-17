"""TRACE updates the edges of high-entropy neighborhoods at test time."""

import math

import torch
from torch.nn.functional import normalize
from torch_geometric.data import Batch
from torch_geometric.transforms import AddRandomWalkPE


def _adjacency(graph):
    """Build a symmetric adjacency matrix in local node order."""
    n = graph.num_nodes
    adj = graph.x.new_zeros((n, n))
    src, dst = graph.edge_index
    adj[src, dst] = adj[dst, src] = 1
    return adj


def _normalized_smoothed_spectral_entropy(adj, features, eps=1e-12):
    """Compute the normalized entropy of the singular values after graph smoothing."""
    with_loops = adj + torch.eye(len(adj), device=adj.device, dtype=adj.dtype)
    inv_sqrt_degree = with_loops.sum(1).clamp_min(eps).pow(-0.5)
    propagation = inv_sqrt_degree[:, None] * with_loops * inv_sqrt_degree[None, :]
    values = torch.linalg.svdvals(propagation @ features)
    total = values.sum()
    if values.numel() <= 1 or total <= eps:
        return values.new_tensor(0.0)

    probabilities = values / total
    entropy = -(probabilities * probabilities.clamp_min(eps).log()).sum()
    max_entropy = values.new_tensor(values.numel()).log()
    return (entropy / max_entropy).clamp(0, 1)


def _feature_gradient(model, batch, root_text, reference, anchors):
    """Differentiate the TRACE objective with respect to node features only."""
    working = batch.clone()
    working.x = working.x.detach().requires_grad_(True)
    embedding = normalize(model.encode_graph(working)[0], dim=-1)
    scale = model.logit_scale.exp()

    original_similarity = (embedding * reference).sum(1) * scale
    text_similarity = (embedding * root_text).sum(1) * scale
    anchor_scores = embedding @ anchors.T * scale
    loss = (-original_similarity + text_similarity - anchor_scores.logsumexp(1)).mean()
    return torch.autograd.grad(loss, working.x)[0]


def _stable_topk(scores, k):
    """Break ties by the original pair order and skip masked scores."""
    if k <= 0:
        return scores.new_empty(0, dtype=torch.long)
    order = torch.argsort(scores, descending=True, stable=True)
    return order[torch.isfinite(scores[order])][:k]


def _update_edges(graph, gradient, config):
    """Rank undirected edges by gain. Add at most as many edges as we drop."""
    adj = _adjacency(graph)
    correlation = gradient @ graph.x.T
    gain = correlation + correlation.T

    # Count each pair once and exclude self-loops.
    pairs = torch.ones_like(adj, dtype=torch.bool).triu(diagonal=1)
    drop = pairs & (adj == 1) & (gain < 0)
    add = pairs & (adj == 0) & (gain > 0)
    num_drop = math.ceil(config.drop_edge_ratio * drop.sum().item())
    num_add = min(num_drop, math.ceil(config.add_edge_ratio * add.sum().item()))

    changed = False
    for scores, mask, budget, value in ((-gain, drop, num_drop, 0), (gain, add, num_add, 1)):
        if budget == 0:
            continue
        indices = _stable_topk(scores.masked_fill(~mask, -torch.inf).flatten(), budget)
        if indices.numel():
            row, col = indices // graph.num_nodes, indices % graph.num_nodes
            adj[row, col] = adj[col, row] = value
            changed = True

    if not changed:
        return graph

    updated = graph.clone()
    updated.edge_index = adj.fill_diagonal_(0).nonzero().T.contiguous()
    return AddRandomWalkPE(32, attr_name="pe")(updated)


def apply_anti_attack_structure(model, batch, root_text, reference, anchors, config):
    """Run one TRACE iteration, keeping the initial graph embedding as the reference."""
    graphs = batch.to_data_list()
    if not graphs:
        return batch
    with torch.no_grad():
        entropy = torch.stack(
            [_normalized_smoothed_spectral_entropy(_adjacency(graph), graph.x) for graph in graphs]
        )
        active = (entropy > config.threshold).nonzero().flatten().tolist()
    if not active:
        return batch

    gradient = _feature_gradient(model, batch, root_text, reference, anchors)
    offsets = batch.ptr.tolist()
    changed = False
    for i in active:
        updated = _update_edges(graphs[i], gradient[offsets[i] : offsets[i + 1]], config)
        changed |= updated is not graphs[i]
        graphs[i] = updated
    return Batch.from_data_list(graphs) if changed else batch

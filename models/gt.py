"""GraphCLIP GPS encoder. Keep unused heads for checkpoint compatibility."""

import torch
from torch import nn
from torch_geometric.nn import GPSConv, SAGEConv, SAGPooling, global_mean_pool


class GPS(nn.Module):
    def __init__(self):
        super().__init__()
        self.node_emb = nn.Linear(384, 1016)
        self.pe_lin = nn.Linear(32, 8)
        self.pe_norm = nn.BatchNorm1d(32)
        self.convs = nn.ModuleList(
            GPSConv(1024, SAGEConv(1024, 1024), heads=8, attn_kwargs={"dropout": 0.0})
            for _ in range(12)
        )
        self.mlp = nn.Sequential(nn.Linear(2048, 384))
        self.mlp2 = nn.Sequential(nn.Linear(1024, 768))
        self.attn_pool = SAGPooling(1024, 0.1)
        self.lora_A_mlp = nn.Linear(2048, 16, bias=False)
        self.lora_B_mlp = nn.Linear(16, 384, bias=False)

    def forward(self, x, pe, edge_index, batch, center_idx):
        x = torch.cat((self.node_emb(x), self.pe_lin(self.pe_norm(pe))), dim=1)
        for conv in self.convs:
            x = conv(x, edge_index, batch)
        center = x[center_idx]
        pooled = torch.cat((global_mean_pool(x, batch), center), dim=1)
        return self.mlp(pooled), self.mlp2(center)

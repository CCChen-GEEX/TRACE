"""GraphCLIP inference backbone with the original checkpoint parameter names."""

import torch
from torch import nn
from transformers import AutoModel

from .gt import GPS


class GraphCLIP(nn.Module):
    def __init__(self, text_model):
        super().__init__()
        self.graph_model = GPS()
        self.text_model = AutoModel.from_pretrained(text_model)
        self.logit_scale = nn.Parameter(torch.tensor(0.0))

    def encode_graph(self, batch):
        return self.graph_model(
            batch.x, batch.pe, batch.edge_index, batch.batch, batch.root_n_index
        )

    def encode_text(self, input_ids, attention_mask, **kwargs):
        hidden = self.text_model(
            input_ids=input_ids, attention_mask=attention_mask
        ).last_hidden_state
        mask = attention_mask.unsqueeze(-1).float()
        return (hidden * mask).sum(1) / mask.sum(1).clamp_min(1e-9)

"""The fight layer's network: scores each offered option from what that option does."""
import torch
import torch.nn as nn


class FightNet(nn.Module):
    def __init__(self, s_dim, o_dim):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(s_dim, 256), nn.ELU(), nn.Linear(256, 256), nn.ELU())
        self.score = nn.Sequential(nn.Linear(256 + o_dim, 128), nn.ELU(), nn.Linear(128, 1))
        self.value = nn.Linear(256, 1)

    def forward(self, state, options):
        h = self.body(state)
        logits = self.score(torch.cat((h[:, None].expand(-1, options.shape[1], -1), options), -1)).squeeze(-1)
        return torch.distributions.Categorical(logits=logits), self.value(h).squeeze(-1)

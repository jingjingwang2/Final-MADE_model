import torch
from torch import nn
import torch.nn.functional as F

class ConditionalMADE(nn.Module):
    def __init__(self, n_sites=256, hidden=512):
        super().__init__()
        assert n_sites > 1
        self.n_sites, self.hidden = n_sites, hidden
        self.fc1 = nn.Linear(n_sites, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc3 = nn.Linear(hidden, n_sites)
        # Parameter information may enter every conditional; spin dependence stays masked.
        self.c1 = nn.Linear(3, hidden, bias=False)
        self.c2 = nn.Linear(3, hidden, bias=False)
        self.c3 = nn.Linear(3, n_sites, bias=False)
        inputs = torch.arange(1, n_sites + 1)
        degrees = torch.arange(hidden) % (n_sites - 1) + 1
        self.register_buffer('mask1', (inputs[None, :] <= degrees[:, None]).float())
        self.register_buffer('mask2', (degrees[None, :] <= degrees[:, None]).float())
        self.register_buffer('mask3', (degrees[None, :] < inputs[:, None]).float())
        self.register_buffer('context_mean', torch.zeros(3))
        self.register_buffer('context_scale', torch.ones(3))

    @staticmethod
    def features(c):
        g, temperature = c[:, 0], c[:, 1]
        return torch.stack((g, 1 / temperature, g / temperature), dim=1)

    @torch.no_grad()
    def fit_context_normalization(self, training_conditions):
        f = self.features(training_conditions)
        self.context_mean.copy_(f.mean(0))
        self.context_scale.copy_(f.std(0, unbiased=False).clamp_min(1e-6))

    def forward(self, x, conditions):
        c = (self.features(conditions) - self.context_mean) / self.context_scale
        h = torch.relu(F.linear(x, self.fc1.weight * self.mask1, self.fc1.bias) + self.c1(c))
        h = torch.relu(F.linear(h, self.fc2.weight * self.mask2, self.fc2.bias) + self.c2(c))
        logits = F.linear(h, self.fc3.weight * self.mask3, self.fc3.bias) + self.c3(c)
        # Identical bound in generation and probability evaluation, retaining nonzero support.
        return logits.clamp(-12, 12)

    def log_prob(self, x, conditions):
        return -F.binary_cross_entropy_with_logits(self(x, conditions), x, reduction='none').sum(1)

    @torch.no_grad()
    def sample(self, conditions):
        x = torch.zeros((len(conditions), self.n_sites), device=conditions.device)
        sequential_log_q = torch.zeros(len(x), device=x.device)
        for i in range(self.n_sites):
            logits = self(x, conditions)[:, i]
            x[:, i] = torch.bernoulli(torch.sigmoid(logits))
            sequential_log_q -= F.binary_cross_entropy_with_logits(logits, x[:, i], reduction='none')
        return x, sequential_log_q
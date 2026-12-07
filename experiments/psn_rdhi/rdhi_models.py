"""RDHI comparison on the upstream PSN plain-BN backbone.

States are local to forward (input shape N,T,C,H,W), hence reset per sample batch.
decay is the retention coefficient, NOT the time constant used in CLIF.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from models import VGGPSN, MaskedSlidingPSN


class RectangularSpike(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return (x >= 0).to(x.dtype)

    @staticmethod
    def backward(ctx, grad):
        x, = ctx.saved_tensors
        return grad * (x.abs() < 0.5).to(grad.dtype)


class SequenceLIF(nn.Module):
    def __init__(self, rdhi=False, decay=0.5, beta=0.1, power=1.0):
        super().__init__()
        if not 0 <= decay < 1 or beta <= 0 or power < 0:
            raise ValueError('Require 0 <= decay < 1, beta > 0, power >= 0')
        self.rdhi, self.decay, self.power = rdhi, decay, power
        if rdhi:
            # Same positive softplus parameterization as unbounded LSLIF.
            self.beta_raw = nn.Parameter(torch.tensor(math.log(math.expm1(beta))))

    def forward(self, x):
        v = torch.zeros_like(x[:, 0])
        h = torch.zeros_like(v)
        outputs = []
        for t in range(x.shape[1]):
            main = self.decay * v + x[:, t]
            decision = main
            if self.rdhi:
                h = self.decay * h + x[:, t]
                decision = main + F.softplus(self.beta_raw) * h / (t + 1 + 1e-6) ** self.power
            spike = RectangularSpike.apply(decision - 1.0)
            v = main - spike.detach()  # threshold 1, detached soft reset
            outputs.append(spike)
        return torch.stack(outputs, dim=1)


def build_rdhi_vgg(method, decay=0.5, beta=0.1, power=1.0):
    if method not in ('LIF', 'RDHI'):
        raise ValueError(method)
    model = VGGPSN()
    count = 0
    for name, module in list(model.features.named_children()):
        if isinstance(module, MaskedSlidingPSN):
            model.features[int(name)] = SequenceLIF(method == 'RDHI', decay, beta, power)
            count += 1
    assert count == 8, 'Upstream backbone changed; inspect before training'
    return model

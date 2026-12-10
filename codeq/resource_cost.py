"""Joint support/precision penalty using the reported sparse-MAC BOP geometry."""
import torch
from torch import nn
from torch_weighttracker.calculations import CalcType
from torch_weighttracker.trackers.unstructured_bops import UnstructuredBOPs

from codeq.utils.metrics import NORMS
from codeq.quantization import activation_bits, p99, retained_fraction, weight_quantizer
from codeq.quantizers import DeadZoneQuantizer, PruneUniformQuantizer


class SparseBOPCost(nn.Module):
    """sum(MAC_l * activation_bits_l * b_l * density_proxy_l) / dense_FP32.

    Forward weights and task STEs remain unchanged. Density gradients reach
    latent weights unless explicitly detached. Ranges and the bandwidths are
    detached; empirical bandwidths are initialized once and checkpointed for resumption.
    The retained_span proxy uses 1-tau/R instead of empirical smooth density.
    """

    def __init__(self, tracker, cfg, *, include=()):
        super().__init__()
        context = UnstructuredBOPs.calculation_context(tracker, include=include, ignore=NORMS)
        calculations = tracker.ensure_calculations((CalcType.BASELINE_MACS_PR_MODULE,), context=context)
        # Ordinary tuples avoid registering the model or its parameters twice.
        self.bindings = tuple((module, weight_quantizer(module)) for module in context.weighted_modules)
        if not self.bindings or any(not isinstance(q, (DeadZoneQuantizer, PruneUniformQuantizer)) for _, q in self.bindings):
            raise ValueError("Joint BOP cost requires CoDeQ or prune + uniform weight quantizers")
        first_weight = self.bindings[0][0].parametrizations.weight.original
        macs = calculations[CalcType.BASELINE_MACS_PR_MODULE]().detach().to(first_weight)
        if macs.numel() != len(self.bindings) or not bool(macs.sum() > 0):
            raise ValueError("Invalid baseline MAC geometry for joint BOP cost")
        self.register_buffer("macs", macs)
        self.register_buffer("activation_bits", first_weight.new_tensor([activation_bits(m) for m, _ in self.bindings]))
        self.register_buffer("reference_bops", macs.sum() * (32 * 32))
        self.detach_weights = cfg.bop_cost_detach_weights
        self.density_mode = cfg.bop_cost_density
        self.continuous_bits = cfg.bop_cost_continuous_bits
        if self.density_mode == "empirical":
            with torch.no_grad():
                temperatures = []
                for module, quantizer in self.bindings:
                    weight = module.parametrizations.weight.original
                    radius = p99(weight)
                    tau = radius * (1 - retained_fraction(quantizer))
                    levels = 2 ** (quantizer.bits() - 1) - 1
                    step = (radius - tau) / (levels - 0.5) + 1e-8
                    temperatures.append((cfg.bop_cost_temperature * step).clamp_min(torch.finfo(weight.dtype).tiny))
                self.register_buffer("temperatures", torch.stack(temperatures))

    def forward(self):
        terms = []
        for index, (module, quantizer) in enumerate(self.bindings):
            weight = module.parametrizations.weight.original
            retained = retained_fraction(quantizer)
            if self.density_mode == "retained_span":
                # 1 - tau/R is the retained range fraction, with no weight gradient.
                density = retained
            else:
                radius = p99(weight)
                tau = radius * (1 - retained)
                values = weight.detach() if self.detach_weights else weight
                density = torch.sigmoid((values.abs() - tau) / self.temperatures[index]).mean()
            precision = quantizer.continuous_bits() if self.continuous_bits else quantizer.bits()
            terms.append(self.macs[index] * self.activation_bits[index] * precision * density)
        return torch.stack(terms).sum() / self.reference_bops

"""Optional static NVP replay. Always leave the eager module intact for exports."""
import torch


class _Map(torch.nn.Module):
    def __init__(self, network):
        super().__init__()
        self.network = network

    def forward(self, code, vertices):
        return self.network(code, vertices)


def capture_nvp(network, code, vertices):
    if code.requires_grad or vertices.requires_grad or not vertices.is_cuda:
        raise ValueError("Expected CUDA NVP with fixed code and reference vertices")
    # Wrap rather than replace network.forward. Only the training map uses
    # the static graph buffers. Unused code_projectors have no gradient.
    return torch.cuda.make_graphed_callables(
        _Map(network), (code, vertices), num_warmup_iters=3, allow_unused_input=True)

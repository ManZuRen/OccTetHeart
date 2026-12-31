"""Replay the PyTorch portion of each coupling. Keep TCNN outside capture."""
import torch


class _CouplingTail(torch.nn.Module):
    def __init__(self, layer):
        super().__init__()
        # Never register the whole layer: its encoder may use auxiliary streams.
        self.proj = layer.projection.proj
        self.map_st = layer.map_st
        self.axis = layer._axes[2]

    def forward(self, code, xyz, encoded):
        features = code.reshape(1, -1).expand(xyz.shape[0], -1)
        st = self.map_st(torch.cat([features, self.proj(encoded)], dim=-1))
        scale, shift = st.unbind(-1)
        coords = list(xyz.unbind(-1))
        coords[self.axis] = (coords[self.axis] - shift) * torch.exp(-scale.clamp(-5, 5))
        return torch.stack(coords, dim=-1)


def _split(network, code, vertices):
    tails, samples = [], []
    for layer in network.layers1:
        if layer._axes is None or not hasattr(layer.projection, "model") or not hasattr(layer.projection, "proj"):
            raise ValueError("Segmented NVP replay needs DenseGrid coupling layers with fixed axes")
        tail = _CouplingTail(layer)
        # Independent buffers: make_graphed_callables copies inputs into these
        # slots. Never use the mesh or an encoder output as a writable slot.
        xyz = torch.zeros_like(vertices, requires_grad=bool(tails))
        encoded = vertices.new_zeros((len(vertices), tail.proj[0].in_features), requires_grad=True)
        samples.append((code.detach().clone(), xyz, encoded))
        tails.append(tail)
    return tuple(tails), tuple(samples)


def _apply(layers, tails, code, xyz):
    for layer, tail in zip(layers, tails):
        i, j, _ = layer._axes
        uv = torch.stack((xyz[:, i], xyz[:, j]), dim=-1)
        encoded = layer.projection.model(uv)
        if encoded.dtype != xyz.dtype or not encoded.requires_grad:
            raise RuntimeError("Expected differentiable FP32 DenseGrid output")
        xyz = tail(code, xyz, encoded)
    return xyz


def capture_nvp(network, code, vertices):
    if code.requires_grad or vertices.requires_grad or not vertices.is_cuda:
        raise ValueError("Expected CUDA NVP with fixed code and reference vertices")
    tails, samples = _split(network, code, vertices)
    # Strict chain: forward in layer order and backward in reverse. TCNN
    # executes eagerly between graphs, including the gradient w.r.t. uv.
    replay = torch.cuda.make_graphed_callables(tails, samples, num_warmup_iters=3)
    def run(code, vertices):
        return _apply(network.layers1, replay, code, vertices)
    return run

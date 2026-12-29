import numpy as np
import torch
from torch import masked_select, nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint



def compute_num_det(outputs,inputs):
    jacobians = []
    
    for i in range(3):  # 对 p2 的每个维度分别求导
        grad_outputs = torch.zeros_like(outputs)
        grad_outputs[:, i] = 1.0  # 设置当前维度的导数
        jacobian = torch.autograd.grad(
            outputs=outputs, inputs=inputs,
            grad_outputs=grad_outputs,
            retain_graph=True, create_graph=False
        )[0]  # 结果形状 (N, 3)
        jacobians.append(jacobian)
    
    # 堆叠结果形成 (N, 3, 3)
    jacobians = torch.stack(jacobians, dim=2)

    return torch.sum(torch.det(jacobians)<0).sum()

def compute_jacobians(outputs,inputs):
    jacobians = []
    
    for i in range(3):  # 对 p2 的每个维度分别求导
        grad_outputs = torch.zeros_like(outputs)
        grad_outputs[:, i] = 1.0  # 设置当前维度的导数
        jacobian = torch.autograd.grad(
            outputs=outputs, inputs=inputs,
            grad_outputs=grad_outputs,
            retain_graph=True, create_graph=False
        )[0]  # 结果形状 (N, 3)
        jacobians.append(jacobian)
    
    # 堆叠结果形成 (N, 3, 3)
    jacobians = torch.stack(jacobians, dim=2).transpose(1, 2)

    return jacobians

def compute_jacobians_grad(outputs,inputs,grads):
    jacobians = []
    
    for i in range(3):  # 对 p2 的每个维度分别求导
        grad_outputs = grads[:,i]
        grad_outputs[:, i] = 1.0  # 设置当前维度的导数
        jacobian = torch.autograd.grad(
            outputs=outputs, inputs=inputs,
            grad_outputs=grad_outputs,
            retain_graph=True, create_graph=False
        )[0]  # 结果形状 (N, 3)
        jacobians.append(jacobian)
    
    # 堆叠结果形成 (N, 3, 3)
    jacobians = torch.stack(jacobians, dim=2).transpose(1, 2)

    return jacobians



class CouplingLayer(nn.Module):
    def __init__(self, map_st, projection, mask, perm_matrix, axes=None):
        super().__init__()
        self._axes = axes
        self.map_st = map_st # MLP
        self.projection = projection
        # mask = torch.tensor([[1.0,1.0,0.0]]).cuda()
        self.register_buffer("mask", mask) ## register_buffer to save in state_dict
        self.register_buffer("perm", perm_matrix)
        if perm_matrix is not None:
            self.register_buffer("inverse_perm", perm_matrix.transpose(1,2))

    def _load_from_state_dict(self, *args, **kwargs):
        super()._load_from_state_dict(*args, **kwargs)
        # Loaded buffers can differ from the randomly chosen constructor axes.
        self._axes = None
        if self.perm is not None and self.mask.flatten().tolist() == [1, 1, 0]:
            matrix = self.perm.detach().cpu().reshape(3, 3)
            axes = matrix.argmax(1)
            if sorted(axes.tolist()) == [0, 1, 2] and torch.equal(matrix, torch.eye(3)[axes]):
                self._axes = tuple(axes.tolist())

    def _scale_shift(self, features, permuted):
        unchanged = permuted[..., self.mask.squeeze().bool()]
        return self._condition(features, unchanged)

    def _condition(self, features, unchanged):
        if self.projection is not None:
            unchanged = self.projection(unchanged)
        st = self.map_st(torch.cat([features, unchanged], dim=-1))
        scale, shift = st.split(1, dim=-1)
        return scale.clamp(-5, 5), shift

    def _axis_transform(self, features, xyz, inverse):
        # For a permutation and mask [1,1,0], only the third permuted axis
        # changes. Avoid two batched 3x3 matmuls and a CUDA boolean gather.
        i, j, k = self._axes
        coords = list(xyz.unbind(-1))
        s, t = self._condition(features, torch.stack((coords[i], coords[j]), dim=-1))
        s, t = s.squeeze(-1), t.squeeze(-1)
        coords[k] = coords[k] * torch.exp(s) + t if inverse else (coords[k] - t) * torch.exp(-s)
        return torch.stack(coords, dim=-1)

    def forward(self, F, y):
        if getattr(self, "_axes", None) is not None:
            return self._axis_transform(F, y, False)
        yp = (self.perm @ y.unsqueeze(-1)).squeeze(-1)
        s, t = self._scale_shift(F, yp)
        xp = yp * self.mask + (1 - self.mask) * ((yp - t) * torch.exp(-s))
        return (self.inverse_perm @ xp.unsqueeze(-1)).squeeze(-1)

    def inverse(self, F, x):
        if getattr(self, "_axes", None) is not None:
            return self._axis_transform(F, x, True)
        xp = (self.perm @ x.unsqueeze(-1)).squeeze(-1)
        s, t = self._scale_shift(F, xp)
        yp = xp * self.mask + (1 - self.mask) * (xp * torch.exp(s) + t)
        return (self.inverse_perm @ yp.unsqueeze(-1)).squeeze(-1)


class MLP(nn.Module):
    def __init__(self, c_in, c_out, c_hiddens, act=nn.LeakyReLU, bn=None):
        super().__init__()
        layers = []
        d_in = c_in
        for d_out in c_hiddens:
            layers.append(nn.Linear(d_in, d_out))
            if bn is not None:
                layers.append(bn(d_out))
            layers.append(act())
            d_in = d_out
        layers.append(nn.Linear(d_in, c_out))
        self.mlp = nn.Sequential(*layers)
        self.c_out = c_out

    def forward(self, x):
        # x: B,...,C_in
        input_shape = x.shape
        C = input_shape[-1]
        _x = x.reshape(-1, C)  # X, C_in
        y = self.mlp(_x)  # X, C_out
        y = y.reshape(*input_shape[:-1], self.c_out)
        return y


def apply_homography_xy1(mat, xy1):
    """
    :param mat (*, 3, 3) (# * dims must match uv dims)
    :param xy1 (*, H, W, 3)
    :returns warped coordinates (*, H, W, 2)
    """
    out_h = torch.matmul(mat, xy1[..., None])
    return out_h[..., :2, 0] / (out_h[..., 2:, 0] + 1e-8)


def apply_homography(mat, uv):
    """
    :param mat (*, 3, 3) (# * dims must match uv dims)
    :param uv (*, H, W, 2)
    :returns warped coordinates (*, H, W, 2)
    """
    uv_h = torch.cat([uv, torch.ones_like(uv[..., :1])], dim=-1)  # (..., 3)
    return apply_homography_xy1(mat, uv_h)


class NVPSimplified(nn.Module):
    def __init__(
            self,
            n_layers,
            feature_dims,
            hidden_size,
            proj_dims,
            code_proj_hidden_size=[],
            proj_type="simple",
            pe_freq=4,
            normalization=False,
            activation=nn.Softplus,
            device='cuda',
    ):
        super().__init__()
        self._checkpoint = False


        # make layers
        input_dims = 3
        normalization = nn.BatchNorm1d if normalization else None

        self.layers1 = nn.ModuleList()
        self.layers2 = nn.ModuleList()
        self.code_projectors = nn.ModuleList()
        self.layer_idx = [i for i in range(n_layers)]

        i = 0
        mask_selection = []
        while i < n_layers:
            mask_selection.append(torch.randperm(input_dims))
            i += input_dims
        mask_selection = torch.cat(mask_selection)

        if isinstance(hidden_size, int):
            hidden_size = [hidden_size]
            
        permutations = [
            [0, 1, 2],
            [1, 2, 0],
            [2, 0, 1],
        ]
        

        
        for i in self.layer_idx:
            # get mask
            mask2 = torch.zeros(input_dims, device=device)
            
            # perm coordinate, not perm mask
            
            
            permutation = permutations[mask_selection[i]]
            permutation = torch.tensor(permutation)
            perm_matrix = torch.zeros(3, 3)
            perm_matrix[torch.arange(3), permutation] = 1
            perm_matrix = perm_matrix[None,...]
            # perm_matrix = None
            mask2[2] = 1
            
            mask1 = 1 - mask2


            # TODO
            proj = get_projection_layer(proj_dims=proj_dims, type=proj_type, pe_freq=pe_freq)
            # proj = None
            
            if proj is not None:
                input_dims_map = proj_dims + feature_dims
            else:
                input_dims_map = 2
            # get transformation
            map_st = nn.Sequential(
                MLP(
                    input_dims_map, # input dims
                    2, # output dims
                    hidden_size,
                    bn=None,
                    act=activation,
                    )
            )

            self._initialize_mlp_last_layer(map_st)

            self.layers1.append(CouplingLayer(map_st, proj, mask1[None], perm_matrix=perm_matrix, axes=tuple(permutation.tolist())))

            # get code projector
            if len(code_proj_hidden_size) == 0:
                code_proj_hidden_size = [feature_dims]
                
            self.code_projectors.append(
                MLP(
                    feature_dims,
                    feature_dims,
                    code_proj_hidden_size,
                    bn=None,
                    act=activation,
                )
            )

        # if self.affine:
        #     # this mlp takes time and depth as input and produce an affine transformation for x and y
        #     self.affine_mlp = pe_relu.MLP(input_dim=1, # only use depth
        #                                            hidden_size=256,
        #                                            n_layers=2,
        #                                            skip_layers=[],
        #                                            use_pe=True,
        #                                            pe_dims=[1],
        #                                            pe_freq=pe_freq,
        #                                            output_dim=5).to(device)

    def _expand_features(self, F, x):
        N, _ = x.shape
        return F.expand(N, -1)
    
    def _initialize_mlp_last_layer(self, mlp_sequential):
      
        last_linear = None
        for mlp in mlp_sequential:
            for layer in reversed(mlp.mlp):
                if isinstance(layer, nn.Linear):
                    last_linear = layer
                    break
            if last_linear is not None:
                nn.init.zeros_(last_linear.weight)
                # nn.init.normal_(layer.weight, mean=0.0, std=0.002) 
                nn.init.zeros_(last_linear.bias)
            last_linear = None

    def _initialize_mlp_random_layers(self, mlp_sequential):

        for mlp in mlp_sequential:
            for layer in mlp.mlp:
                if isinstance(layer, nn.Linear):
        
                    nn.init.normal_(layer.weight, mean=0.0, std=0.2)  
                    nn.init.zeros_(layer.bias)  
                    
                
    def _call(self, func, *args, **kwargs):
        if self._checkpoint:
            return checkpoint(func, *args, **kwargs)
        else:
            return func(*args, **kwargs)

    def forward(self, feat, x):
        # Keep code_projectors in the state dict for existing checkpoints.
        # The trained forward map conditions directly on the shared code.
        features = self._expand_features(feat.unsqueeze(0) if feat.ndim == 1 else feat, x)
        for layer in self.layers1:
            x = self._call(layer, features, x)
        return x

    def inverse(self, feat, y):
        features = self._expand_features(feat.unsqueeze(0) if feat.ndim == 1 else feat, y)
        for layer in reversed(self.layers1):
            y = self._call(layer.inverse, features, y)
        return y


class BaseProjectionLayer(nn.Module):
    @property
    def proj_dims(self):
        raise NotImplementedError()

    def forward(self, x):
        raise NotImplementedError()


class IdentityProjection(BaseProjectionLayer):
    def __init__(self, input_dims):
        super().__init__()
        self._input_dims = input_dims

    @property
    def proj_dims(self):
        return self._input_dims

    def forward(self, x):
        return x


class ProjectionLayer(BaseProjectionLayer):
    def __init__(self, input_dims, proj_dims):
        super().__init__()
        self._proj_dims = proj_dims

        self.proj = nn.Sequential(
            nn.Linear(input_dims, 2 * proj_dims), nn.ReLU(), nn.Linear(2 * proj_dims, proj_dims)
        )

    @property
    def proj_dims(self):
        return self._proj_dims

    def forward(self, x):
        return self.proj(x)


class FixedPositionalEncoding(ProjectionLayer):
    def __init__(self, input_dims, frequency, proj_dims):
        super().__init__(input_dims, proj_dims)
        ll = frequency
        self.sigma = np.pi * torch.pow(2, torch.linspace(0, ll - 1, ll, device='cuda')).view(1, -1)
        self.proj = nn.Sequential(
            nn.Linear(input_dims + input_dims * ll * 2, proj_dims), nn.LeakyReLU()
        )

    @property
    def proj_dims(self):
        return self._proj_dims * 3

    def forward(self, x):
        encoded = torch.cat(
            [
                torch.sin(x[:, :,None] * self.sigma[None]),
                torch.cos(x[:, :, None] * self.sigma[None]),
            ],
            dim=-1,
        ).view(x.shape[0], -1)
        x = torch.cat([x, encoded], dim=-1)
        return self.proj(x)


class GaussianRandomFourierFeatures(ProjectionLayer):
    def __init__(self, input_dims, proj_dims, gamma=1.0):
        super().__init__(input_dims, proj_dims)
        self._two_pi = 2 * np.pi
        self._gamma = gamma
        ll = proj_dims // 2
        self.register_buffer("B", torch.randn(3, ll))

    def forward(self, x):
        xB = x.matmul(self.B * self._two_pi * self._gamma)
        return torch.cat([torch.cos(xB), torch.sin(xB)], dim=-1)


class GaborLayer(nn.Module):
    def __init__(self, input_dims, proj_dims, alpha=1., beta=1.0, weight_scale=128):
        super().__init__()
        
        
        self.linear = nn.Linear(input_dims, proj_dims)
        self.mu = nn.Parameter(2 * torch.rand(proj_dims, input_dims) - 1)
        self.gamma = nn.Parameter(
            torch.distributions.gamma.Gamma(alpha, beta).sample((proj_dims,))
        )
        self.linear.weight.data *= weight_scale * torch.sqrt(self.gamma[:, None])
        self.linear.bias.data.uniform_(-np.pi, np.pi)
        self.linear2 = nn.Linear(input_dims, proj_dims)
        self.linear2.weight.data.uniform_(
            -np.sqrt(weight_scale / proj_dims),
            np.sqrt(weight_scale / proj_dims)
        )

    def forward(self, x):
        D = (
                (x ** 2).sum(-1)[..., None]
                + (self.mu ** 2).sum(-1)[None, :]
                - 2 * x @ self.mu.T
        )
        return torch.sin(self.linear(x)) * torch.exp(-0.5 * D * self.gamma[None, :]) * self.linear2(x)

# class HashGridLayer(nn.Module):
    
#     def __init__(self, T=19, num_levels=16, n_features_per_level = 2,  proj_dims=256, min_res = 16, per_level_scale = 1.5, use_tcnn="True"):
#         super().__init__()
#         self.in_dim = 2 
#         self.out_dim = proj_dims
#         if use_tcnn:
#             self.model = tcnn.NetworkWithInputEncoding(
#                     n_input_dims=self.in_dim,
#                     n_output_dims=self.out_dim,
#                     encoding_config={
#                         "otype": "DenseGrid",
#                         "n_levels": num_levels,
#                         "n_features_per_level": n_features_per_level,
#                         "interpolation": "Smoothstep",
#                         "log2_hashmap_size": T,
#                         "base_resolution": min_res,
#                         "per_level_scale": per_level_scale,
#                     },
#                     network_config= {
#                         "otype": "FullyFusedMLP",
#                         "activation": "ReLU",
#                         "output_activation": "None",
#                         "n_neurons": 128,
#                         "n_hidden_layers": 2
#                     }
#                 )


#     @property
#     def proj_dims(self):
#         return self._proj_dims * 3

#     def forward(self, x):
#         return self.model(x)



class HashGridLayer(nn.Module):
    
    def __init__(self, T=19, num_levels=16, n_features_per_level = 2,  proj_dims=256, min_res = 16, per_level_scale = 1.5, use_tcnn="True"):
        super().__init__()
        self.in_dim = 2 
        self.out_dim = proj_dims
        if use_tcnn:
            import tinycudann as tcnn
            self.model = tcnn.Encoding(
                    n_input_dims=self.in_dim,
                    encoding_config={
                        "otype": "DenseGrid",
                        "n_levels": num_levels,
                        "n_features_per_level": n_features_per_level,
                        # "interpolation": "Smoothstep",
                        "log2_hashmap_size": T,
                        "base_resolution": min_res,
                        "per_level_scale": per_level_scale,
                    },
                    dtype=torch.float32
                )
        encoding_out_d = self.model.n_output_dims
        self.proj = nn.Sequential(
            nn.Linear(encoding_out_d, proj_dims), nn.Softplus()
        )


    @property
    def proj_dims(self):
        return self._proj_dims * 3

    def forward(self, x):
        return self.proj(self.model(x))
    
def get_projection_layer(**kwargs):

    type = kwargs["type"]

    if type == "identity":
        return IdentityProjection(3)
    elif type == "simple":
        return ProjectionLayer(2, kwargs.get("proj_dims", 128))
    elif type == "fixed_positional_encoding":
        return FixedPositionalEncoding(2, kwargs.get("pe_freq", 4), kwargs.get("proj_dims", 128))
    elif type == "gaussianrff":
        return GaussianRandomFourierFeatures(
            3, kwargs.get("proj_dims", 10), kwargs.get("gamma", 1.0)
        )
    elif type == 'gabor':
        return GaborLayer(3, kwargs.get("proj_dims", 128))
    
    elif type == 'hashgrid':
        return HashGridLayer(T=19, num_levels=8, n_features_per_level = 4,  proj_dims=kwargs.get("proj_dims", 128), min_res = 16, per_level_scale = 1.5, use_tcnn="True")


def signed_volume_of_tetra(vertices):
    a = vertices[:, 0]
    b = vertices[:, 1]
    c = vertices[:, 2]
    d = vertices[:, 3]
    return torch.det(torch.stack([b-a, c-a, d-a], dim=1))
    
    
       
if __name__ == "__main__":
    
    import meshio
    mesh = meshio.read("/home/juyonggroup/kevin2000/project/gaussian-splatting/nerf_synthetic/lego/points3d.msh")
    tetrahedra = {}
    tetrahedra["vertices"] = np.array(mesh.points, dtype=np.float32)
    
    for cell in mesh.cells:
        if cell.type == "tetra":
            tetrahedra["cells"] = np.array(cell.data, dtype=np.int32)
            break
    
    vertices = torch.from_numpy(tetrahedra["vertices"]).cuda()
    # deform_mlp = NVPSimplified(n_layers=6,
    #                                     feature_dims=128,
    #                                     hidden_size=[256, 256, 256],
    #                                     proj_dims=256,
    #                                     code_proj_hidden_size=[],
    #                                     proj_type='fixed_positional_encoding',
    #                                     pe_freq=5,
    #                                     normalization=False,
    #                                     device="cuda:0").to("cuda:0")
    
    # print(deform_mlp)
    
    
    
    deform_mlp = NVPSimplified(
        n_layers=1,
        feature_dims=0,
        hidden_size=[256],
        proj_dims=256,
        code_proj_hidden_size=[],
        proj_type='hashgrid',
        pe_freq=5,
        normalization=False,
        device="cuda:0"
    ).to("cuda:0")
    
    print(deform_mlp)
    
    output = deform_mlp(torch.rand(1,128).cuda(),vertices)
    
    print(output)
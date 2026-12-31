"""Check eager vs replayed outputs and parameter gradients before a speed study."""
import torch
from scene.nvp_model import NVPSimplified
from occtetheart.graph_nvp import capture_nvp


def main():
    print(f"[graph] torch={torch.__version__} cuda={torch.version.cuda} gpu={torch.cuda.get_device_name()}",flush=True)
    torch.manual_seed(42)
    for size in (336,600):
        net=NVPSimplified(6,8,64,64,proj_type="hashgrid",activation=torch.nn.LeakyReLU).cuda()
        code=torch.zeros(8,device="cuda")
        v=torch.rand(size,3,device="cuda")*.15-.075
        params=tuple(p for p in net.parameters() if p.requires_grad)
        print(f"[graph] capture torch coupling tails only, DenseGrid eager, vertices={size}",flush=True)
        original=v.clone()
        replay=capture_nvp(net,code,v)
        for k in range(3):
            # Start at identity, then exercise nonzero gradients through the grid.
            if k:
                with torch.no_grad():
                    for layer in net.layers1:
                        layer.map_st[0].mlp[-1].weight.normal_(std=.005)
            print(f"[graph] verify vertices={size} step={k}",flush=True)
            w=torch.randn_like(v)
            y=net(code,v)
            ref=torch.autograd.grad(y,params,w,allow_unused=True)
            z=replay(code,v)
            torch.testing.assert_close(z,y,rtol=1e-5,atol=1e-6)
            actual=torch.autograd.grad(z,params,w,allow_unused=True)
            torch.testing.assert_close(v,original,atol=0,rtol=0)
            names=[n for n,p in net.named_parameters() if p.requires_grad]
            for name,a,b in zip(names,actual,ref):
                if ".projection.model." in name and (a is None or b is None):
                    raise AssertionError(f"Disconnected grid parameter: {name}")
                torch.testing.assert_close(a,b,rtol=2e-3,atol=1e-5,msg=lambda msg:f"{name}: {msg}")
    print("[ok] NVP graph replay and gradients")


if __name__=="__main__":
    main()

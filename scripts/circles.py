"""Log-space circles (after ~/github/multiplication exps 11-12): fit, held-out shares, planes, rotation and ablation hooks.
A circle in x at c cycles/decade: each residual vector ~ m + sin(theta) u + cos(theta) v, theta = 2 pi c log10(x)."""
import math, numpy as np, torch

ALL = [(a, b) for a in range(10, 100) for b in range(2, 100) if a * b <= 999]  # order of results/cache/acts_eq_all.npy


def cols(x, c):
    t = 2 * math.pi * c * torch.log10(torch.as_tensor(x, dtype=torch.float64))
    return torch.stack([t.sin(), t.cos()], 1)


def split(n, seed=0):
    tr = torch.zeros(n, dtype=torch.bool); tr[torch.randperm(n, generator=torch.Generator().manual_seed(seed))[: n // 2]] = True
    return tr


def held_out_r2(X, train, design):
    coef = torch.linalg.lstsq(design[train], X[train]).solution
    te = X[~train]; err = te - design[~train] @ coef
    return 1 - err.pow(2).sum().item() / (te - te.mean(0)).pow(2).sum().item()


def unique_shares(X, pairs, train, c=10):
    """Joint fit of circles in a, b, ab; each circle's held-out R2 minus the fit without it."""
    a = np.array([p[0] for p in pairs]); b = np.array([p[1] for p in pairs])
    C = {"a": cols(a, c), "b": cols(b, c), "ab": cols(a * b, c)}; one = torch.ones(len(pairs), 1, dtype=torch.float64)
    full = held_out_r2(X, train, torch.cat([one] + list(C.values()), 1))
    return {k: full - held_out_r2(X, train, torch.cat([one] + [v for j, v in C.items() if j != k], 1)) for k in C}


def fit_circle(X, x, c=10):
    """Returns mean (d,), coef (2, d) rows u, v, and orthonormal plane basis (d, 2)."""
    D = torch.cat([torch.ones(len(x), 1, dtype=torch.float64), cols(x, c)], 1)
    coef = torch.linalg.lstsq(D, X).solution
    return X.mean(0), coef[1:], torch.linalg.qr(coef[1:].T)[0]


def rotation(coef, basis, shift):
    """2x2 map in plane coordinates taking the circle's point at theta to its point at theta + 2 pi shift."""
    uv = basis.T @ coef.T; ang = 2 * math.pi * shift
    turn = torch.tensor([[math.cos(ang), math.sin(ang)], [-math.sin(ang), math.cos(ang)]], dtype=uv.dtype)
    return uv @ turn @ torch.linalg.inv(uv)


def layer_hook(model, layer, fn):
    """Edit the residual stream entering `layer` at the last position: fn(last (B,d) float) -> new last."""
    def pre(m, args, kwargs):
        h = args[0] if args else kwargs["hidden_states"]
        h = h.clone(); h[:, -1] = fn(h[:, -1].float()).to(h.dtype)
        if args: return (h,) + tuple(args[1:]), kwargs
        kwargs["hidden_states"] = h; return args, kwargs
    return model.model.layers[layer].register_forward_pre_hook(pre, with_kwargs=True)


def rotate_fn(mean, coef, basis, shift):
    ch = (rotation(coef, basis, shift) - torch.eye(2, dtype=basis.dtype)).float().cuda(); B = basis.float().cuda(); mu = mean.float().cuda()
    return lambda x: x + ((x - mu) @ B) @ ch.T @ B.T


def ablate_fn(mean, basis):
    B = basis.float().cuda(); mu = mean.float().cuda()
    return lambda x: x - ((x - mu) @ B) @ B.T

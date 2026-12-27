# Fixed-N Single-Image Optimization
## Overview
Optimizes a fixed number $N$ of 2D Gaussians to reconstruct a target image by minimizing pixel-wise Mean Squared Error (MSE) using the Adam optimizer [S1, unofficial]. It differs from multi-view or 3D reconstruction methods by operating strictly on single 2D images without camera geometry, and from adaptive density methods by maintaining a constant Gaussian count throughout the optimization process [S1, unofficial].

## How it works
**Inputs:**
- `target`: Tensor of shape $(3, H, W)$ with values in $[0, 1]$ [S1, unofficial].
- `N`: Integer, number of Gaussians (ignored if `init_raw` is provided) [S1, unofficial].
- `iters`: Integer, total optimization steps [S1, unofficial].
- `lr`: Float, Adam learning rate [S1, unofficial].
- `seed`: Integer, random seed for initialization [S1, unofficial].
- `init_raw`: Optional tensor of shape $(N, 9)$; if `None`, random initialization is used [S1, unofficial].
- `log_every`: Integer, frequency of logging snapshots [S1, unofficial].
- `snapshot_iters`: Iterable of iteration indices to save rendered images [S1, unofficial].
- `min_scale`: Float, minimum scale parameter passed to the raw-to-Gaussian converter [S1, unofficial].
- `device`: Optional `torch.device`; defaults to `target.device` or CPU [S1, unofficial].

**Data Structures:**
- `raw`: Tensor of shape $(N, 9)$ containing Gaussian parameters. Requires gradient tracking [S1, unofficial].
- `optimizer`: `torch.optim.Adam` instance managing `raw` [S1, unofficial].
- `rows`: List of dictionaries storing iteration metrics (loss, PSNR, snapshot paths) [S1, unofficial].

**Steps:**
1. **Device Setup**: Set `device` to `target.device` if `None`, else use CPU. Convert `target` to `float32` on `device` [S1, unofficial].
2. **Parameter Initialization**:
   - If `init_raw` is `None`: Generate `raw` using `init_random_raw_gaussians(N, H, W, seed, device)` [S1, unofficial].
   - If `init_raw` is provided: Set `N = init_raw.shape[0]`. Clone `init_raw` to `device` as `float32`, detach gradients, and enable `requires_grad_` [S1, unofficial].
3. **Optimizer Creation**: Initialize `optimizer = torch.optim.Adam([raw], lr=lr)` [S1, unofficial].
4. **Iteration 0**:
   - Convert `raw` to Gaussian representation: `g = raw_to_gaussians(raw, H, W, min_scale)` [S1, unofficial].
   - Render image: `img0 = render_gaussians(g, H, W, background=None)` [S1, unofficial].
   - Compute loss: `loss0 = mse(img0, target)` [S1, unofficial].
   - Record iteration 0 in `rows` [S1, unofficial].
5. **Optimization Loop** (`it` from 1 to `iters`):
   - Zero gradients: `optimizer.zero_grad()` [S1, unofficial].
   - Render: `g = raw_to_gaussians(raw, H, W, min_scale)` [S1, unofficial].
   - Render image: `img = render_gaussians(g, H, W, background=None)` [S1, unofficial].
   - Compute loss: `loss = mse(img, target)` [S1, unofficial].
   - Backpropagate: `loss.backward()` [S1, unofficial].
   - Update parameters: `optimizer.step()` [S1, unofficial].
   - **Logging**: If `it % log_every == 0` or `it == iters`:
     - Render with `no_grad`: `img_now = render_gaussians(raw_to_gaussians(raw, H, W, min_scale), H, W, background=None)` [S1, unofficial].
     - Compute `loss_now = mse(img_now, target)` [S1, unofficial].
     - Append metrics to `rows` [S1, unofficial].
   - **Snapshots**: If `it` in `snapshot_iters`, save `img_now` [S1, unofficial].
6. **Finalization**:
   - Render final image: `final_render = render_gaussians(raw_to_gaussians(raw, H, W, min_scale), H, W, background=None)` [S1, unofficial].
   - Create history DataFrame from `rows`, drop duplicate iterations, sort, and reset index [S1, unofficial].

**Formulas:**
- Loss: $L = \frac{1}{H \times W} \sum_{h=0}^{H-1} \sum_{w=0}^{W-1} \| \text{img}_{h,w} - \text{target}_{h,w} \|_2^2$, where $\text{img}$ and $\text{target}$ are $(3, H, W)$ tensors [S1, unofficial].
- PSNR: $\text{PSNR} = -10 \log_{10}(L)$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn.functional as F
import pandas as pd

def init_random_raw_gaussians(N, H, W, seed, device):
    torch.manual_seed(seed)
    raw = torch.rand(N, 9, device=device)
    raw[:, 0] *= W  # cx
    raw[:, 1] *= H  # cy
    raw[:, 2] += 0.1  # sx
    raw[:, 3] += 0.1  # sy
    raw[:, 4] = 0.0   # rot
    raw[:, 5:8] = torch.rand(3, device=device)  # rgb
    raw[:, 8] = 0.5   # alpha
    return raw

def raw_to_gaussians(raw, H, W, min_scale):
    g = raw.clone()
    g[:, 2] = torch.clamp(g[:, 2], min=min_scale)
    g[:, 3] = torch.clamp(g[:, 3], min=min_scale)
    return g

def render_gaussians(g, H, W, background=None):
    if background is None:
        background = torch.zeros(3, H, W, device=g.device)
    cx, cy = g[:, 0], g[:, 1]
    sx, sy = g[:, 2], g[:, 3]
    rgb = g[:, 5:8]
    alpha = torch.sigmoid(g[:, 8])
    y, x = torch.meshgrid(torch.arange(H, device=g.device), torch.arange(W, device=g.device), indexing='ij')
    coords = torch.stack([x - cx.view(-1, 1, 1), y - cy.view(-1, 1, 1)], dim=-1).float()
    inv_cov = torch.stack([1.0 / (sx.view(-1, 1, 1)**2), 1.0 / (sy.view(-1, 1, 1)**2)], dim=-1)
    exponent = -0.5 * torch.sum((coords**2) * inv_cov, dim=-1)
    weights = alpha.view(-1, 1, 1) * torch.exp(exponent)
    img = torch.zeros(3, H, W, device=g.device)
    for i in range(g.shape[0]):
        img += rgb[i].view(3, 1, 1) * weights[i]
    return torch.clamp(img, 0, 1)

def fixed_n_single_image_optimization(
    target: torch.Tensor,
    N: int,
    iters: int,
    lr: float,
    seed: int,
    init_raw: torch.Tensor = None,
    log_every: int = 10,
    snapshot_iters: list = None,
    min_scale: float = 0.0,
    device: torch.device = None
) -> dict:
    if snapshot_iters is None:
        snapshot_iters = []
    if device is None:
        device = target.device
    target = target.to(device=device, dtype=torch.float32)
    if init_raw is None:
        raw = init_random_raw_gaussians(N, target.shape[1], target.shape[2], seed, device)
    else:
        N = init_raw.shape[0]
        raw = init_raw.detach().to(device=device, dtype=torch.float32).clone()
    raw.requires_grad_(True)
    optimizer = torch.optim.Adam([raw], lr=lr)
    rows = []
    g = raw_to_gaussians(raw, target.shape[1], target.shape[2], min_scale)
    img0 = render_gaussians(g, target.shape[1], target.shape[2], background=None)
    loss0 = F.mse_loss(img0, target)
    rows.append({'iteration': 0, 'loss': loss0.item(), 'psnr': -10 * torch.log10(loss0).item(), 'snapshot': None})
    for it in range(1, iters + 1):
        optimizer.zero_grad()
        g = raw_to_gaussians(raw, target.shape[1], target.shape[2], min_scale)
        img = render_gaussians(g, target.shape[1], target.shape[2], background=None)
        loss = F.mse_loss(img, target)
        loss.backward()
        optimizer.step()
        if (it % log_every == 0) or (it == iters):
            with torch.no_grad():
                g_now = raw_to_gaussians(raw, target.shape[1], target.shape[2], min_scale)
                img_now = render_gaussians(g_now, target.shape[1], target.shape[2], background=None)
                loss_now = F.mse_loss(img_now, target)
            snapshot_path = None
            if it in snapshot_iters:
                pass
            rows.append({'iteration': it, 'loss': loss_now.item(), 'psnr': -10 * torch.log10(loss_now).item(), 'snapshot': snapshot_path})
    with torch.no_grad():
        final_g = raw_to_gaussians(raw, target.shape[1], target.shape[2], min_scale)
        final_render = render_gaussians(final_g, target.shape[1], target.shape[2], background=None)
    history = pd.DataFrame(rows)
    history = history.drop_duplicates(subset=['iteration'], keep='first')
    history = history.sort_values('iteration').reset_index(drop=True)
    return {'raw': raw, 'final_render': final_render, 'history': history}
```

**Parameters:**
- `lr`: Adam learning rate. Typical values not given in the sources.
- `min_scale`: Floor for Gaussian scale; prevents degenerate singularities [S1, unofficial].
- `N`: Fixed count; adaptive density methods may outperform this at matched budgets but are highly sensitive to gradient-percentile settings [S1, unofficial].

**Edge Cases:**
- **Precision**: GPU floating-point results are not bit-identical across hardware [S1, unofficial].
- **Boundaries**: Method is limited to 2D images; no 3D geometry handling [S1, unofficial].
- **Resolution**: Tested up to 96×96 (STL-10); behavior at higher resolutions is not documented [S1, unofficial].

## Operating characteristics
- **Time Complexity**: Linear in `iters` and `N` per step, dominated by rendering and gradient computation [S1, unofficial].
- **Memory Complexity**: $O(N)$ for Gaussian parameters plus $O(H \times W)$ for intermediate render buffers [S1, unofficial].
- **Performance**: Measured on CPU for tests; full benchmarks on Google Colab GPU runtime [S1, unofficial]. Speed-up is iteration-based, not wall-clock [S1, unofficial].
- **Strengths**: Simple, differentiable, pure PyTorch implementation; no custom CUDA kernels required [S1, unofficial].
- **Limitations**: No tiling or sorting optimizations; slow for high resolution; only PSNR/MSE metrics available [S1, unofficial].
- **When to use**: Single-image reconstruction with fixed Gaussian budget; educational or baseline purposes [S1, unofficial].
- **When not to use**: Multi-view reconstruction, high-resolution scenes, or when perceptual metrics (SSIM/LPIPS) are required [S1, unofficial].

## Background
Originated from the project `2d-gaussian-splatting-pca-init` by Mohammed Awad [S1, unofficial]. The method builds on EigenGS, which maps eigenspace representations to Gaussian image space [S1, unofficial]. It is designed for 2D image reconstruction, distinct from 3D Gaussian Splatting [S1, unofficial].

## Sources
[S1] mohammedawad99/2d-gaussian-splatting-pca-init, https://github.com/mohammedawad99/2d-gaussian-splatting-pca-init, fetched 2026-11-05 (unofficial)

# PixGSFlow Training

## Overview
PixGSFlow Training is a multi-phase optimization procedure for a flow-matching model that predicts the motion of 3D Gaussian splats from multi-view images and camera parameters [S1, unofficial]. It solves the problem of learning neural motion fields by combining a direct velocity matching loss with differentiable rendering losses that enforce appearance, geometry, and rotation consistency [S1, unofficial].

## How it works
**Inputs and Outputs:**
The method takes a batch of target splat states $x_1$ (shape $B \times V \times C \times H \times W$), ground truth renderings $gt$ containing `rgb` and `mask` tensors, conditioning labels $labels$, a training phase identifier, and an optional input image $image$ [S1, unofficial]. It outputs a scalar total loss and a dictionary mapping loss component names to their detached float values [S1, unofficial].

**Data Structures:**
The target state $x_1$ contains $B$ batches, $V$ views, $C$ channels (with rotation components located at index $SL\_ROT$), height $H$, and width $W$ [S1, unofficial]. The constant $SL\_ROT$ specifies the channel index for rotation components within the splat representation [S1, unofficial]. The dictionary $PHASE\_WEIGHTS$ maps phase integers $\{1, 2, 3\}$ to weight dictionaries for the loss components $\{fm, rot, app, geo, log\}$ [S1, unofficial]. The configuration object $cfg$ stores hyperparameters including `cond_drop`, `n_classes`, `render_hw`, `bg`, and loss weights ($w\_fm, w\_rot, w\_app, w\_geo\_d, w\_geo\_n, w\_log, w\_lpips$) [S1, unofficial]. Camera-to-world matrices $c2w$, intrinsic matrices $K$, scaled intrinsics $Kr$, and Plücker ray coordinates $plucker$ are registered as persistent buffers [S1, unofficial].

**Numbered Steps:**
1. Retrieve phase-specific weights $wts = PHASE\_WEIGHTS[phase]$ [S1, unofficial]. Generate a random boolean mask $drop = \text{torch.rand}(B) < cfg.cond\_drop$ to conditionally drop labels [S1, unofficial]. Replace dropped labels with $cfg.n\_classes$ and embed the resulting labels via $self.cond\_emb$ to produce the conditioning vector $cond$ [S1, unofficial].
2. Sample a uniform time step $t \sim U[0,1]$ with shape $(B, 1, 1, 1, 1)$ [S1, unofficial]. Sample Gaussian noise $x_0 \sim \mathcal{N}(0,1)$ matching the shape of $x_1$ [S1, unofficial]. Interpolate to obtain $x_t = t \cdot x_1 + (1 - t) \cdot x_0$ and compute the target velocity $v_{target} = x_1 - x_0$ [S1, unofficial].
3. Concatenate Plücker rays to $x_t$ and optionally project/concatenate the input image via $self._with\_rays(x_t, image)$ [S1, unofficial]. Pass the prepared tensor, flattened time $t$, and conditioning $cond$ through the network $self.net$ to predict velocity $v_{pred}$ [S1, unofficial]. If an image was provided, slice the first channel from the prediction: $v_{pred} = v_{pred}[:, 1:]$ [S1, unofficial].
4. Compute the flow matching loss as the mean squared error: $loss_{fm} = \text{MSE}(v_{pred}, v_{target})$ [S1, unofficial].
5. Predict the next state $x_1^{hat} = x_t + (1 - t) \cdot v_{pred}$ [S1, unofficial]. Extract rotation components $q = x_1^{hat}[:, :, SL\_ROT]$ and compute the rotation regularization loss as $loss_{rot} = \text{mean}((\|q\|_2 - 1)^2)$ [S1, unofficial].
6. Initialize $loss_{app} = loss_{geo} = loss_{log} = 0$ [S1, unofficial]. If $wts['app'] > 0$, iterate over each batch sample $b$ and view $vi \in \{0, \dots, cfg.n\_views - 1\}$ [S1, unofficial]. Activate splats from $x_1^{hat}[b]$, render RGB, alpha, and depth using camera parameters $c2w[vi], Kr[vi]$ and resolution $hw = cfg.render\_hw$, and retrieve ground truth $grgb$ and $gm$ [S1, unofficial]. Accumulate appearance loss as $\text{MSE}(rgb, grgb) + cfg.w\_lpips \cdot \text{LPIPS}(rgb, grgb) + \text{MSE}(\alpha, gm)$ [S1, unofficial]. Accumulate geometry loss by computing a mask $m = \text{clamp}(gm, 0, 1)$, a denominator $msum = \max(\sum m, 1.0)$, a depth term $cfg.w\_geo\_d \cdot \frac{\sum ((depth - gd)^2 \cdot m)}{msum}$, and a normal term $cfg.w\_geo\_n \cdot \frac{\sum ((1 - \sum_{dim} (n \cdot gn)) \cdot m)}{msum}$ where $n$ and $gn$ are differentiable normals from predicted and ground truth depth [S1, unofficial]. Accumulate log-likelihood loss as $cfg.w\_log \cdot \text{log\_loss}(rgb, grgb, cfg)$ [S1, unofficial]. Average the accumulated appearance, geometry, and log losses by $k = B \cdot cfg.n\_views$ [S1, unofficial].
7. Combine all losses using phase and configuration weights: $total = cfg.w_{fm} \cdot wts['fm'] \cdot loss_{fm} + cfg.w_{rot} \cdot wts['rot'] \cdot loss_{rot} + cfg.w_{app} \cdot wts['app'] \cdot loss_{app} + wts['geo'] \cdot loss_{geo} + wts['log'] \cdot loss_{log}$ [S1, unofficial]. Return the total loss and a dictionary of detached float values for each component [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn.functional as F

# [G] Standard constants from the source codebase
PHASE_WEIGHTS = {
    1: dict(fm=1.0, rot=0.0, app=0.0, geo=0.0, log=0.0),
    2: dict(fm=1.0, rot=1.0, app=1.0, geo=1.0, log=1.0),
    3: dict(fm=0.0, rot=1.0, app=1.0, geo=1.0, log=1.0)
}
SL_ROT = 0  # [G] Index for rotation components; exact value depends on splat representation layout

def activate_splats(x, cfg, c2w, K):
    # [G] Standard splat activation routine converting latent state to 3D Gaussian parameters
    return x

def depth_to_normals(depth, K):
    # [G] Standard differentiable normal estimation from depth and intrinsics
    return depth  # Placeholder for actual gradient-based normal computation

def lpips_term(rgb, grgb):
    # [G] Standard LPIPS perceptual loss computation
    return torch.tensor(0.0, device=rgb.device)

def log_loss(rgb, grgb, cfg):
    # [G] Standard log-likelihood loss for appearance
    return torch.tensor(0.0, device=rgb.device)

def training_step(self, x1, gt, labels, phase, image=None):
    cfg = self.cfg
    wts = PHASE_WEIGHTS[phase]
    B = x1.shape[0]

    # 1. Conditioning
    drop = torch.rand(B, device=x1.device) < cfg.cond_drop
    cond_labels = torch.where(drop, torch.full_like(labels, cfg.n_classes), labels)
    cond = self.cond_emb(cond_labels)

    # 2. Flow Sampling
    t = torch.rand(B, 1, 1, 1, 1, device=x1.device)
    x0 = torch.randn_like(x1)
    x_t = t * x1 + (1 - t) * x0
    v_target = x1 - x0

    # 3. Network Prediction
    x_input = self._with_rays(x_t, image)
    v_pred = self.net(x_input, t.flatten(), cond)
    if image is not None:
        v_pred = v_pred[:, 1:]

    # 4. Flow Matching Loss
    loss_fm = F.mse_loss(v_pred, v_target)

    # 5. Rotation Loss
    x1_hat = x_t + (1 - t) * v_pred
    q = x1_hat[:, :, SL_ROT]
    loss_rot = ((q.norm(dim=2) - 1) ** 2).mean()

    # 6. Appearance, Geometry, Log Losses
    loss_app = loss_geo = loss_log = x1.sum() * 0.0

    if wts['app'] > 0:
        hw = cfg.render_hw
        k = B * cfg.n_views
        for b in range(B):
            splats = activate_splats(x1_hat[b], cfg, self.c2w, self.K)
            for vi in range(cfg.n_views):
                rgb, alpha, depth = self.renderer(
                    splats, self.c2w[vi], self.Kr[vi], hw, hw, bg=cfg.bg
                )
                grgb = gt['rgb'][b, vi]
                gm = gt['mask'][b, vi]

                # Appearance
                loss_app += F.mse_loss(rgb, grgb)
                loss_app += cfg.w_lpips * lpips_term(rgb, grgb)
                loss_app += F.mse_loss(alpha, gm)

                # Geometry
                m = gm.clamp(0, 1)
                msum = m.sum().clamp_min(1.0)
                gd = gt['depth'][b, vi]

                loss_geo += cfg.w_geo_d * ((depth - gd) ** 2 * m).sum() / msum

                n = depth_to_normals(depth, self.Kr[vi])
                gn = depth_to_normals(gd, self.Kr[vi])
                loss_geo += cfg.w_geo_n * ((1 - (n * gn).sum(0, keepdim=True)) * m).sum() / msum

                # Log Loss
                loss_log += cfg.w_log * log_loss(rgb, grgb, cfg)

        loss_app /= k
        loss_geo /= k
        loss_log /= k

    # 7. Total Loss
    total = (cfg.w_fm * wts['fm'] * loss_fm +
             cfg.w_rot * wts['rot'] * loss_rot +
             cfg.w_app * wts['app'] * loss_app +
             wts['geo'] * loss_geo +
             wts['log'] * loss_log)

    loss_dict = {
        'fm': loss_fm, 'rot': loss_rot, 'app': loss_app,
        'geo': loss_geo, 'log': loss_log, 'total': total
    }
    return total, {k: float(v.detach()) for k, v in loss_dict.items()}
```

**Parameters:**
*   `PHASE_WEIGHTS`: Dictionary defining loss weights for phases 1, 2, and 3 [S1, unofficial]. Phase 1 enables only flow matching (`fm=1.0`). Phase 2 enables all losses (`fm=1.0, rot=1.0, app=1.0, geo=1.0, log=1.0`). Phase 3 disables flow matching but retains all other losses (`fm=0.0, rot=1.0, app=1.0, geo=1.0, log=1.0`) [S1, unofficial].
*   `cfg.cond_drop`: Probability of dropping conditioning labels [S1, unofficial].
*   `cfg.n_classes`: Number of class labels for conditioning [S1, unofficial].
*   `cfg.render_hw`: Height and width for rendering [S1, unofficial].
*   `cfg.w_lpips`: Weight for LPIPS loss [S1, unofficial].
*   `cfg.w_geo_d`: Weight for depth geometry loss [S1, unofficial].
*   `cfg.w_geo_n`: Weight for normal geometry loss [S1, unofficial].
*   `cfg.w_log`: Weight for log loss [S1, unofficial].
*   `cfg.w_fm`: Weight for flow matching loss [S1, unofficial].
*   `cfg.w_rot`: Weight for rotation loss [S1, unofficial].
*   `cfg.w_app`: Weight for appearance loss [S1, unofficial].
*   `SL_ROT`: Index for rotation components in the splat representation [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Division by Zero:** The geometry loss denominator $msum$ is clamped to a minimum of 1.0 to prevent division by zero when the mask sum is 0 [S1, unofficial].
*   **Conditioning Drop:** High values of `cfg.cond_drop` require the model to learn robust unconditional generation capabilities to avoid ignoring labels [S1, unofficial].
*   **Precision:** The rotation loss penalizes deviations from unit norm in extracted rotation components, requiring stable gradient flow through the network and splat activation [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. The training step requires a forward pass through a MultiView DiT network followed by a differentiable rendering loop over $B \times cfg.n\_views$ views [S1, unofficial].
*   **Memory Complexity:** Not given in the sources. The method stores intermediate tensors for $x_t$, $v_{pred}$, and rendered outputs for all views in the batch [S1, unofficial].
*   **Strengths:** The multi-phase approach sequentially learns basic flow dynamics, jointly optimizes visual and geometric fidelity, and refines geometry and appearance without flow matching constraints [S1, unofficial].
*   **Limitations:** The differentiable rendering loop significantly increases training time compared to methods that skip per-view rendering during loss computation [S1, unofficial].
*   **When to use:** When high-fidelity, view-consistent motion fields are required and computational resources accommodate differentiable rendering during training [S1, unofficial].
*   **When not to use:** When real-time training or low-latency inference is prioritized over visual fidelity [S1, unofficial].

## Background
PixGSFlow Training originates from the PixGS project, an unofficial implementation exploring flow-matching models for 3D Gaussian Splatting motion [S1, unofficial]. The method was developed to improve motion prediction accuracy by leveraging the expressive capacity of flow models and enforcing geometric constraints through differentiable rendering [S1, unofficial].

## Sources
[S1] jaco-bro/PixGS, https://github.com/jaco-bro/PixGS, fetched 2026-11-03 (unofficial)

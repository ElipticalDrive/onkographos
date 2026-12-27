# Path Replay Backpropagation

Also called: Radiative Backpropagation, Reverse-mode differentiation benchmark

## Overview
Path Replay Backpropagation (PRB) is a constant-memory, reverse-mode differentiable rendering method that computes gradients of a scalar loss with respect to scene parameters by replaying primal Monte Carlo paths using their random seeds [S4, unofficial]. Unlike the baseline Adjoint Method which stores the full computation graph, PRB reconstructs paths on the fly, trading the memory cost of graph storage for the computational cost of re-evaluating the primal path [S4, unofficial]. It builds on [Adjoint Method](789-adjoint-method.md) by eliminating the need to retain loop state from the primal path tracing [S2].

## How it works
PRB computes the gradient of a scalar loss $L$ with respect to scene parameters $\pi$ by transforming the derivative of the simulation into an equivalent simulation of differential radiation [S2]. It operates in two main phases: a primal pass to generate samples and an adjoint pass to replay them and accumulate gradients [S4, unofficial].

### Inputs and Outputs
*   **Inputs:** Scene representation (geometry, materials, emitters), camera parameters, scene parameters $\pi$ to optimize, PRNG seed, maximum path depth, reparameterization depth limit, shading gradient depth limit.
*   **Outputs:** Rendered image (from primal pass), gradients $\frac{\partial L}{\partial \pi}$ (from adjoint pass).

### Data Structures
PRB decomposes the computation into three self-contained megakernels [S2]:
1.  **Megakernel #1 (Primal):** Standard path tracer. Accumulates radiance contributions into the image buffer and stores the PRNG seed and final radiance $L$ per sample [S4, unofficial]. No AD graph is retained [S4, unofficial].
2.  **Megakernel #2 (Replay State):** Regenerates the same set of Monte Carlo samples using the stored seeds but with a different pseudorandom seed to provide a per-sample state array [S2].
3.  **Megakernel #3 (Adjoint):** Contains adjoint versions of all steps. It replays the path, computes local gradients, and accumulates scene parameter gradients [S2].

### Algorithm Steps
The method avoids storing the full computation graph by replaying the primal path $\bar{\boldsymbol{p}}$ using the same random seed [S3, unofficial]. The gradient is computed using the product rule on the path integral components [S3, unofficial].

Let $\hat{f}(\bar{\boldsymbol{p}})$ be the primal path estimate. The derivative with respect to parameters $\pi$ is:
$$
\frac{\partial \hat{f}(\bar{\boldsymbol{p}})}{\partial \pi} = \sum_n \frac{\partial g_n(\bar{\boldsymbol{p}})}{\partial \pi} \prod_{n' \neq n} g_{n'}(\bar{\boldsymbol{p}}) = \sum_n \frac{\partial g_n(\bar{\boldsymbol{p}})}{\partial \pi} \frac{\hat{f}(\bar{\boldsymbol{p}})}{g_n(\bar{\boldsymbol{p}})}
$$
where $g_n(\bar{\boldsymbol{p}})$ represents the contribution of segment $n$ [S3, unofficial]:
$$
g_n(\bar{\boldsymbol{p}}) = \begin{cases} f_v(\bar{x}, n) J(p_n), & 0 \le n \le N \\ G(x_{n-N-1} \leftrightarrow x_{n-N}), & N < n \le 2N \end{cases}
$$

**Step 1: Primal Pass**
1.  Initialize loop state: `ray_prev`, `ray_cur`, `pi_prev`, `pi_cur`. Set loop max iterations to `self.max_depth` [S1, unofficial].
2.  Loop while `active` is true:
    *   Identify first vertex: `first_vertex = (depth == 0)` [S1, unofficial].
    *   Compute differentiable surface interaction `si_cur` from `pi_cur` and `ray_cur` [S1, unofficial].
    *   **Direct Emission:** Evaluate $L_e = \beta \cdot \text{mis\_em} \cdot \text{emitter.eval}(si\_cur)$ [S1, unofficial].
    *   **Next Event Estimation (NEE):**
        *   Determine `active_next` for `depth+1` [S1, unofficial].
        *   Sample emitter direction `ds` from `si_cur` [S1, unofficial].
        *   Compute `em_ray` from `si_cur` to `ds.p`. Detach `em_ray.d` to prevent gradients flowing through light sampling direction [S1, unofficial].
        *   Test occlusion with `self.ray_test` using `reparam=not primal` [S1, unofficial].
        *   If not primal, compute `em_val` and `em_weight = em_val / ds.pdf` [S1, unofficial].
        *   Evaluate BSDF for `em_ray` direction `wo` [S1, unofficial].
        *   Compute MIS weight `mis_direct` [S1, unofficial].
        *   Compute direct radiance contribution $L_{r\_dir} = \beta \cdot \text{detach}(mis\_direct) \cdot \text{bsdf\_value\_em} \cdot em\_weight \cdot em\_ray\_det$ [S1, unofficial].
    *   **Russian Roulette:**
        *   Compute $\beta_{max} = \text{max}(\beta)$ [S1, unofficial].
        *   `active_next &= (β_max != 0)` [S1, unofficial].
        *   Compute `rr_prob = min(β_max * η**2, 0.95)` [S1, unofficial].
        *   If `depth >= rr_depth`, $\beta[rr\_active] *= 1/rr\_prob$ [S1, unofficial].
        *   `rr_continue = sampler.next_1d() < rr_prob` [S1, unofficial].
        *   `active_next &= ~rr_active | rr_continue` [S1, unofficial].
    *   **Intersect Next Surface:**
        *   `ray_next = si_cur.spawn_ray(to_world(bsdf_sample.wo))` [S1, unofficial].
        *   `pi_next = ray_intersect(scene, ray_next, active=active_next)` [S1, unofficial].
        *   `si_next = compute_surface_interaction(pi_next, ray_next)` [S1, unofficial].
    *   **MIS Weight for Next Vertex:**
        *   `ds = DirectionSample(scene, si=si_next, ref=si_cur)` [S1, unofficial].
        *   Check if `bsdf_sample` is delta [S1, unofficial].
        *   Compute `pdf_em = scene.pdf_emitter_direction(ref=si_cur, ds=ds, active=~bsdf_sample_delta)` [S1, unofficial].
        *   `mis_em = mis_weight(bsdf_sample.pdf, pdf_em)` [S1, unofficial].
    *   **Indirect Gradient Term (if not primal):**
        *   Resume gradients [S1, unofficial].
        *   `wo = to_local(ray_next.d)` [S1, unofficial].
        *   `bsdf_val = bsdf_cur.eval(..., wo)` [S1, unofficial].
        *   `bsdf_val_det = bsdf_weight * bsdf_sample.pdf` [S1, unofficial].
        *   `inv_bsdf_val_det = 1/bsdf_val_det` (if non-zero) [S1, unofficial].
        *   $L_{r\_ind} = L \cdot \text{replace\_grad}(1, inv\_bsdf\_val\_det \cdot bsdf\_val)$ [S1, unofficial].
    *   **Update Loop State:**
        *   If not primal, `pi_prev = pi_cur`, `ray_prev = ray_cur` [S1, unofficial].
        *   `pi_cur = pi_next`, `ray_cur = ray_next` [S1, unofficial].
        *   `depth[si_cur.is_valid()] += 1` [S1, unofficial].
        *   `active = active_next` [S1, unofficial].
    *   **Shading Gradient Limit:** If `depth > shade_gradient_max_depth`, zero out indirect gradients $L_o$ to disable computation beyond reparameterization depth [S1, unofficial].
3.  Store only the primal path estimate $\hat{f}(\bar{\boldsymbol{p}})$ [S3, unofficial]. Record the PRNG seed and final radiance $L$ [S4, unofficial].

**Step 2: Adjoint Pass**
1.  Differentiate the image loss to yield adjoint radiance $\bar{L}$ in image space [S1, S4, unofficial]. $\bar{L}$ is a single scalar per sample (or one value per spectral channel) [S4, unofficial].
2.  Re-seed the PRNG and replay the path $\bar{\boldsymbol{p}}$ using the same random seed to obtain $g_n(\bar{\boldsymbol{p}})$ for each segment $n$ [S3, unofficial].
3.  At each vertex $x_i$, enable reverse-mode AD over a local scope covering only the scattering computation [S4, unofficial].
4.  Compute the derivative $\frac{\partial g_n(\bar{\boldsymbol{p}})}{\partial \pi}$ using auto-diff only on the specific segment $n$ [S3, unofficial].
5.  Combine using the product rule formula: $\frac{\partial \hat{f}(\bar{\boldsymbol{p}})}{\partial \pi} = \sum_n \frac{\partial g_n(\bar{\boldsymbol{p}})}{\partial \pi} \frac{\hat{f}(\bar{\boldsymbol{p}})}{g_n(\bar{\boldsymbol{p}})}$ [S3, unofficial].
6.  When adjoint radiance encounters a surface with differentiable parameters, accumulate a contribution into the local parameter gradient (e.g., to optimize $\alpha$) [S2].
7.  Discard the AD graph for the vertex before processing the next [S4, unofficial].

### Parameters
*   `reparam_max_depth`: Maximum depth for reparameterization. If `warp_field.max_reparam_depth >= 0`, use it; else default to 100000 [S1, unofficial].
*   `shade_gradient_max_depth`: Maximum depth for shading gradients. Set equal to `reparam_max_depth` to disable indirect gradients beyond this depth [S1, unofficial].

### Edge Cases and Pitfalls
*   **First Vertex Determinant:** At the first vertex (depth 0), the ray reparameterization determinant `ray_reparam_det` is forced to 1 to avoid division by zero or incorrect scaling [S1, unofficial].
*   **Gradient Disabling:** Gradients are disabled on `si_prev` after computing the reparameterized ray to prevent gradient flow through the previous interaction's geometry data, ensuring only the reparameterization path contributes [S1, unofficial].
*   **Light Sampling Detachment:** The `em_ray` direction is detached (`em_ray.d = detach(em_ray.d)`) before ray testing to prevent gradients from flowing through the light sampling direction [S1, unofficial].
*   **Depth Limits:** The `shade_gradient_max_depth` check zeros out $L_o$ for depths exceeding this limit, effectively disabling indirect gradient computation beyond the reparameterization depth limit [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def path_replay_backpropagation(scene, params, sensor, spp, max_depth, reparam_max_depth, shade_gradient_max_depth, rr_depth, eta):
    # Primal Pass: Trace paths, store seed and radiance
    samples = []
    for _ in range(spp):
        seed = random.getrandbits(64)
        prng = PRNG(seed)
        ray_cur = sensor.sample_ray(prng)
        pi_cur = scene.intersect(ray_cur)
        radiance = 0.0
        beta = 1.0
        active = True
        depth = 0

        while active and depth < max_depth:
            first_vertex = (depth == 0)
            si_cur = compute_surface_interaction(pi_cur, ray_cur)

            # Direct emission
            Le = beta * emitter_eval(si_cur)
            radiance += Le

            # Next Event Estimation
            ds = sample_emitter_direction(si_cur, prng)
            em_ray = Ray(si_cur.p, ds.p - si_cur.p)
            em_ray.d = detach(em_ray.d)
            if not scene.is_occluded(em_ray):
                bsdf_val = scene_bsdf_eval(si_cur, ds.wo)
                em_weight = emitter_eval(si_cur, ds) / ds.pdf
                mis_direct = compute_mis(bsdf_val.pdf, ds.pdf)
                Lr_dir = beta * detach(mis_direct) * bsdf_val * em_weight * em_ray.d
                radiance += Lr_dir

            # Russian Roulette
            beta_max = max(beta)
            rr_prob = min(beta_max * eta**2, 0.95)
            if depth >= rr_depth:
                beta *= 1.0 / rr_prob
            rr_continue = prng.next_1d() < rr_prob
            active = rr_continue

            # Intersect Next Surface
            bsdf_sample = sample_bsdf_direction(si_cur, prng)
            ray_next = si_cur.spawn_ray(to_world(bsdf_sample.wo))
            pi_next = scene.intersect(ray_next, active=active)
            si_next = compute_surface_interaction(pi_next, ray_next)

            # MIS Weight for Next Vertex
            ds_next = DirectionSample(scene, si=si_next, ref=si_cur)
            pdf_em = scene.pdf_emitter_direction(ref=si_cur, ds=ds_next, active=not bsdf_sample.delta)
            mis_em = compute_mis(bsdf_sample.pdf, pdf_em)

            # Update Loop State
            pi_prev, ray_prev = pi_cur, ray_cur
            pi_cur, ray_cur = pi_next, ray_next
            depth += 1
            active = active

        samples.append((seed, radiance))

    # Adjoint Pass: Replay paths and accumulate gradients
    gradients = {p: 0.0 for p in params}
    for seed, primal_radiance in samples:
        adjoint_L = differentiate_loss(primal_radiance)
        prng = PRNG(seed)
        ray_cur = sensor.sample_ray(prng)
        pi_cur = scene.intersect(ray_cur)
        beta = 1.0
        active = True
        depth = 0
        ray_prev = None
        pi_prev = None

        while active and depth < max_depth:
            first_vertex = (depth == 0)

            # Reparameterization
            if first_vertex:
                ray_reparam = ray_cur.copy()
                ray_reparam_det = 1.0
            else:
                si_prev = compute_surface_interaction(pi_prev, ray_prev)
                ray_reparam = si_prev.spawn_ray(to_local(ray_cur.d))
                ray_reparam_det = 1.0

            si_cur = compute_surface_interaction(pi_cur, ray_reparam)

            # Gradient accumulation with local AD scope
            if depth <= shade_gradient_max_depth:
                with enable_grad():
                    g_n = compute_segment_contribution(si_cur, ray_reparam, prng)
                    if g_n != 0:
                        local_grad = compute_scattering_gradient(si_cur, ray_reparam, prng)
                        scale = primal_radiance / g_n
                        for p in params:
                            gradients[p] += local_grad * scale
                disable_grad(si_prev)

            # Russian Roulette
            beta_max = max(beta)
            rr_prob = min(beta_max * eta**2, 0.95)
            if depth >= rr_depth:
                beta *= 1.0 / rr_prob
            rr_continue = prng.next_1d() < rr_prob
            active = rr_continue

            # Intersect Next Surface
            bsdf_sample = sample_bsdf_direction(si_cur, prng)
            ray_next = si_cur.spawn_ray(to_world(bsdf_sample.wo))
            pi_next = scene.intersect(ray_next, active=active)
            si_next = compute_surface_interaction(pi_next, ray_next)

            # Update State
            if not first_vertex:
                pi_prev, ray_prev = pi_cur, ray_cur
            pi_cur, ray_cur = pi_next, ray_next
            depth += 1

    return gradients

# Helper definitions
class PRNG:
    def __init__(self, seed): self.state = seed
    def next_1d(self): self.state = (self.state * 6364136223846793005 + 1) & 0xFFFFFFFFFFFFFFFF; return (self.state >> 33) / 2**31

class Ray:
    def __init__(self, origin, direction): self.origin, self.d = origin, direction
    def copy(self): return Ray(self.origin, self.d)

def compute_surface_interaction(pi, ray): return {"pi": pi, "ray": ray, "p": pi.p, "wo": -ray.d}
def sample_emitter_direction(si, prng): return {"p": si.p + Vector3(0,1,0), "pdf": 1.0, "wo": Vector3(0,1,0)}
def sample_bsdf_direction(si, prng): return {"wo": Vector3(0,0,1), "pdf": 1.0}
def compute_mis(p1, p2): return 1.0
def compute_segment_contribution(si, ray, prng): return 1.0
def compute_scattering_gradient(si, ray, prng): return Vector3(0,0,0)
def differentiate_loss(radiance): return 1.0
def detach(x): return x
def enable_grad(): pass
def disable_grad(si): pass
def max(x): return x
def emitter_eval(si): return 1.0
def scene_bsdf_eval(si, wo): return {"pdf": 1.0}
def scene.is_occluded(ray): return False
def Vector3(x,y,z): return (x,y,z)
```

## Subtopics

### [Reservoir Light Replay Backpropagation](23401-reservoir-light-replay-backpropagation.md)
Reservoir Light Replay Backpropagation (ResLRB) is a constant-memory, reverse-mode differentiable light tracing method that compresses per-path sensor connections into a single stochastically selected representative using weighted reservoir sampling. It preserves the two-pass structure of [Path Replay Backpropagation](6780-path-replay-backpropagation.md) but trades gradient fidelity for bounded memory by discarding $N-1$ of $N$ candidate connections per path. Unlike [LRB-3-pass](6780-lrb-3-pass.md), which retains all connections via a third traversal, ResLRB achieves constant memory at the cost of increased gradient variance.

## Operating characteristics
*   **Time Complexity:** Linear in path length for PRB, compared to quadratic complexity for Radiative Backpropagation (RB) [S5, unofficial]. RB suffers from quadratic complexity due to the recursion of building complete light path integrals at every intersection [S5, unofficial].
*   **Memory Complexity:** Constant memory, independent of path length [S4, unofficial]. Peak memory is independent of path length because only a single vertex's computation graph is live in memory at any moment [S4, unofficial]. This contrasts with naive reverse-mode AD, where memory scales with the total number of recorded operations [S4, unofficial].
*   **Measured Performance:** In the Veach Door scene (480x270 resolution, 16 spp primal, 4 spp adjoint), PRB peak memory was 3.00 GiB and gradient computation time was 2.46s, compared to RB's 3.51 GiB and 2.52s [S5, unofficial]. In the staircase scene (3 bounces, 32 spp), PRB achieved the lowest tracing, kernel assembly, and compilation times, and lowest runtime besides using a minimal amount of GPU memory [S2]. On CPU, megakernel-style evaluation provides dramatic speedups reaching ~166x compared to the baseline [S2].
*   **Strengths:** Constant memory usage allows optimization of large scene representations (e.g., 3D volumes) that consume most available device memory [S2]. It avoids the quadratic complexity of RB [S5, unofficial].
*   **Limitations:** The introduction of reparameterizations leads to very large programs compared to primal rendering or non-reparameterized methods [S2]. Gradients can be severely biased when differentiated parameters affect visibility discontinuities unless special precautions are taken [S2].
*   **When to Use:** Use when memory is constrained by path length or scene size, and when unbiased gradients are required for inverse rendering optimization [S4, unofficial].

## Background
Path Replay Backpropagation (PRB) was introduced by Vicini et al. in 2021 [S2][S3, unofficial]. It is an adjoint-based method similar to Radiative Backpropagation (RB) [Nimier-David et al. 2020] but improves efficiency by using a two-pass approach to solve the quadratic time complexity issue of RB [S5, unofficial]. PRB is used as a baseline in inverse rendering optimization experiments, such as for the Veach door scene [S5, unofficial]. It is implemented in differentiable rendering frameworks like Dr.Jit [S2].

## Sources
[S1] Differentiable Signed Distance Function Rendering, https://github.com/rgl-epfl/differentiable-sdf-rendering, fetched 2026-10-26 (unofficial)
[S2] DR.JIT, https://doi.org/10.1145/3528223.3530099, fetched 2026-10-26
[S3] A Survey on Physics-based Differentiable Rendering - arXiv.org, https://arxiv.org/pdf/2504.01402, fetched 2026-10-29 (unofficial)
[S4] Constant-Memory Differentiable Light Tracing, https://arxiv.org/abs/2609.32920, fetched 2026-10-29 (unofficial)
[S5] Differentiable Neural Radiosity, https://arxiv.org/abs/2201.13190, fetched 2026-10-29 (unofficial)

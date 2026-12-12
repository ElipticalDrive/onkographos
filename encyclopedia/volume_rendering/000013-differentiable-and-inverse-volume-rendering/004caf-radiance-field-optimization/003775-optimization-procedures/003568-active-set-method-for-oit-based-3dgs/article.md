# Active Set Method for OIT-based 3DGS

Also called: Active Set OIT 3DGS, SparseOIT, SparseOIT Active Set, SparseOIT acceleration

## Overview
The Active Set Method for OIT-based 3DGS (SparseOIT) is an optimization strategy that accelerates the training of Order-Independent Transparency (OIT) based 3D Gaussian Splatting by exploiting the sparsity of variable dependencies among Gaussian splats [S1, unofficial]. Unlike standard 3DGS, which sorts all Gaussians per pixel, SparseOIT removes the depth sorting step entirely and freezes converged or simple Gaussians, optimizing only a subset of active variables to reduce computational cost [S1, unofficial]. This approach achieves comparable novel-view quality to volumetric rendering methods while significantly outperforming existing OIT-based methods in training speed [S1, unofficial].

## How it works
The method operates by maintaining an active set of Gaussian splats $A$ that require optimization updates, while the complement set $\bar{A}$ (non-active Gaussians) is frozen [S1, unofficial]. It uses pre-rendered images to handle the non-active set efficiently and subsampling to estimate gradients for updating the active set membership [S1, unofficial].

### Inputs and Outputs
- **Inputs**: Training images $I$, pre-rendered images $I^{pre}$, initial Gaussian parameters $G = \{\bm{\mu}, \bm{q}, \bm{s}, o, \bm{h}, w\}$, initial active set $A$, iteration threshold $K$ [S1, unofficial].
- **Outputs**: Optimized Gaussian parameters $G$ [S1, unofficial].

### Data Structures
- **Gaussian Attributes $G$**: Each Gaussian $i$ has position $\bm{\mu}_i$, quaternion $\bm{q}_i$, scale $\bm{s}_i$, opacity $o_i$, spherical harmonics coefficients $\bm{h}_i$, and weight $w_i$ [S1, unofficial].
- **Active Set $A$**: A subset of indices $\{i\}$ representing Gaussians currently being optimized [S1, unofficial].
- **Pre-rendered Images $I^{pre}$**: One image per training view, storing the accumulated contribution of non-active Gaussians $\bar{A}$ [S1, unofficial].

### Parameters
- $\epsilon_v$: Threshold for gradient norm to determine activeness for attribute $v$, empirically set to balance efficiency and performance [S1, unofficial].
- $K$: Iteration count after which the active set method is activated, value 15,000 iterations [S1, unofficial].
- $N_{sub}$: Number of subsampled views for active set update, value 30 views [S1, unofficial].

### Algorithm Steps
1. Initialize active set $A$ to all Gaussians and pre-rendered images $I^{pre}$ for all training views [S1, unofficial].
2. While not converged:
3. Sample a training view $i$ and its corresponding pre-rendered image $I_i^{pre}$ [S1, unofficial].
4. Rasterize only the active Gaussians $G_A$ using $I_i^{pre}$ as the background to get the output image $I_i^{out}$ [S1, unofficial].
5. Compute the photometric loss $L$ between the target image $I_i$ and the rendered image $I_i^{out}$ [S1, unofficial].
6. Compute gradients $\nabla L$ and update only the parameters of Gaussians in $A$ ($G_A$) using an optimizer [S1, unofficial].
7. If $t \ge K$ and it is an active set update iteration:
8. Select $N_{sub}=30$ views using farthest point sampling with random initialization from the training views [S1, unofficial].
9. For each subsampled view $j$:
10. Rasterize all Gaussians $G$ using $I_j^{pre}$ to get $I_j^{out}$ [S1, unofficial].
11. Compute loss $L_j$ between $I_j^{out}$ and target $I_j$ [S1, unofficial].
12. Compute gradients $\nabla L_j$ for all Gaussians [S1, unofficial].
13. Update active set $A$ based on $\{L_j\}$ using the activeness indicator:
$$
\bm {1}_{\textup {active}}(i) = \forall v \in \{\bm {\mu }_i, \bm {q}_i, \bm {s}_i, o_i, \bm {h}_i, w_i\},~(\|\nabla _v\| > \epsilon _v)
$$
Gaussians satisfying the condition are added to $A$, others are moved to $\bar{A}$ [S1, unofficial].
14. Delay the update of pre-rendered images until they are next used for training, rather than updating them immediately after each active set update [S1, unofficial].
15. Increment iteration counter $t$.

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def active_set_oit_3dgs(training_views, initial_gaussians, K=15000, N_sub=30, epsilon_v=1e-4):
    G = initial_gaussians
    A = set(range(len(G)))
    I_pre = {v.id: zeros_like(v.image) for v in training_views}
    t = 0
    while not converged(G):
        view = sample_view(training_views)
        I_target = view.image
        I_bg = I_pre[view.id]
        I_out = rasterize(G[A], I_bg, view)
        L = compute_loss(I_target, I_out)
        grads = compute_gradients(L, G[A])
        G[A] = update_optimizer(G[A], grads)
        if t >= K and t % 100 == 0:
            subsampled = farthest_point_sampling(training_views, N_sub)
            max_grads = {i: 0.0 for i in range(len(G))}
            for sv in subsampled:
                I_bg_sv = I_pre[sv.id]
                I_out_sv = rasterize(G, I_bg_sv, sv)
                L_sv = compute_loss(sv.image, I_out_sv)
                grads_sv = compute_gradients(L_sv, G)
                for i in range(len(G)):
                    for attr in ['mu', 'q', 's', 'o', 'h', 'w']:
                        n = norm(grads_sv[i][attr])
                        if n > max_grads[i]: max_grads[i] = n
            new_A = {i for i in range(len(G)) if max_grads[i] > epsilon_v}
            removed = A - new_A
            A = new_A
            mark_lazy_update(removed)
        t += 1
    return G

def rasterize(G_subset, I_background, view):
    I_rendered = copy(I_background)
    for g in G_subset:
        contribution = project_and_blend(g, view)
        I_rendered = blend(I_rendered, contribution)
    return I_rendered

def farthest_point_sampling(views, k):
    selected = [random.choice(views)]
    while len(selected) < k:
        max_d = -1
        best_v = None
        for v in views:
            if v in selected: continue
            d = min(distance(v, s) for s in selected)
            if d > max_d: max_d, best_v = d, v
        selected.append(best_v)
    return selected
```

### Edge Cases and Pitfalls
- **Pre-render Update Cost**: Directly updating all pre-rendered images after each active set update is prohibitive due to sparsity and poor GPU parallelism; the solution is to delay the update until the image is next used for training [S1, unofficial].
- **Active Set Update Complexity**: Naively updating the active set by re-evaluating gradients of all Gaussians for all views has complexity comparable to a full-variable update, negating acceleration; subsampling approximates gradients with sublinear complexity [S1, unofficial].
- **Variance**: The method exhibits noticeable variance across different runs due to stochastic subsampling, leading to PSNR differences up to 0.6 dB on some scenes; reported values are averaged over multiple runs [S1, unofficial].
- **Initial Stage**: The active set is almost full in the initial stage, so the method is activated only after $K=15,000$ iterations when densification is complete [S1, unofficial].

## Operating characteristics
- **Time Complexity**: The training loop complexity is proportional to the size of the active set $|A|$ rather than the total number of Gaussians $|G|$ [S1, unofficial]. The active set update complexity is $O(N_{sub} \cdot |G|)$, which is sublinear with respect to the total training cost if $N_{sub} \ll N_{views}$ and $|A| \ll |G|$ [S1, unofficial].
- **Memory Complexity**: Requires storing pre-rendered images for all training views, adding memory overhead proportional to $N_{views} \times W \times H \times C$ [G].
- **Performance**: SparseOIT significantly reduces training time compared to standard OIT-based 3DGS and volumetric methods, while maintaining comparable novel-view rendering quality (PSNR) [S1, unofficial].
- **Strengths**: Eliminates depth sorting overhead; accelerates training by freezing converged Gaussians; leverages GPU acceleration techniques such as Taming-3DGS [S1, unofficial].
- **Limitations**: Introduces variance in results due to subsampling; requires careful tuning of $\epsilon_v$ and $K$; memory overhead for pre-rendered images [S1, unofficial].

## Background
The Active Set Method for OIT-based 3DGS, also known as SparseOIT, was proposed to address the computational inefficiencies of OIT-based 3D Gaussian Splatting [S1, unofficial]. Standard 3DGS relies on depth sorting, which is expensive, while OIT-based methods remove sorting but suffer from other bottlenecks [S1, unofficial]. SparseOIT observes that Gaussian splats have sparse variable dependencies and that many Gaussians converge quickly and can be frozen [S1, unofficial]. By applying an active set optimization method, SparseOIT accelerates training [S1, unofficial]. The method integrates GPU acceleration techniques like those in Taming-3DGS to reduce the performance gap with volumetric rendering methods [S1, unofficial].

## Sources
[S1] SparseOIT: Improving Order-Independent Transparency 3DGS via Active Set Method, https://doi.org/10.48550/arXiv.2605.13855, fetched 2026-10-29 (unofficial)

# Active Set Method for OIT-based 3DGS

Also called: Active Set OIT 3DGS, SparseOIT, SparseOIT Active Set, SparseOIT acceleration

## Overview
The Active Set Method for OIT-based 3DGS (SparseOIT) is an optimization strategy that accelerates the training of Order-Independent Transparency (OIT) 3D Gaussian Splatting by exploiting the sparsity of variable dependencies among Gaussian splats [S1, unofficial]. Unlike standard OIT methods that process all Gaussians per pixel, SparseOIT maintains an "active set" of Gaussians requiring optimization updates while freezing the rest, thereby removing the need for depth sorting and reducing computational cost [S1, unofficial]. It distinguishes itself from sibling methods by combining OIT rendering with an active set heuristic that updates the set via subsampled views, achieving performance comparable to volumetric rendering methods while significantly outperforming existing OIT approaches [S1, unofficial].

## How it works

### Inputs and Outputs
*   **Inputs:** A set of training views (images and camera poses), an initial set of Gaussian splats $G$ with attributes (position $\bm{\mu}$, quaternion $\bm{q}$, scale $\bm{s}$, opacity $o$, spherical harmonics $\bm{h}$, weight $w$), and a pre-rendered image cache $I^{pre}$ for each training view [S1, unofficial].
*   **Outputs:** Optimized Gaussian parameters $G$ and final rendered images [S1, unofficial].

### Data Structures
*   **Gaussian Set $G$:** Contains all Gaussian splats. Each Gaussian $i$ has attributes $\{\bm{\mu}_i, \bm{q}_i, \bm{s}_i, o_i, \bm{h}_i, w_i\}$ [S1, unofficial].
*   **Active Set $A \subseteq G$:** The subset of Gaussians currently being optimized [S1, unofficial].
*   **Non-Active Set $\bar{A} = G \setminus A$:** The subset of Gaussians frozen during the current optimization stage [S1, unofficial].
*   **Pre-rendered Images $I^{pre}$:** For each training view, an image storing the accumulated color contribution of the non-active set $\bar{A}$ [S1, unofficial].
*   **Activeness Indicator $\mathbf{1}_{\text{active}}(i)$:** A boolean flag for each Gaussian $i$ indicating if it belongs to $A$ [S1, unofficial].

### Parameters
*   **$K$:** The iteration count after which the active set method is activated. Value: 15,000 iterations [S1, unofficial].
*   **$\epsilon_v$:** Threshold for the gradient norm of attribute $v$ to determine activeness. Empirically set to balance efficiency and performance [S1, unofficial].
*   **$N_{sub}$:** Number of subsampled views used for active set updates. Value: 30 views [S1, unofficial].

### Algorithm Steps

1.  **Initialization:** Initialize Gaussian parameters $G$ using standard 3DGS densification [G]. Initialize the active set $A$ to include all Gaussians [S1, unofficial]. Initialize pre-rendered images $I^{pre}$ for all training views by rasterizing the non-active set (initially empty) [S1, unofficial].
2.  **Training Loop:** Iterate until convergence [S1, unofficial].
3.  **Check Activation:** If current iteration $k < K$, perform standard 3DGS optimization on all Gaussians [S1, unofficial]. If $k \ge K$, proceed with Active Set optimization [S1, unofficial].
4.  **Sample View:** Select a training view $i$ and retrieve its ground truth image $I_i$ and pre-rendered image $I_i^{pre}$ [S1, unofficial].
5.  **Render Active Set:** Rasterize only the active Gaussians $G_A$ using the pre-rendered image $I_i^{pre}$ as the background to produce the output image $I_i^{out}$ [S1, unofficial]. This step leverages the OIT property where Gaussians do not require sorting [S1, unofficial].
6.  **Compute Loss:** Calculate the loss $L$ between the ground truth $I_i$ and the rendered output $I_i^{out}$ [S1, unofficial].
7.  **Update Active Gaussians:** Compute gradients $\nabla L$ and update only the parameters of Gaussians in $A$ using an optimizer (e.g., Adam) [S1, unofficial].
8.  **Active Set Update (Periodic):** If the current iteration is an active set update iteration (e.g., every $M$ steps, or as defined by the implementation schedule):
    a.  **Subsample Views:** Select a subset of $N_{sub}$ views using farthest point sampling with random initialization [S1, unofficial].
    b.  **Estimate Gradients:** For each subsampled view $j$:
        i.  Rasterize **all** Gaussians $G$ (both active and non-active) using their respective pre-rendered images $I_j^{pre}$ to get $I_j^{out}$ [S1, unofficial].
        ii. Compute the loss $L_j$ for each Gaussian's contribution or the global loss [S1, unofficial].
        iii. Estimate the gradient norm $\|\nabla_v\|$ for each attribute $v$ of each Gaussian $i$ based on the subsampled views [S1, unofficial].
    c.  **Update Set Membership:** For each Gaussian $i$, determine activeness using the formula:
        $$ \mathbf{1}_{\text{active}}(i) = \bigvee_{v \in \{\bm{\mu}_i, \bm{q}_i, \bm{s}_i, o_i, \bm{h}_i, w_i\}} (\|\nabla_v\| > \epsilon_v) $$
        If $\mathbf{1}_{\text{active}}(i)$ is true, add $i$ to $A$. If false, remove $i$ from $A$ and add it to $\bar{A}$ [S1, unofficial].
    d.  **Lazy Pre-render Update:** Do **not** immediately update all pre-rendered images $I^{pre}$. Instead, mark the pre-rendered images as "stale" for views where the non-active set $\bar{A}$ changed. When a view is sampled for training, if its $I^{pre}$ is stale, re-rasterize the new $\bar{A}$ to update $I^{pre}$ before rendering $G_A$ [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def sparse_oit_training(G, training_views, K=15000, epsilon_v=1e-4, N_sub=30, update_interval=100):
    """
    G: List of Gaussian objects with attributes {mu, q, s, o, h, w}
    training_views: List of view objects with {id, image, camera}
    K: Iteration threshold to start active set method
    epsilon_v: Gradient norm threshold for activeness
    N_sub: Number of views for subsampled active set update
    update_interval: Frequency of active set updates
    """
    # Standard helper definitions
    def sample_view(views): return views[random.randint(0, len(views)-1)]
    def farthest_point_sampling(views, k): return views[:k]  # Simplified; standard FPS implementation omitted
    def render_all(gs, view, exclude_indices): return accumulate(gs, view)
    def render_active(gs, background, view): return accumulate(gs, view, background=background)
    def compute_loss(pred, target): return mse(pred, target)
    def compute_gradients(loss, gs): return backprop(loss, gs)
    def update_parameters(gs, grads): return apply_optimizer(gs, grads)
    
    A = set(range(len(G)))  # Active set: all Gaussians initially
    I_pre = {v.id: zeros_like(v.image) for v in training_views}  # Pre-rendered background for non-active set
    pre_render_stale = {v.id: False for v in training_views}

    for k in range(100000):  # max_iterations defined as a constant
        if k < K:
            # Standard 3DGS optimization for first K iterations
            for _ in range(1):
                view = sample_view(training_views)
                I_out = render_all(G, view, exclude_indices=set())
                L = compute_loss(I_out, view.image)
                gradients = compute_gradients(L, G)
                update_parameters(G, gradients)
            continue

        # 1. Sample a training view
        view = sample_view(training_views)

        # 2. Lazy pre-render update: refresh background if stale
        if pre_render_stale[view.id]:
            I_pre[view.id] = render_all(G, view, exclude_indices=A)
            pre_render_stale[view.id] = False

        # 3. Render active Gaussians on top of pre-rendered background
        G_A = [G[i] for i in A]
        I_out = render_active(G_A, I_pre[view.id], view)

        # 4. Compute loss and update active Gaussians
        L = compute_loss(I_out, view.image)
        gradients = compute_gradients(L, G_A)
        update_parameters(G_A, gradients)

        # 5. Periodic Active Set Update
        if k % update_interval == 0:
            # Subsample views using farthest point sampling
            subsampled_views = farthest_point_sampling(training_views, N_sub)

            # Estimate gradients for all Gaussians using subsampled views
            for sub_view in subsampled_views:
                if pre_render_stale[sub_view.id]:
                    I_pre[sub_view.id] = render_all(G, sub_view, exclude_indices=A)
                    pre_render_stale[sub_view.id] = False

                # Render all Gaussians to estimate loss contribution
                I_all_out = render_all(G, sub_view, exclude_indices=set())
                L_sub = compute_loss(I_all_out, sub_view.image)

                # Compute gradients for all Gaussians
                all_gradients = compute_gradients(L_sub, G)

                # Update activeness based on accumulated/averaged gradients
                for i, g in enumerate(G):
                    grad_norm = max(norm(all_gradients[attr]) for attr in ['mu', 'q', 's', 'o', 'h', 'w'])
                    if grad_norm > epsilon_v:
                        A.add(i)
                    else:
                        A.discard(i)

    return G
```

### Edge Cases and Pitfalls
*   **Pre-render Update Cost:** Directly updating all pre-rendered images after every active set update is prohibitive due to sparsity and poor GPU parallelism [S1, unofficial]. The solution is to delay the update until the pre-rendered image is used for training (lazy update) [S1, unofficial].
*   **Active Set Update Complexity:** Naively updating the active set by re-evaluating gradients of all Gaussians has complexity comparable to a full-variable update, negating acceleration [S1, unofficial]. Subsampling is required to maintain sublinear complexity [S1, unofficial].
*   **Initial Stage:** The active set is almost full in the initial stage of optimization. Therefore, the method is activated only after $K=15,000$ iterations, coinciding with the end of the densification phase in standard 3DGS [S1, unofficial].
*   **Variance:** The method exhibits noticeable variance across different runs, leading to PSNR differences of up to 0.6 dB in some scenes, requiring averaged evaluation values [S1, unofficial].

## Operating characteristics

*   **Time Complexity:** The per-iteration complexity for rendering and gradient update is proportional to the size of the active set $|A|$, rather than the total number of Gaussians $|G|$ [S1, unofficial]. The active set update complexity is $O(N_{sub} \cdot |G|)$, which is sublinear relative to full updates if $N_{sub} \ll |V|$ (number of views) and $|A| \ll |G|$ [S1, unofficial].
*   **Memory Complexity:** Requires storing pre-rendered images for all training views, plus the standard Gaussian parameters [S1, unofficial]. The memory overhead is minimal compared to the savings in computation [S1, unofficial].
*   **Performance:** SparseOIT achieves comparable novel-view rendering quality to state-of-the-art volumetric rendering methods (standard 3DGS) while significantly outperforming existing OIT-based methods in training speed [S1, unofficial]. The acceleration ratio is proportional to the potential sparsity (i.e., the fraction of Gaussians that become inactive) [S1, unofficial].
*   **Strengths:** Removes the depth sorting step inherent in OIT, integrates well with GPU acceleration techniques (e.g., Taming-3DGS), and reduces inter-independence among Gaussian splats [S1, unofficial].
*   **Limitations:** Introduces variance in results due to subsampling. Requires careful tuning of $\epsilon_v$ and the update interval. Not suitable for the initial densification phase (first 15,000 iterations) [S1, unofficial].

## Background

*   **Origin:** The method was proposed in the paper "SparseOIT: Improving Order-Independent Transparency 3DGS via Active Set Method" [S1, unofficial].
*   **History:** It builds upon the Order-Independent Transparency (OIT) formulation for 3D Gaussian Splatting, which avoids depth sorting by accumulating contributions atomically [S1, unofficial]. The active set method is a classical optimization technique adapted here to exploit the sparsity of Gaussian activeness [S1, unofficial].
*   **Usage:** Used in 3D Gaussian Splatting reconstruction pipelines to accelerate training, particularly for large-scale scenes where the number of Gaussians is very large [S1, unofficial].

## Sources

[S1] SparseOIT: Improving Order-Independent Transparency 3DGS via Active Set Method, https://doi.org/10.48550/arXiv.2605.13855, fetched 2026-10-29 (unofficial)

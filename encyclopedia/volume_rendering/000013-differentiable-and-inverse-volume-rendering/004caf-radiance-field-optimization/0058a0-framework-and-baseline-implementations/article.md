# Framework and Baseline Implementations
## Overview
This family catalogs computational structures, optimization loops, and hyperparameter configurations for training differentiable volume rendering models [G]. It encompasses specific frameworks like DressiAD for GPU-direct optimization, protocols for decomposed Gaussian splatting, and baseline training schedules such as 4DGS [S1]. It is distinguished from sibling articles by focusing on implementation mechanics (data structures, graph construction, loop control) rather than mathematical loss definitions or convergence heuristics [G].
## Shared principles
All implementations in this family follow a define-and-run differentiable rendering paradigm [G]. The core mechanism involves three phases:
1. **Graph Construction:** A computational graph is built where scene parameters (e.g., vertex positions, Gaussian means, opacities) are marked as leaf variables requiring gradients via a `requires_grad` flag [G].
2. **Forward Pass:** The renderer executes the differentiable rasterization or ray-marching function $f$ to produce rendered images $I_{\text{rendered}}$ from the current parameters $\pi$ and scene $S$ [G].
3. **Backward Pass & Update:** A loss function $L$ (typically L1 or MSE) is computed between $I_{\text{rendered}}$ and target images $I_{\text{target}}$ [G]. Gradients $\nabla_\pi L$ are propagated back through the graph, and an optimizer $O$ updates $\pi$ [G].
Key shared terms:
* **Variable:** A data structure holding tensor data and metadata (`requires_grad`, `dirty`) [G].
* **Dirty Flag:** A boolean indicating if input data has changed, triggering graph rebuilds [G].
* **Optimizer:** The algorithm (e.g., SGD, Adam) applying gradient updates [G].
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Setup Phase
renderer = load_scene("initial_scene.gltf", "target_img.png")
K, r = 2, 0.01
sigma, delta, lr = r / 7.0, r, 0.01

# Build computational graph
rendered_img = build_graph(
    vtx_pos, vtx_uv, faces, model_mat, view_mat, prj_mat,
    env_img, albedo, metallic, roughness, normal, background,
    K, r, sigma, delta
)

# Compute L1 Loss
loss = mean(abs(target_img - rendered_img))

# Configure optimizer
optimizer = SGD(lr=lr)
renderer.set_requires_grad(["vtx_pos", "normal"])

# Optimization Loop
graph_static_cnt = 0
# FAST_REBUILD_COUNT and FULL_REBUILD_COUNT values are not given in the sources.
FAST_REBUILD_COUNT = 10  # Placeholder value
FULL_REBUILD_COUNT = 100 # Placeholder value
INIT_STATUS = {"BACKWARD": 0, "STAGE": 1, "SUBSTAGE": 2, "FINISHED": 3}
init_status = INIT_STATUS["BACKWARD"]

for iteration in range(1000):
    # Check dirty flags
    if any(v.dirty for v in input_vars):
        graph_static_cnt = 0

    # Check rebuild conditions
    if graph_static_cnt == FAST_REBUILD_COUNT:
        init_status = INIT_STATUS["STAGE"]
    elif graph_static_cnt == FULL_REBUILD_COUNT:
        init_status = INIT_STATUS["SUBSTAGE"]

    # Execute step
    exec_step()

    # Submit Vulkan commands
    submit_vulkan_commands()

    # Mark clean
    for v in input_vars:
        v.set_dirty_recursively(False)

    graph_static_cnt += 1
    init_status = INIT_STATUS["FINISHED"]

# Save results
renderer.save_scene("optimized_scene.gltf")
```
## Subtopics

### [DressiAD Optimization Loop](10728-dressiad-optimization-loop.md)
A define-and-run loop integrating Vulkan command submission. It uses a `Variable` structure with `dirty` flags to manage graph rebuilds (`FAST_REBUILD_COUNT`, `FULL_REBUILD_COUNT`) and supports reactive shader packing. Choose when GPU-direct optimization of geometry/materials is required [G].

### [Training & Optimization Protocol](12939-training-optimization-protocol.md)
A protocol for decomposed Gaussian splatting optimizing static geometry and distractor Gaussians. It introduces distinct learning rates for distractor parameters (quaternions, scales, RGB) and specific densification/pruning schedules. Choose when modeling unmodeled background elements via distractors is necessary [G].

### 4DGS Baseline Implementation
A specific training schedule for 4D Gaussian Splatting. It optimizes the first frame for 3,000 iterations, then the full multi-view sequence for 14,000 iterations [S1].

## Background
The family aggregates implementations from recent literature, including the DressiAD framework for GPU-direct optimization [G], the Training & Optimization Protocol for decomposed Gaussian splatting [G], and baseline schedules like 4DGS [S1].
## Sources
[S1] Learning Efficient Fuse-and-Refine for Feed-Forward 3D Gaussian Splatting, https://arxiv.org/abs/2503.14698v2, fetched 2026-10-27

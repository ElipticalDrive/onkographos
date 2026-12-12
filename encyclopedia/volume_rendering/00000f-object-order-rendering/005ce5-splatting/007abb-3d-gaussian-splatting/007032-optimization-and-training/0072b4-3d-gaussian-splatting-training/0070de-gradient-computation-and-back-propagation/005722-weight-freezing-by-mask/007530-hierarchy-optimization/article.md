# Hierarchy Optimization

Also called: Hierarchical 3DGS Optimization, Hierarchical Optimization, Tree-based Optimization

## Overview
Hierarchy optimization improves visual quality by treating intermediate nodes of the 3D Gaussian hierarchy as optimizable primitives and propagating gradients through them [S2]. Unlike standard 3D Gaussian Splatting which only optimizes leaf nodes, this method optimizes intermediate nodes while freezing leaf nodes to prevent quality degradation from interpolation [S1, S2]. It distinguishes itself by explicitly managing gradient flow through interpolation weights and handling opacity clamping artifacts that arise from hierarchical alpha-blending [S1, S2].

## How it works
**Inputs and Outputs**
*   **Input:** A pre-constructed 3D Gaussian hierarchy (tree structure with leaf and intermediate nodes), a set of training views, and a target granularity range $[\tau_{min}, \tau_{max})$ [S2].
*   **Output:** Optimized attributes (position, scale, rotation, color, opacity) for intermediate nodes, while leaf node attributes remain frozen [S1, S2].

**Data Structures**
The hierarchy is a tree where each node $n$ represents a 3D Gaussian primitive [S2].
*   **Leaf Nodes:** Generated from initial 3D Gaussian Splatting optimization; their attributes are frozen during this phase [S2].
*   **Intermediate Nodes:** Aggregated geometric primitives; their attributes are optimized [S2].
*   **Granularity $\tau_\epsilon$:** A scalar defining the target level of detail, sampled from a canonical random variable $\xi \in [0, 1)$ [S2].

**Numbered Steps**
1.  **Load Hierarchy:** Initialize the hierarchy structure [S2].
2.  **Sample Granularity:** Randomly select a target granularity $\tau_\epsilon$ from the range $[\tau_{min}, \tau_{max})$ using a canonical random variable $\xi \in [0, 1)$ [S2]:
    $$ \tau_\epsilon = \tau_{max} \tau_{min}^{\frac{1-\xi}{\xi}} $$
3.  **Select View and Cut:** Randomly select one training view; the target range and the selected training view define the corresponding cuts [S2].
4.  **Cut Selection and Interpolation:** Perform cut selection and interpolation as defined in Sec 4.2 for the selected granularity [S2].
5.  **Freeze Leaves:** Apply the `stop_gradient` operator to all Gaussians corresponding to leaf nodes in the selected cut to prevent leaf attributes from changing and avoid quality degradation due to interpolation from higher LOD levels [S1, S2].
6.  **Gradient Propagation:** Propagate gradients through the interpolation weights and the opacity expression $\alpha'$ (Eq. 12) to optimize intermediate nodes simultaneously [S2].
    *   Use automatic differentiation (e.g., PyTorch) for most gradients [S1].
    *   Manually derive gradients for Eq. 12 (opacity blending) [S1].
7.  **Handle Opacity Clamping:** Account for internal clamping of alpha-blending values to 0.99; zero a Gaussian's opacity gradients whenever this clamping occurs to ensure robustness [S1].
8.  **Anti-Aliasing:** Use the EWA filtering solution (Yu et al. [2023]) for correct anti-aliasing, as hierarchies operate at different scales [S2].
9.  **Post-Optimization Activation:** After optimization, apply an absolute value activation function for opacity because intermediate nodes generate alpha values $> 1$, making the original exponential activation inapplicable [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def optimize_hierarchy(hierarchy, training_views, tau_min, tau_max, num_steps):
    # Intermediate nodes require gradients; leaves are frozen [S1, S2]
    params = [node.attributes for node in hierarchy.intermediate_nodes]
    optimizer = torch.optim.Adam(params, lr=1e-3)

    for step in range(num_steps):
        # 1. Sample target granularity using canonical random variable xi in [0, 1) [S2]
        xi = torch.rand(1).item()
        tau_epsilon = tau_max * (tau_min ** ((1 - xi) / xi))

        # 2. Randomly select one training view [S2]
        view_idx = torch.randint(0, len(training_views), (1,)).item()
        view = training_views[view_idx]

        # 3. Determine cut and interpolation weights based on view and tau_epsilon [S2]
        # Cut selection and interpolation follow Sec 4.2 of the source [S2]
        cut_nodes, weights = select_cut_and_weights(hierarchy, view, tau_epsilon)

        # 4. Prepare attributes: freeze leaves, enable grads for intermediates [S1]
        optimized_attrs = {}
        for node in hierarchy.all_nodes:
            if node.is_leaf:
                optimized_attrs[node.id] = node.attributes.detach().requires_grad_(False)
            else:
                optimized_attrs[node.id] = node.attributes.clone().requires_grad_(True)

        # 5. Forward pass: render with hierarchy, EWA filtering, and interpolation [S2]
        rendered_image, clamped_mask = render_hierarchy(optimized_attrs, cut_nodes, weights, view)

        # 6. Compute loss against target image [G]
        target_image = get_target_image(view)
        loss = compute_loss(rendered_image, target_image)

        # 7. Backward pass
        # Gradients for Eq. 12 (opacity blending) are derived manually [S1]
        loss.backward()

        # 8. Handle opacity clamping: zero gradients where alpha-blending clamped to 0.99 [S1]
        for node in hierarchy.intermediate_nodes:
            if clamped_mask[node.id]:
                node.attributes.grad['opacity'] = torch.zeros_like(node.attributes.grad['opacity'])

        optimizer.step()
        optimizer.zero_grad()

    # 9. Post-optimization activation: absolute value for opacity [S1]
    for node in hierarchy.intermediate_nodes:
        node.attributes['opacity'] = torch.abs(node.attributes['opacity'])

def select_cut_and_weights(hierarchy, view, tau_epsilon):
    # Determines active nodes and interpolation weights based on granularity and view [S2]
    # Implementation follows Sec 4.2 of the source [S2]
    return [], {}

def render_hierarchy(attributes, cut_nodes, weights, view):
    # Projects Gaussians, applies EWA filtering [S2], blends contributions
    # Returns rendered image and a boolean mask tracking where alpha-blending clamped to 0.99
    return torch.zeros(3, 256, 256), torch.zeros(len(attributes), dtype=torch.bool)

def get_target_image(view):
    return torch.zeros(3, 256, 256)

def compute_loss(rendered, target):
    return torch.nn.functional.l1_loss(rendered, target)
```

**Parameters**
*   $\tau_{min}, \tau_{max}$: Target granularity range. Not given in the sources.
*   $\xi$: Canonical random variable in $[0, 1)$.

**Edge Cases and Pitfalls**
*   **Leaf Degradation:** Optimizing higher LOD levels can degrade leaf quality due to interpolation. Mitigated by freezing leaf nodes [S2].
*   **Opacity > 1:** Intermediate nodes may generate alpha values $> 1$, making the original exponential activation inapplicable. Use absolute value activation post-optimization [S1].
*   **Clamping Artifacts:** Alpha-blending values are internally clamped to 0.99. Gradients must be zeroed when this occurs to prevent instability [S1].
*   **Anti-Aliasing:** Hierarchies operate at different scales; standard 3D Gaussian Splatting rasterization does not handle anti-aliasing properly. Use EWA filtering [S2].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. Optimization is performed per training view and granularity sample [S2].
*   **Memory Complexity:** Adds overhead for storing intermediate node attributes. Sparsification is used to compact the hierarchy and avoid redundant parent-child settings [S2].
*   **Strengths:** Improves visual quality for large scenes by refining intermediate representations. Allows for aggressive LOD strategies while maintaining detail [S2].
*   **Limitations:** Increased complexity in gradient computation (manual derivation for Eq. 12). Risk of leaf degradation if not properly frozen [S2].
*   **When to use:** Large-scale scenes where standard 3D Gaussian Splatting is insufficient or memory-constrained. When real-time rendering of very large datasets is required [S1, S2].
*   **When not to use:** Not given in the sources.

## Background
*   **Origin:** Introduced in "A Hierarchical 3D Gaussian Representation for Real-Time Rendering of Very Large Datasets" [S1].
*   **Development:** Builds on 3D Gaussian Splatting [Parent] and addresses its limitations in large-scale rendering by introducing a hierarchical structure [S1, S2].
*   **Usage:** Applied to large outdoor scenes (SmallCity, BigCity, Campus, Wayve) captured with multi-camera rigs [S1].

## Sources
[S1] A Hierarchical 3D Gaussian Representation for Real-Time Rendering of Very Large Datasets, https://inria.hal.science/hal-04568786v1, fetched 2026-10-27
[S2] A Hierarchical 3D Gaussian Representation for Real-Time Rendering of Very Large Datasets, https://www.youtube.com/watch?v=p-mb2TzVJZk, fetched 2026-10-31

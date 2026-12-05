# Multi-scale Joint Training Parameters

Also called: Multi-scale joint training loss weights

## Overview
Multi-scale joint training parameters define the weighting scheme for combining losses across different spatial resolutions or training stages in radiance field optimization [S1, S2]. The method combines fidelity and uncertainty metrics across a hierarchy of network depths or image pyramids [S1, S2].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Per-stage rendered images, per-stage uncertainty outputs, and hyperparameters $\beta_1, \beta_2$ [S1].
*   **Outputs:** A scalar total loss value $\mathcal{L}$ for the current training iteration [S1].

**Data Structures:**
*   **Loss Components:** For each stage $i$ (where $i \in \{1, \dots, D\}$), the method tracks:
    *   $\mathcal{L}_{MSE}^i$: The Mean Squared Error between the rendered image and the ground truth image at stage $i$ [S1].
    *   $\mathcal{L}_{unct}^i$: The uncertainty loss at stage $i$ [S1].
*   **Parameters:**
    *   $D$: The current number of stages or network growth levels [S1].
    *   $\beta_1$: Weight for the MSE loss [S1].
    *   $\beta_2$: Weight for the uncertainty loss [S1].

**Steps:**
1. Initialize the total loss $\mathcal{L} \leftarrow 0$ [S1].
2. Iterate through each stage $i$ from $1$ to $D$:
   a. Compute $\mathcal{L}_{MSE}^i$ for the rendered output of stage $i$ [S1].
   b. Compute $\mathcal{L}_{unct}^i$ for the uncertainty output of stage $i$ [S1].
   c. Accumulate the weighted loss: $\mathcal{L} \leftarrow \mathcal{L} + \beta_1 \mathcal{L}_{MSE}^i + \beta_2 \mathcal{L}_{unct}^i$ [S1].
3. Return $\mathcal{L}$ [S1].

**Formulas:**
The total loss is defined as [S1]:
$$
\mathcal{L} = \sum_{i=1}^D \left( \beta_1 \mathcal{L}_{MSE}^i + \beta_2 \mathcal{L}_{unct}^i \right)
$$
Where:
*   $D$ is the current number of stages (also $D-1$ times the network growth count) [S1].
*   $\mathcal{L}_{MSE}^i$ is the MSE loss of the output image of layer $i$ [S1].
*   $\mathcal{L}_{unct}^i$ is the uncertainty loss of the output image of layer $i$ [S1].
*   $\beta_1$ and $\beta_2$ are the joint training weights [S1].

**Parameters:**
*   $\beta_1 = 1.0$ [S1].
*   $\beta_2 = 0.1$ [S1].
*   The exact mathematical formulation of $\mathcal{L}_{unct}$ is Not given in the sources [S1].

**Edge Cases and Pitfalls:**
*   **Stage Count:** The number of stages $D$ is dynamic in Recursive-NeRF, growing as the network densifies, so the loss summation must adapt to the current $D$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_multi_scale_joint_loss(rendered_images, ground_truth_images, uncertainty_outputs, beta1=1.0, beta2=0.1):
    """
    Computes the multi-scale joint training loss across D stages.
    
    Args:
        rendered_images: List of rendered image tensors for stages 1..D.
        ground_truth_images: List of ground truth image tensors for stages 1..D.
        uncertainty_outputs: List of uncertainty output tensors for stages 1..D.
        beta1: Weight for MSE loss.
        beta2: Weight for uncertainty loss.
        
    Returns:
        Total scalar loss.
    """
    total_loss = 0.0
    num_stages = len(rendered_images)
    
    for i in range(num_stages):
        r = rendered_images[i]
        g = ground_truth_images[i]
        u = uncertainty_outputs[i]
        
        # Compute MSE loss for stage i
        mse_loss_i = sum((r_val - g_val) ** 2 for r_val, g_val in zip(r, g)) / len(r)
        
        # Compute uncertainty loss for stage i
        # [Comment] The exact formula for uncertainty loss is not specified in the sources [S1].
        unct_loss_i = 0.0
        
        # Accumulate weighted loss
        total_loss += beta1 * mse_loss_i + beta2 * unct_loss_i
        
    return total_loss
```

## Subtopics

### Cross-intrinsic Guidance
A coarse-to-fine training scheme that uses different camera intrinsic parameters to construct an image pyramid, enhancing multi-scale feature learning [S2]. It sets itself apart by reconfiguring the intrinsic matrix $K$ for each layer of the pyramid rather than just downsampling the image [S2]. Choose this when multi-view consistency is critical and the scene requires stable gradient-based optimization across scales [S2].
*   **Definition:** Constructs a 4-layer image pyramid with downsampling factors $S = \{2^{k-1} \mid k = 4, 3, 2, 1\}$ by reconfiguring the focal length $f$ and principal point $c$ in the intrinsic matrix $K$ [S2].
*   **Steps:**
    1. Construct the pyramid with downsampling factors $S = \{1, 2, 4, 8\}$ [S2].
    2. For each layer $s \in S$, reconfigure the intrinsic matrix $K'_s$ as:
       $$K'_s = \begin{bmatrix} f/s & 0 & c_x/s \\ 0 & f/s & c_y/s \\ 0 & 0 & 1 \end{bmatrix}$$ [S2]
    3. Assign matched multi-view settings $M_s = \{M_4, M_3, M_2, M_1\}$ to each layer, where larger downsampling factors use more views for stronger constraints [S2].
    4. Run only a few thousand iterations per stage for the first three coarse stages ($s=8, 4, 2$) [S2].
    5. Start fine training ($s=1$) to refine details [S2].
*   **Parameters:** $S$: Set of downsampling factors $\{1, 2, 4, 8\}$. The largest factor $s=8$ is empirically sufficient [S2].
*   **Pitfalls:** Excessively large downsampling factors lead to blurry ground truth, decreasing fidelity and increasing refinement difficulty [S2].

## Operating characteristics
Not given in the sources.

## Background
The concept of multi-scale joint training parameters originates from Recursive-NeRF, which introduced a dynamically growing NeRF architecture [S1]. The specific weights $\beta_1=1.0$ and $\beta_2=0.1$ are defined in that work [S1]. The related cross-intrinsic guidance scheme was proposed in MVGS (Multi-view-regulated Gaussian Splatting) to address multi-view consistency issues in 3D Gaussian Splatting by leveraging image pyramids and intrinsic parameter adjustments [S2].

## Sources
[S1] Recursive-NeRF: An Efficient and Dynamically Growing NeRF, https://doi.org/10.1109/tvcg.2022.3204608, fetched 2026-10-26
[S2] MVGS: Multi-view-regulated Gaussian Splatting for Novel View Synthesis, https://doi.org/10.48550/arXiv.2410.02103, fetched 2026-11-03

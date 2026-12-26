# VRP-UDF Training & Rendering Setup

Also called: UDF-Gaussian Joint Training, Volume Rendering Prior Network

## Overview
VRP-UDF is a neural network-based volume rendering prior used to learn unsigned distance functions (UDFs) and guide Gaussian Splatting optimization by providing dense queries around the UDF zero-level set [S1]. It addresses inaccurate surface reconstruction and depth estimation in Gaussian splatting by integrating UDF queries into the rendering pipeline [S1]. Unlike sibling methods that rely solely on explicit Gaussian parameters or standard signed distance functions, VRP-UDF leverages the non-differentiability of UDFs at the surface to avoid normal ambiguity, using a joint training schedule where the UDF prior is introduced mid-training to refine Gaussian positions and densities [S1].

## How it works
The method employs a joint optimization framework where a 3D Gaussian Splatting renderer is augmented with a set of Multi-Layer Perceptrons (MLPs) that predict UDF values and colors [S1]. The training is divided into distinct phases to stabilize convergence [S1].

### Inputs and Outputs
*   **Inputs:** Multi-view RGB images, camera poses, and ground truth depth maps [S1].
*   **Outputs:** Optimized 3D Gaussian parameters (position, covariance, opacity, color) and the trained UDF/Color MLPs [S1].

### Data Structures
The core data structures are the MLPs defining the volume rendering prior [S1]. Each MLP consists of layers with 256 hidden units [S1].
1.  **$f_{w1}$ (Weight Network 1):** 3 layers [S1].
2.  **$f_{w2}$ (Weight Network 2):** 6 layers, includes skip connections [S1].
3.  **$f_u$ (UDF Network):** 8 layers, includes skip connections [S1].
4.  **$f_c$ (Color Network):** 2 layers [S1].

### Numbered Steps
1.  **Initialize Gaussian Splatting:** Begin standard 3D Gaussian Splatting optimization [S1].
2.  **Pre-UDF Training Phase (Iterations 0–9,000):** Train the Gaussian Splatting model for 9,000 iterations without the UDF prior [S1].
3.  **UDF Initialization (Iteration 9,000):** Introduce the UDF networks ($f_u$ and $f_c$) and the weight networks ($f_{w1}, f_{w2}$) [S1].
4.  **Joint Optimization Phase (Iterations 9,000–30,000):**
    *   **Ray Casting:** For each pixel, cast a ray [S1].
    *   **Hierarchical Sampling:** Sample points along the ray [S1]. The method uses random hierarchical sampling [S1].
    *   **UDF Query:** For each sample point $x$, query the UDF network $f_u(x)$ to obtain the unsigned distance $d$ [S1].
    *   **Activation:** Apply the Softplus activation function to the output of $f_u$ to enforce non-negative outputs ($d \ge 0$) [S1].
    *   **Color Prediction:** Query the color network $f_c$ [S1]. **Crucially**, do not include normal vectors in the input to $f_c$ [S1]. Normals are ambiguous at the zero-level set because UDFs are non-differentiable there [S1].
    *   **Rendering:** Compute the rendered color and depth using the Gaussian splatting accumulation and the UDF-derived densities/weights [S1].
    *   **Loss Computation:** Calculate losses against ground truth RGB and depth images [S1]. Metrics include Depth L1 distance, Mask Cross-Entropy, Mask L1, and "Peak Diff-L1" (discrepancy between the sampled point with maximum rendering weight and the true surface) [S1].
    *   **Backpropagation:** Update both the Gaussian parameters and the MLP weights [S1].
5.  **Refinement Phase (Final 10,000 iterations):**
    *   Continue joint optimization [S1].
    *   **Ray Batch Size:** Cast rays with a batch size of 2,048 [S1].
    *   **Sampling Density:** Sample 64 points along each ray [S1].
    *   **Total Iterations:** The entire process runs for 30,000 iterations [S1].

### Formulas and Parameters
*   **UDF Output Constraint:**
    $$ d = \text{Softplus}(f_u(x)) $$
    Where $f_u$ is the 8-layer MLP with skip connections [S1]. Softplus ensures $d \ge 0$ [S1].
*   **Color Input:**
    $$ c = f_c(x) $$
    Where the input explicitly excludes normal vectors $\mathbf{n}$ due to UDF non-differentiability at $d=0$ [S1].
*   **Parameters:**
    *   Hidden units: 256 for all MLPs [S1].
    *   Learning Rate: Follows previous works [1, 24] (exact values not specified in the source text) [S1].
    *   Convergence Parameters: The source notes that excessively large convergence parameters (e.g., NeuralUDF's flip factor) can cause premature flipping before the true surface, leading to depth errors [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.optim as optim

class MLP(nn.Module):
    def __init__(self, num_layers, hidden_dim, use_skip=False):
        super().__init__()
        self.linears = nn.ModuleList([nn.Linear(hidden_dim if i > 0 else 3, hidden_dim) for i in range(num_layers)])
        self.use_skip = use_skip
    def forward(self, x):
        h = x
        for i, lin in enumerate(self.linears):
            h = lin(h)
            if i < len(self.linears) - 1:
                h = torch.relu(h)
                if self.use_skip and i >= 2:
                    h = h + x
        return h

def train_vrp_udf_gaussian_splatting(images, poses, gt_depths, total_iters=30000, udf_start_iter=9000):
    # Standard 3D Gaussian Splatting initialization [G]
    gaussians = initialize_gaussians()

    # VRP-UDF MLPs: fw1(3), fw2(6, skip), fu(8, skip), fc(2), all 256 hidden units [S1]
    fw1 = MLP(num_layers=3, hidden_dim=256)
    fw2 = MLP(num_layers=6, hidden_dim=256, use_skip=True)
    fu = MLP(num_layers=8, hidden_dim=256, use_skip=True)
    fc = MLP(num_layers=2, hidden_dim=256)

    opt_gaussians = optim.Adam(gaussians.parameters())
    opt_mlp = optim.Adam(list(fw1.parameters()) + list(fw2.parameters()) + list(fu.parameters()) + list(fc.parameters()))

    for iteration in range(total_iters):
        if iteration < udf_start_iter:
            # Standard GS training phase [S1]
            render_rgb, render_depth = render_gaussians(gaussians, images, poses)
            loss = compute_loss(render_rgb, render_depth, images, gt_depths)
            opt_gaussians.zero_grad()
            loss.backward()
            opt_gaussians.step()
            continue

        # Joint optimization phase [S1]
        # Refinement phase uses batch size 2048 and 64 samples per ray [S1]
        rays = cast_rays(images, poses, batch_size=2048)
        num_samples = 64

        total_loss = 0.0
        for ray in rays:
            # Random hierarchical sampling [S1]
            sample_points = hierarchical_sample(ray, num_samples=num_samples)

            udf_outputs = []
            for x in sample_points:
                d_raw = fu(x)
                d = torch.nn.functional.softplus(d_raw) # Enforce non-negative [S1]
                udf_outputs.append(d)

            color_outputs = []
            for x in sample_points:
                # Normals excluded from fc input due to UDF non-differentiability at zero-level set [S1]
                c = fc(x)
                color_outputs.append(c)

            rgb, depth = render_with_vrp(gaussians, ray, udf_outputs, color_outputs)
            loss = compute_vrp_loss(rgb, depth, ray.target_rgb, ray.target_depth) # Depth L1, Mask CE, Mask L1, Peak Diff-L1 [S1]
            total_loss += loss

        total_loss /= len(rays)
        opt_gaussians.zero_grad()
        opt_mlp.zero_grad()
        total_loss.backward()
        opt_gaussians.step()
        opt_mlp.step()

    return gaussians, fu, fc
```

### Edge Cases and Pitfalls
*   **Normal Ambiguity:** Normals must be excluded from the color network input [S1]. UDFs are non-differentiable at the zero-level set, making normals undefined or ambiguous there [S1].
*   **Sampling Inaccuracies:** Random hierarchical sampling and the ill-defined nature of UDF fields near surfaces can cause rendering inaccuracies [S1]. This is a common issue in volume rendering frameworks, leading to depth errors even with unbiased mappings [S1].
*   **Flip Factor Tuning:** Excessively large convergence parameters (such as the flip factor in NeuralUDF) can cause the UDF to flip into an SDF before reaching the true surface, resulting in significant depth rendering errors [S1].

## Operating characteristics
*   **Time Complexity:** The method adds significant overhead due to the forward passes of four MLPs ($f_{w1}, f_{w2}, f_u, f_c$) for every sample point along every ray. The refinement phase uses a fixed batch size of 2,048 rays and 64 samples per ray [S1].
*   **Memory Complexity:** Requires storing the parameters of the four MLPs (each with 256 hidden units) in addition to the Gaussian attributes. Exact parameter count not given in the sources.
*   **Performance:** The method achieves best accuracy for UDFs and SDFs on ShapeNet and real scans (e.g., thin structures like eggshells) compared to NeUDF and VRPrior [S1].
*   **Strengths:** Handles thin structures better than standard SDF-based methods; provides unbiased learning when trained with ground truth UDFs [S1].
*   **Limitations:** Inaccuracies near surfaces persist due to sampling and UDF definition issues; requires careful tuning of convergence parameters to avoid premature flipping [S1].

## Background
VRP-UDF originates from the paper "VRP-UDF: Toward Unbiased Learning of Unsigned Distance Functions From Multi-View Images With Volume Rendering Priors" [S1]. It extends the concept of Volume Rendering Priors (VRP) by specifically utilizing Unsigned Distance Functions to guide Gaussian Splatting [S1]. The method addresses limitations in previous UDF-based methods (like NeUDF) which struggle with thin surfaces and discontinuous reconstructions [S1]. It builds on the principles of differentiable rendering and neural implicit fields, adapting them for the explicit 3D Gaussian representation [G].

## Sources
[S1] VRP-UDF: Toward Unbiased Learning of Unsigned Distance Functions From Multi-View Images With Volume Rendering Priors., https://doi.org/10.1109/tpami.2026.3653901, fetched 2026-10-27

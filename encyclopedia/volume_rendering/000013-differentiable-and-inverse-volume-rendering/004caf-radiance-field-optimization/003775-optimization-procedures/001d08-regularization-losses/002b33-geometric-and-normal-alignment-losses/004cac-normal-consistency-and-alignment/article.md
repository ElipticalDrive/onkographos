# Normal Consistency and Alignment
## Overview
This family enforces geometric plausibility in differentiable volume rendering by constraining predicted surface normals against ray directions, ground truth data, or density gradients [G]. It solves the ambiguity of implicit surfaces in radiance fields, particularly in sparse-view or ill-posed reconstruction scenarios, by stabilizing optimization and improving surface quality [G]. Unlike sibling methods like [Curvature Loss](2911-curvature-loss.md) and [Material Smoothness Loss](7299-material-smoothness-loss.md), these losses specifically target the orientation and consistency of the normal field [G].

## Shared principles
See [Geometric and Normal Alignment Losses](4970-geometric-and-normal-alignment-losses.md) for shared family principles.

## Subtopics

### [Normal Ray Alignment Loss](4202-normal-ray-alignment-loss.md)
Normal Ray Alignment Loss is a geometric regularization term used in differentiable volume rendering to enforce consistency between predicted surface normals and camera ray directions [4202-normal-ray-alignment-loss.md]. It encourages normals to align (point away from the camera) or anti-align (point toward the camera) with the viewing ray [4202-normal-ray-alignment-loss.md]. Unlike [Predicted Normal Loss](7713-predicted-normal-loss.md), which typically enforces smoothness or consistency with ground-truth normals, this method specifically targets the geometric relationship between the normal field and the ray direction [4202-normal-ray-alignment-loss.md]. Choose when multi-view consistency is insufficient to resolve front-back ambiguity.

**Inputs and Outputs**
- **Inputs**: $\mathbf{n}_p$ (predicted normal, normalized), $\mathbf{d}$ (ray direction, normalized), $w$ (weight), `prefer_same_direction` (boolean).
- **Output**: Scalar loss $L$.

**Formula**
$$
L = w \cdot (1 - s \cdot (\mathbf{n}_p \cdot \mathbf{d}))
$$
where $s = 1$ if `prefer_same_direction` is True, else $s = -1$.

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def normal_ray_alignment_loss(n_p, d, prefer_same_direction=True, weight=1.0):
    """Compute Normal Ray Alignment Loss."""
    eps = 1e-8
    n_p_norm = (n_p[0]**2 + n_p[1]**2 + n_p[2]**2)**0.5
    d_norm = (d[0]**2 + d[1]**2 + d[2]**2)**0.5
    n_p = [x / (n_p_norm + eps) for x in n_p]
    d = [x / (d_norm + eps) for x in d]
    
    dot_product = n_p[0]*d[0] + n_p[1]*d[1] + n_p[2]*d[2]
    s = 1.0 if prefer_same_direction else -1.0
    loss = weight * (1.0 - s * dot_product)
    return loss
```

### [Normal Ground Truth Alignment Loss](4232-normal-ground-truth-alignment-loss.md)
The Normal Ground Truth Alignment Loss is a regularization term in differentiable inverse rendering that supervises predicted surface normals against available ground truth normals by minimizing their angular deviation [4232-normal-ground-truth-alignment-loss.md]. It differs from sibling methods like [Normal Ray Alignment Loss](4202-normal-ray-alignment-loss.md) and [Predicted Normal Loss](7713-predicted-normal-loss.md) by directly comparing network outputs to explicit geometric targets rather than enforcing internal consistency or ray alignment [4232-normal-ground-truth-alignment-loss.md]. Choose when ground truth normal annotations are available.

**Inputs and Outputs**
- **Inputs**: $\mathbf{n}_p$ (predicted normal), $\mathbf{n}_{gt}$ (ground truth normal), $w$ (weight).
- **Output**: Scalar loss $L$.

**Formula**
$$
L = w \cdot \left\| \cos^{-1} \left( \frac{\mathbf{n}_p}{\|\mathbf{n}_p\|} \cdot \mathbf{n}_{gt} \right) \right\|_1
$$

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def normal_ground_truth_alignment_loss(predicted_normals, ground_truth_normals, weight=1.0):
    """Compute Normal Ground Truth Alignment Loss."""
    eps = 1e-8
    loss_sum = 0.0
    count = 0
    for pred, gt in zip(predicted_normals, ground_truth_normals):
        norm = math.sqrt(sum(x**2 for x in pred)) + eps
        pred_norm = [x / norm for x in pred]
        dot = sum(p * g for p, g in zip(pred_norm, gt))
        dot = max(-1.0 + eps, min(1.0 - eps, dot))
        loss_sum += math.acos(dot)
        count += 1
    mean_loss = loss_sum / count if count > 0 else 0.0
    return weight * mean_loss
```

### [Predicted Normal Loss](7713-predicted-normal-loss.md)
Predicted Normal Loss is a regularization term used in differentiable volume rendering and inverse rendering to enforce geometric consistency between surface normals predicted by a neural network and normals rendered from the volume field [7713-predicted-normal-loss.md]. It addresses the problem of geometric inconsistency where explicit normal predictions may diverge from the implicit geometry defined by the density or signed distance function (SDF) field [7713-predicted-normal-loss.md]. It sets itself apart from [Normal Ray Alignment Loss](4202-normal-ray-alignment-loss.md) by comparing two neural predictions (predicted vs. rendered) rather than aligning with ray directions, and from [Normal Ground Truth Alignment Loss](4232-normal-ground-truth-alignment-loss.md) by not requiring external ground-truth normal annotations [7713-predicted-normal-loss.md]. Choose when no ground truth normals are available but implicit-explicit consistency is required.

**Inputs and Outputs**
- **Inputs**: $\mathbf{n}_{pred}$ (predicted normals), $\mathbf{n}_{render}$ (rendered normals), $\lambda_{pred}$ (weight).
- **Output**: Scalar loss $L_{pred}$.

**Formula**
$$
L_{pred} = \lambda_{pred} \cdot \frac{1}{N} \sum_{i=1}^{N} (1 - \mathbf{n}_{pred, i} \cdot \mathbf{n}_{render, i})
$$

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def predicted_normal_loss(n_pred, n_render, lambda_pred):
    """Compute Predicted Normal Loss."""
    eps = 1e-8
    loss_sum = 0.0
    count = 0
    for pred, render in zip(n_pred, n_render):
        dot = sum(p * r for p, r in zip(pred, render))
        dot = max(-1.0, min(1.0, dot))
        loss_sum += (1.0 - dot)
        count += 1
    mean_loss = loss_sum / count if count > 0 else 0.0
    return lambda_pred * mean_loss
```

### [Normal Alignment Regularization](14624-normal-alignment-regularization.md)
Normal Alignment Regularization is a geometric regularization technique used in differentiable volume rendering and 3D Gaussian Splatting to align the learned scene representation with the underlying physical surface [14624-normal-alignment-regularization.md]. It solves the problem of misaligned Gaussians or density fields by penalizing deviations between rendered normals and external geometric constraints, such as planar surfaces, depth-derived normals, or prior normal maps [14624-normal-alignment-regularization.md]. It sets itself apart from sibling methods by focusing on general surface alignment via external constraints rather than specific alignment to ray directions [4202-normal-ray-alignment-loss.md] or ground-truth normal labels [4232-normal-ground-truth-alignment-loss.md]. Choose when external geometric priors are available.

## Background
Originating from the need to stabilize differentiable rendering and 3D Gaussian Splatting optimization, these losses address the "floaters" and ambiguous geometry issues inherent in sparse-view reconstruction [G]. The specific formulations for ray alignment, ground truth alignment, and predicted normal consistency are detailed in the respective child articles [G].

## Sources

# Backward Draw Fragment Shader

Also called: BackwardDraw.frag

## Overview
The Backward Draw Fragment Shader computes gradients for 3D Gaussian splatting parameters (color, geometry, opacity) during the backward pass, using pixel interlock to safely update a shared texture and subgroup operations to reduce gradients across a quad [S1, unofficial]. It differs from standard forward splatting by operating during the backward pass and accumulating gradients atomically into a global buffer while handling subgroup-level reduction [S1, unofficial].

## How it works
The shader processes fragments corresponding to 3D Gaussians projected onto the screen [S1, unofficial]. It assumes that a forward pass has already rendered the image and that pixel-level gradients $\frac{\partial L}{\partial \text{pixel}}$ are available as input attachments [S1, unofficial]. The shader iterates through Gaussians in reverse depth order (implied by the backward nature and `sortIdx` usage) to compute gradients for color, alpha, and geometry [S1, unofficial].

### Inputs and Outputs
**Inputs:**
- `gIn`: Vertex attributes per Gaussian [S1, unofficial].
- `gPixels_Ts`: A coherent texture storing the current state of the pixel buffer during the backward pass [S1, unofficial].
- `dL_dPixel`: Input attachment containing the gradient of the loss with respect to the final pixel color [S1, unofficial].

**Outputs:**
- Gradients for Gaussian parameters are accumulated into a global gradient buffer indexed by `gIn.sortIdx` [S1, unofficial].

### Data Structures
**Input Layout (`gIn`):**
The vertex attributes are bound as follows [S1, unofficial]:
- `color`: `vec3` at location 0.
- `conic`: `vec3` at location 1 (inverse of the 2D covariance matrix, stored as upper triangle).
- `mean2D`: `vec2` at location 2.
- `opacity`: `float` at location 4.
- `sortIdx`: `uint` at location 4 (Note: Source indicates location 4 for both opacity and sortIdx, implying potential packing or a typo in the source declaration; implementation must resolve this via explicit binding or packing logic [S1, unofficial]).
- `quadPos`: `noperspective vec2` at location 5.

**Pixel State (`gPixels_Ts`):**
- Stored at `coord` derived from `gl_FragCoord.xy` [S1, unofficial].
- Contains `pixel_i` (RGB color) and `T_i` (transmittance) [S1, unofficial].

### Parameters
- `BALANCING_THRESHOLD`: Integer constant, value 16. Determines the threshold for switching between subgroup and quad reduction paths [S1, unofficial].
- `ALPHA_MAX`: Not given in the sources.
- `ALPHA_MIN`: Not given in the sources.
- `T_MIN`: Not given in the sources.

### Numbered Steps

1.  **Initialization and Alpha Computation**:
    -   Check if the invocation is a helper using `gl_HelperInvocation`. If true, discard immediately to prevent undefined behavior [S1, unofficial].
    -   Compute raw alpha $\alpha_{raw}$ using the function `quadPos2alpha(gIn.quadPos, gIn.opacity, G)`, where $G$ represents geometric parameters [S1, unofficial].
    -   Clamp alpha: $\alpha = \min(\alpha_{raw}, \text{ALPHA\_MAX})$ [S1, unofficial].
    -   If $\alpha < \text{ALPHA\_MIN}$, discard the fragment [S1, unofficial].

2.  **Pixel State Load**:
    -   Load the current pixel state from the coherent texture `gPixels_Ts` at `coord` (derived from `gl_FragCoord.xy`) [S1, unofficial].
    -   Extract `pixel_i` (RGB) and `T_i` (transmittance) [S1, unofficial].

3.  **Gradient Reduction**:
    -   Determine the reduction strategy based on the number of active pixels in the quad [S1, unofficial].
    -   Check if all 4 pixels in the quad have the same `sortIdx` and the number of active (non-discarded) pixels is $\ge \text{BALANCING\_THRESHOLD}$ (16) [S1, unofficial].
    -   **Case A (Subgroup Reduce)**: If conditions are met, use `subgroupReduceDL_DSplatView` to reduce gradients across the subgroup [S1, unofficial].
    -   **Case B (Quad Reduce)**: Otherwise, use `quadReduceDL_DSplatView`. This involves creating a mask from `gl_SubgroupEqMask` and performing quad swap operations to ensure consistent reduction across the 2x2 pixel quad [S1, unofficial].
    -   The result is the reduced gradient `dL_dSplatView` [S1, unofficial].

4.  **Atomic Gradient Accumulation**:
    -   Identify the invocation with the least significant bit set in the reduced ballot mask using `subgroupBallotFindLSB` [S1, unofficial].
    -   This specific invocation atomically adds the reduced gradient `dL_dSplatView` to the global gradient buffer indexed by `gIn.sortIdx` using `atomicAddDL_DSplatView` [S1, unofficial].

5.  **Pixel State Update (Forward Simulation for Backprop)**:
    -   Although this is the backward pass, the shader updates the pixel state to simulate the forward compositing step for gradient calculation purposes, or to maintain state for subsequent backward steps if processing in a specific order [S1, unofficial].
    -   Update pixel color: $\text{pixel}_{i+1} = \text{pixel}_i - T_i \cdot \alpha \cdot \text{color}$ [S1, unofficial].
    -   Update transmittance: $T_{i+1} = T_i \cdot (1 - \alpha)$ [S1, unofficial].
    -   If $T_i \ge \text{T\_MIN}$, store the updated `pixel_{i+1}` and $T_{i+1}$ back to `gPixels_Ts` [S1, unofficial].

6.  **Gradient Computation**:
    -   Compute gradient with respect to color:
        $$ \frac{\partial L}{\partial \text{color}} = \frac{\partial L}{\partial \text{pixel}} \cdot \alpha \cdot T_i $$
        where $\frac{\partial L}{\partial \text{pixel}}$ is the input gradient from the pixel attachment [S1, unofficial].
    -   Compute gradient with respect to alpha:
        $$ \frac{\partial L}{\partial \alpha} = \frac{\frac{\partial L}{\partial \text{pixel}} \cdot (\text{color} \cdot T_i - \text{pixel}_i)}{1 - \alpha} $$
        [S1, unofficial].
    -   Compute gradient with respect to geometry (conic, mean2D) using the function `bwd_splatViewGeom2alpha`. Pass $\frac{\partial L}{\partial \alpha}$, the conic matrix, `mean2D`, `opacity`, and camera information to this helper function [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Standard operations replacing GPU-specific built-ins
def is_helper_invocation(): return False  # Represents gl_HelperInvocation
def get_frag_coord(): return (0, 0)       # Represents gl_FragCoord.xy
def compute_alpha_from_quad_pos(quadPos, opacity, geometry): return 0.5  # Represents quadPos2alpha
def subgroup_reduce(grad, alpha, T, color): return grad * alpha * T  # Represents subgroupReduceDL_DSplatView
def quad_reduce(grad, alpha, T, color, mask): return grad * alpha * T  # Represents quadReduceDL_DSplatView
def subgroup_ballot(pred): return 1  # Represents subgroupBallot
def find_lsb(mask): return 0  # Represents subgroupBallotFindLSB
def is_lsb_invocation(inv): return True  # Represents LSB check
def compute_geometry_gradient(dL_dAlpha, conic, mean2D, opacity, camera): return 0  # Represents bwd_splatViewGeom2alpha

def backward_draw_fragment_shader(gIn, gPixels_Ts, dL_dPixel):
    # 1. Helper check and alpha computation
    if is_helper_invocation():
        return
    alpha_raw = compute_alpha_from_quad_pos(gIn.quadPos, gIn.opacity, geometry_params)
    alpha = min(alpha_raw, ALPHA_MAX)
    if alpha < ALPHA_MIN:
        return

    # 2. Load pixel state
    coord = get_frag_coord()
    pixel_i, T_i = gPixels_Ts.read(coord)

    # 3. Gradient reduction
    quad_sort_indices = get_quad_sort_indices()
    active_count = count_active_pixels_in_quad()
    if all_same(quad_sort_indices) and active_count >= BALANCING_THRESHOLD:
        dL_dSplatView = subgroup_reduce(dL_dPixel, alpha, T_i, gIn.color)
    else:
        mask = get_subgroup_eq_mask()
        dL_dSplatView = quad_reduce(dL_dPixel, alpha, T_i, gIn.color, mask)

    # 4. Atomic accumulation
    ballot_mask = subgroup_ballot(is_valid_invocation())
    lsb_invocation = find_lsb(ballot_mask)
    if is_lsb_invocation(lsb_invocation):
        global_grad_buffer.atomic_add(gIn.sortIdx, dL_dSplatView)

    # 5. Update pixel state
    new_pixel = pixel_i - T_i * alpha * gIn.color
    new_T = T_i * (1 - alpha)
    if T_i >= T_MIN:
        gPixels_Ts.write(coord, new_pixel, new_T)

    # 6. Compute gradients
    dL_dColor = dL_dPixel * alpha * T_i
    denom = 1 - alpha
    if denom > 0:
        dL_dAlpha = dot(dL_dPixel, gIn.color * T_i - pixel_i) / denom
    else:
        dL_dAlpha = 0.0
    dL_dGeometry = compute_geometry_gradient(dL_dAlpha, gIn.conic, gIn.mean2D, gIn.opacity, camera_info)
```

### Edge Cases and Pitfalls
-   **Helper Invocations**: Invocations where `gl_HelperInvocation` is true must be excluded from atomic updates and gradient computations to prevent undefined behavior or incorrect reductions [S1, unofficial].
-   **Precision**: Floating-point precision issues may arise when $1 - \alpha$ is very small in the alpha gradient formula. A guard against division by zero is recommended [G].
-   **Boundary Conditions**: The `T_MIN` threshold prevents storing negligible transmittance values, which can help with memory bandwidth but must be consistent with the forward pass logic [S1, unofficial].
-   **Quad Consistency**: The `quadReduce` path relies on all 4 pixels in the quad being processed correctly. If a Gaussian is discarded due to alpha thresholds, the mask and active count logic must handle this to ensure correct reduction [S1, unofficial].

## Operating characteristics
-   **Time Complexity**: $O(N)$ where $N$ is the number of Gaussians, as each Gaussian is processed once [S1, unofficial]. The reduction step is $O(1)$ per quad/subgroup [S1, unofficial].
-   **Memory Complexity**: $O(P)$ for the pixel buffer `gPixels_Ts` where $P$ is the number of pixels, plus $O(G)$ for the global gradient buffer where $G$ is the number of Gaussians [S1, unofficial].
-   **Measured Performance**: Not given in the sources.
-   **Scaling**: Not given in the sources.
-   **Strengths**: Efficient gradient computation for differentiable rendering; leverages GPU hardware for atomic operations and subgroup reductions [S1, unofficial].
-   **Limitations**: Requires careful synchronization and handling of helper invocations; performance may degrade if the quad reduction path is frequently used due to lower efficiency compared to subgroup reduction [S1, unofficial].
-   **When to use**: Use when differentiable backward pass through 3D Gaussian splatting rasterization is required [S1, unofficial].
-   **When not to use**: Use when forward-only rendering is sufficient or when hardware lacks subgroup/atomic support [S1, unofficial].

## Background
The Backward Draw Fragment Shader is part of the VkDiffGaussianRasterizer, an unofficial implementation of differentiable 3D Gaussian splatting using Vulkan [S1, unofficial]. It was developed to enable efficient gradient computation for 3D Gaussian splatting parameters, building on the analytic-splatting approach [S1, unofficial]. The implementation uses Vulkan pipelines and shader stages to perform the backward pass, integrating with compute shaders for reset and copy operations [S1, unofficial].

## Sources
[S1] AdamYuan/VkDiffGaussianRasterizer, https://github.com/AdamYuan/VkDiffGaussianRasterizer, fetched 2026-11-05 (unofficial)

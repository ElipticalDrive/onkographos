# Thresholded Loss for TVAM Optimization

Also called: ReLU-based threshold loss, Wechsler et al. loss

## Overview
This loss function enforces precise polymerization boundaries in Tomographic Volumetric Additive Manufacturing (TVAM) by penalizing under-polymerization within the target object, over-polymerization outside the target, and excessive light dose that causes lensing artifacts. It differs from standard $L_2$ penalties by creating a sharper separation between filled and empty regions in the absorbed energy histogram, which is critical for achieving high-fidelity prints [S1].

## How it works
**Inputs and Outputs**
*   **Input:** A target binary volume (defining the object geometry), a set of optimized illumination patterns, and the camera/view geometry for back-projection.
*   **Output:** A scalar loss value $\mathcal{L}$ used to gradient-descent the illumination patterns.

**Data Structures**
*   **Voxel Grid:** A 3D grid where each voxel $v$ has a boolean flag `is_in_object` indicating membership in the target geometry.
*   **Light Dose Field:** A 3D grid of floats $I_v$, representing the relative light dose accumulated at each voxel after back-projecting the illumination patterns.

**Parameters**
*   $T_U$: Upper intensity threshold. Typical value: $0.95$ [S1].
*   $T_L$: Lower intensity threshold. Typical value: $0.9$ [S1].

**Algorithm**
1.  **Back-projection:** For each voxel $v$ in the volume, calculate the relative light dose $I_v$ by back-projecting the current illumination patterns through the volume [S1].
2.  **Compute Polymerization Term:** For all voxels $v$ where `is_in_object` is true, compute the squared ReLU of $(T_U - I_v)$. This term forces the dose $I_v$ to be close to or above $T_U$ to ensure polymerization [S1].
3.  **Compute Prevention Term:** For all voxels $v$ where `is_in_object` is false, compute the squared ReLU of $(I_v - T_L)$. This term forces the dose $I_v$ to be below $T_L$ to prevent unwanted polymerization [S1].
4.  **Compute Over-polymerization Term:** For all voxels $v$ where `is_in_object` is true, compute the squared ReLU of $(I_v - 1)$. This term penalizes doses exceeding $1.0$ to avoid early solidification and subsequent lensing effects [S1].
5.  **Aggregate:** Sum the results of steps 2, 3, and 4 to obtain the total loss $\mathcal{L}$ [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def thresholded_loss(light_dose_field, target_mask, T_U=0.95, T_L=0.9):
    """
    Computes the thresholded loss for TVAM optimization.
    
    Args:
        light_dose_field: 3D array of floats, shape (D, H, W), containing I_v for each voxel.
        target_mask: 3D boolean array, shape (D, H, W), True if voxel is in target object.
        T_U: Upper intensity threshold (default 0.95).
        T_L: Lower intensity threshold (default 0.9).
        
    Returns:
        Scalar float: The total loss value.
    """
    # Step 1: Ensure light_dose_field is accessible as I_v
    # I_v is already in light_dose_field
    
    # Step 2: Force polymerization in object
    # ReLU(x) = max(0, x)
    # Term: sum(ReLU(T_U - I_v)^2) for v in object
    dose_deficit_in_object = T_U - light_dose_field[target_mask]
    # Clip negative values to 0 (ReLU)
    relu_deficit = np.maximum(0, dose_deficit_in_object)
    loss_polymerization = np.sum(relu_deficit ** 2)
    
    # Step 3: Prevent polymerization outside object
    # Term: sum(ReLU(I_v - T_L)^2) for v not in object
    dose_excess_outside = light_dose_field[~target_mask] - T_L
    relu_excess = np.maximum(0, dose_excess_outside)
    loss_prevention = np.sum(relu_excess ** 2)
    
    # Step 4: Avoid over-polymerization in object
    # Term: sum(ReLU(I_v - 1)^2) for v in object
    dose_excess_in_object = light_dose_field[target_mask] - 1.0
    relu_over = np.maximum(0, dose_excess_in_object)
    loss_overpolymerization = np.sum(relu_over ** 2)
    
    # Step 5: Aggregate
    total_loss = loss_polymerization + loss_prevention + loss_overpolymerization
    
    return total_loss
```

**Edge Cases and Pitfalls**
*   **Lens Effects:** Over-polymerization causes the refractive index of solidified resin to increase, bending incident beams and distorting the dose distribution [S1]. The third term mitigates this by penalizing $I_v > 1$.
*   **Timing:** To further reduce lensing, all parts of the object should appear roughly at the same time during exposure [S1].
*   **Threshold Selection:** If $T_U$ and $T_L$ are not suitably chosen, the histogram of absorbed energy may not show a clear separation between empty and filled regions, making flawless printing impossible [S1].

## Operating characteristics
*   **Complexity:** The loss calculation is $O(N)$ where $N$ is the number of voxels, as it involves a single pass over the volume for each term.
*   **Performance:** The loss function is better suited than a simpler $L_2$ penalty to achieve a clear separation between filled and empty regions in the absorption histogram [S1].
*   **Strengths:** Enforces hard constraints on polymerization boundaries and reduces optical artifacts (lensing) by limiting maximum dose.
*   **Limitations:** Requires careful tuning of $T_U$ and $T_L$. If the separation in the energy histogram is not clear, the loss may not converge to a perfect print.
*   **When to use:** When high-fidelity TVAM prints are required, specifically where optical artifacts from refractive index changes are a concern.
*   **When not to use:** If a simpler, differentiable approximation of the target shape is sufficient and lensing effects are negligible or corrected by other means.

## Background
The thresholded loss was introduced by Wechsler et al. [2024] in the context of inverse rendering for Tomographic Volumetric Additive Manufacturing (TVAM) [S1]. It addresses the limitations of standard $L_2$ losses by incorporating physical priors related to polymerization thresholds and optical properties. The approach builds on earlier work by Loterie et al. [2020] regarding simultaneous appearance of object parts to reduce lensing [S1]. Similar approaches using fractional target doses have been explored by Li et al. [2024b] [S1].

## Sources
[S1] Inverse Rendering for Tomographic Volumetric Additive Manufacturing, https://zenodo.org/records/15737945, fetched 2026-10-26

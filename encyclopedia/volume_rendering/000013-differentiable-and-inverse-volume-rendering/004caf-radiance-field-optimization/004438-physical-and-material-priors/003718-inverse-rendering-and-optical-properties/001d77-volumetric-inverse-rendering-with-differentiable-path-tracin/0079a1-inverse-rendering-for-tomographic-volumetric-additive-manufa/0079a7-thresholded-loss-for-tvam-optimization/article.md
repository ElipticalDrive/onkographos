# Thresholded Loss for TVAM Optimization
Also called: ReLU-based threshold loss, Wechsler et al. loss

## Overview
This loss function enforces polymerization within the target object, prevents it outside, and avoids over-polymerization to reduce lensing effects caused by refractive index changes [S1]. It differs from standard $L_2$ penalties by creating a sharper separation between filled and empty regions in the absorbed energy histogram [S1].

## How it works
**Inputs and Outputs**
*   **Input:** A target binary volume defining the object geometry, a set of optimized illumination patterns, and the camera/view geometry for back-projection [S1].
*   **Output:** A scalar loss value $\mathcal{L}$ used to gradient-descent the illumination patterns [S1].

**Data Structures**
*   **Voxel Grid:** A 3D grid where each voxel $v$ has a boolean flag indicating membership in the target geometry [S1].
*   **Light Dose Field:** A 3D grid of floats $I_v$, representing the relative light dose accumulated at each voxel after back-projecting the illumination patterns [S1].

**Parameters**
*   $T_U$: Upper intensity threshold. Typical value: $0.95$ [S1].
*   $T_L$: Lower intensity threshold. Typical value: $0.9$ [S1].

**Formula**
$$\mathcal{L} = \underbrace{\sum_{v \in \text{object}} \text{ReLU}(T_U - I_v)^2}_{\text{force polymerization in object}} + \underbrace{\sum_{v \notin \text{object}} \text{ReLU}(I_v - T_L)^2}_{\text{prevent polymerization elsewhere}} + \underbrace{\sum_{v \in \text{object}} \text{ReLU}(I_v - 1)^2}_{\text{avoid over-polymerization}}$$
where $I_v$ is the relative light dose in voxel $v$ following back-projection, $T_U$ is the upper intensity threshold, and $T_L$ is the lower intensity threshold [S1].

**Algorithm**
1.  **Back-projection:** For each voxel $v$ in the volume, calculate the relative light dose $I_v$ by back-projecting the current illumination patterns through the volume [S1].
2.  **Compute Polymerization Term:** For all voxels $v$ inside the target object, compute the squared ReLU of $(T_U - I_v)$ [S1]. This forces the dose $I_v$ to be close to or above $T_U$ to ensure polymerization [S1].
3.  **Compute Prevention Term:** For all voxels $v$ outside the target object, compute the squared ReLU of $(I_v - T_L)$ [S1]. This forces the dose $I_v$ to be below $T_L$ to prevent unwanted polymerization [S1].
4.  **Compute Over-polymerization Term:** For all voxels $v$ inside the target object, compute the squared ReLU of $(I_v - 1)$ [S1]. This penalizes doses exceeding $1.0$ to avoid early solidification [S1].
5.  **Aggregate:** Sum the results of steps 2, 3, and 4 to obtain the total loss $\mathcal{L}$ [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def relu(x):
    return max(0.0, x)

def thresholded_loss(light_dose_field, target_mask, T_U=0.95, T_L=0.9):
    """
    Computes the thresholded loss for TVAM optimization.
    
    Args:
        light_dose_field: 3D list of floats, shape (D, H, W), containing I_v for each voxel.
        target_mask: 3D list of booleans, shape (D, H, W), True if voxel is in target object.
        T_U: Upper intensity threshold (default 0.95).
        T_L: Lower intensity threshold (default 0.9).
        
    Returns:
        Scalar float: The total loss value.
    """
    loss_polymerization = 0.0
    loss_prevention = 0.0
    loss_overpolymerization = 0.0
    
    for d in range(len(light_dose_field)):
        for h in range(len(light_dose_field[d])):
            for w in range(len(light_dose_field[d][h])):
                I_v = light_dose_field[d][h][w]
                is_in_object = target_mask[d][h][w]
                
                if is_in_object:
                    loss_polymerization += relu(T_U - I_v) ** 2
                    loss_overpolymerization += relu(I_v - 1.0) ** 2
                else:
                    loss_prevention += relu(I_v - T_L) ** 2
                    
    total_loss = loss_polymerization + loss_prevention + loss_overpolymerization
    return total_loss
```

**Edge Cases and Pitfalls**
*   **Lens Effects:** Over-polymerization causes the refractive index of solidified resin to increase, bending incident beams and distorting the dose distribution [S1]. The third term mitigates this by penalizing $I_v > 1$ [S1].
*   **Timing:** To further reduce lensing, all parts of the object should appear roughly at the same time during exposure [S1].
*   **Threshold Selection:** If $T_U$ and $T_L$ are not suitably chosen, the histogram of absorbed energy may not show a clear separation between empty and filled regions, making flawless printing impossible [S1].

## Operating characteristics
*   **Performance:** The loss function is better suited than a simpler $L_2$ penalty to achieve a clear separation between filled and empty regions in the absorption histogram [S1].
*   **Complexity:** Not given in the sources.
*   **Strengths:** Not given in the sources.
*   **Limitations:** Not given in the sources.
*   **When to use:** Not given in the sources.
*   **When not to use:** Not given in the sources.

## Background
The thresholded loss was introduced by Wechsler et al. [2024] in the context of inverse rendering for Tomographic Volumetric Additive Manufacturing (TVAM) [S1]. The approach builds on earlier work by Loterie et al. [2020] regarding simultaneous appearance of object parts to reduce lensing [S1]. Similar approaches using fractional target doses have been explored by Li et al. [2024b] [S1].

## Sources
[S1] Inverse Rendering for Tomographic Volumetric Additive Manufacturing, https://zenodo.org/records/15737945, fetched 2026-10-26

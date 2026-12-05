# Motion Field Error (MFE)
## Overview
Motion Field Error (MFE) is a quantitative metric used to evaluate the accuracy of motion modeling in dynamic volume rendering, specifically within deformable Neural Radiance Fields (NeRFs) and particle-based dynamic models [S1]. It measures the average Euclidean-norm difference between two velocity fields over a region of interest, serving as a ground-truth validation for how well a model captures physically relevant dynamics [S1]. Unlike structural metrics such as PSNR or SSIM which assess visual fidelity, MFE isolates the temporal consistency and kinematic accuracy of the scene's motion [S1]. It distinguishes itself from other error metrics by focusing exclusively on the vector field of velocities rather than scalar intensity or color values [S1].

## How it works
**Inputs and Outputs:**
*   **Input 1:** $F_1(x)$, the estimated velocity field from a dynamic rendering model (e.g., TiNeuVox or DAP-NeRF) [S1].
*   **Input 2:** $F_2(x)$, the ground-truth velocity field derived from explicit object trajectories or design software [S1].
*   **Input 3:** $V$, the volume of the region of interest (typically the cubic bounding box of the scene) [S1].
*   **Input 4:** $N$, the number of voxels used for spatial approximation [S1].
*   **Input 5:** $\delta t$, the small time increment for velocity approximation [S1].
*   **Input 6:** $t$, the specific time steps for evaluation [S1].
*   **Output:** A scalar value representing the MFE.

**Data Structures:**
The region of interest is discretized into $N$ voxels [S1]. Each voxel $n$ has a center coordinate $x_n \in \mathbb{R}^3$ [S1]. The velocity fields $F_1$ and $F_2$ are functions mapping $\mathbb{R}^3 \to \mathbb{R}^3$ [S1].

**Parameters:**
*   $N$: Number of voxels. Typical value: $30^3$ (27,000) evenly distributed within the cubic bounding box [S1].
*   $\delta t$: Time increment. Typical value: $0.01$ [S1].
*   $t$: Sampled time steps. Typical values: $[0.1, 0.3, 0.5, 0.7, 0.9]$ [S1].

**Steps:**
1.  **Discretize the Region:** Generate $N$ voxel centers $x_n$ evenly distributed within the cubic bounding box of the scene [S1].
2.  **Compute Ground-Truth Velocity ($F_2$):** Determine the velocity of the object at each voxel center $x_n$ at time $t$ [S1]. If the voxel is occupied by a moving object, $F_2(x_n)$ is the object's velocity; otherwise, it is zero [S1].
3.  **Compute Estimated Velocity ($F_1$):** Calculate the velocity field predicted by the dynamic model [S1].
    *   *For Deformation-Field Models (e.g., TiNeuVox):* Compute the voxel velocity by finite differencing the deformation field $d_f(x, t)$, which maps canonical 3D locations to deformed locations [S1].
        $$ F_{df}(x) \approx \frac{d_f(x, t) - d_f(x, t + \delta t)}{\delta t} $$
        Zero-out velocities in empty areas (where no object occupies the voxel) to prevent incorrect values from the deformation field [S1].
    *   *For Particle-Based Models (e.g., DAP-NeRF):* Compute the velocity directly from particle motions by averaging the velocities of particles affecting the voxel region at time $t$ [S1]. Particle velocity is $v_p = \frac{p_{t+\delta t} - p_t}{\delta t}$ [S1].
4.  **Calculate Error:** Compute the Euclidean norm difference $\|F_1(x_n) - F_2(x_n)\|_2$ for each voxel [S1].
5.  **Aggregate:** Average the errors over all $N$ voxels to obtain the MFE [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_mfe(estimated_velocity_func, ground_truth_func, voxel_centers):
    """
    Computes the Motion Field Error between two velocity fields.
    
    Args:
        estimated_velocity_func: Callable returning F1(x) for any x.
        ground_truth_func: Callable returning F2(x) for any x.
        voxel_centers: List of N 3D coordinates (x_n).
        
    Returns:
        float: The MFE value.
    """
    total_error = 0.0
    n_voxels = len(voxel_centers)
    
    for x_n in voxel_centers:
        f1 = estimated_velocity_func(x_n)
        f2 = ground_truth_func(x_n)
        
        diff = [f1[i] - f2[i] for i in range(3)]
        norm_diff = (diff[0]**2 + diff[1]**2 + diff[2]**2)**0.5
        total_error += norm_diff
        
    return total_error / n_voxels

def get_tiNeuvox_velocity(deformation_field, x, t, delta_t, occupancy_mask):
    """
    Computes velocity for TiNeuVox-style models.
    """
    d_f_t = deformation_field(x, t)
    d_f_t_plus_dt = deformation_field(x, t + delta_t)
    
    velocity = [(d_f_t[i] - d_f_t_plus_dt[i]) / delta_t for i in range(3)]
    
    # Zero-out if empty area (requires occupancy check not detailed in source)
    # [G] Assuming occupancy is determined by a binary mask or density threshold
    if not occupancy_mask.contains(x):
        velocity = [0.0, 0.0, 0.0]
        
    return velocity

def get_dapnerf_velocity(particles, x, t, delta_t, influence_radius):
    """
    Computes velocity for DAP-NeRF-style models.
    """
    total_velocity = [0.0, 0.0, 0.0]
    count = 0
    
    for p in particles:
        p_t = p.position_at(t)
        dist_sq = sum((p_t[i] - x[i])**2 for i in range(3))
        
        if dist_sq <= influence_radius**2:
            p_t_plus_dt = p.position_at(t + delta_t)
            v_p = [(p_t_plus_dt[i] - p_t[i]) / delta_t for i in range(3)]
            
            for i in range(3):
                total_velocity[i] += v_p[i]
            count += 1
            
    if count == 0:
        return [0.0, 0.0, 0.0]
        
    return [v / count for v in total_velocity]
```

**Edge Cases and Pitfalls:**
*   **Empty Areas:** Deformation fields may produce incorrect velocity values in empty space. These must be explicitly zeroed out to avoid inflating the error metric [S1].
*   **Time Increment:** The choice of $\delta t$ affects the accuracy of the finite difference approximation [S1].
*   **Voxel Distribution:** The approximation assumes uniform distribution of voxels within the bounding box [S1].

## Operating characteristics
**Time and Memory Complexity:**
The complexity is linear with respect to the number of voxels $N$ and the number of particles (for DAP-NeRF) or deformation field evaluations (for TiNeuVox) per voxel [S1]. The memory overhead is minimal, requiring storage for the voxel centers and the velocity fields [S1].

**Measured Performance:**
On the D-NeRF dataset (Scenes 1-3) at $t=1.0$, TiNeuVox achieved MFE values of 0.0197, 0.0363, and 0.0376, respectively [S1]. DAP-NeRF achieved lower errors of 0.0029, 0.0104, and 0.0136 for the same scenes [S1].

**Strengths and Limitations:**
*   **Strengths:** Provides a direct, quantitative measure of motion accuracy, complementing visual metrics like PSNR/SSIM [S1]. Effective in distinguishing between deformation-based and particle-based motion modeling [S1].
*   **Limitations:** Requires ground-truth motion data, which is not always available in real-world scenarios [S1]. The metric is sensitive to the choice of $\delta t$ and voxel resolution [S1].

**When to Use:**
Use MFE when evaluating the kinematic accuracy of dynamic NeRF models, particularly when comparing deformation-based methods against particle-based methods [S1]. It is most useful in synthetic datasets where ground-truth trajectories are known [S1].

## Background
Motion Field Error (MFE) was introduced in the context of Dynamic Appearance Particle Neural Radiance Field (DAP-NeRF) [S1]. The metric was designed to address the limitation of existing evaluation methods that focused primarily on visual quality (PSNR, SSIM) and user studies, without quantitatively assessing the physical accuracy of motion [S1]. It builds on the need to evaluate how well dynamic models capture physically relevant dynamics, such as object trajectories in 3D design software [S1]. The method compares dynamic NeRFs (like TiNeuVox) with particle-based models (like DAP-NeRF), highlighting the latter's ability to yield lower MFE in dynamic scenes by computing velocity directly from explicit particle motions rather than implying it from deformation fields [S1].

## Sources
[S1] Dynamic Appearance Particle Neural Radiance Field, https://doi.org/10.1109/tcsvt.2025.3540792, fetched 2026-11-05

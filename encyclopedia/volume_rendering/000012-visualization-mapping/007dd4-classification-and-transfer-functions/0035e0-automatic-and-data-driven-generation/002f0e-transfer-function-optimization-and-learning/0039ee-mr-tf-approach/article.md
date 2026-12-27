# MR-TF Approach

Also called: interactive ROI-based DVR in MR-HMDs, intuitive and semi-automated MR-TF approach

## Overview
The MR-TF approach is an interactive method for Direct Volume Rendering (DVR) in Mixed Reality Head-Mounted Displays (MR-HMDs) that utilizes biometric interfaces for Region of Interest (ROI) selection and optimizes Transfer Function (TF) parameters to match a target visibility, weighted by color contrast with physical backgrounds [S1]. It distinguishes itself from general optimization methods by integrating real-time biometric input (eye-gaze and finger pointing) for ROI definition and employing a Nelder-Mead simplex optimization specifically tuned for low-spec MR hardware constraints [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** 3D volume data (scalar field), MR-HMD tracking data (eye convergence, head pose, finger pointing vector), user-defined target visibility ($V_T$), and ROI threshold level [S1].
*   **Output:** Optimized Transfer Function parameters ($\theta$) defining tent-shaped opacity components, and the resulting DVR image [S1].

**Data Structures:**
*   **Volume Data:** 3D grid of scalar intensity values [S1].
*   **Transfer Function:** A set of tent-shaped components mapping intensity to opacity [S1]. Each component is defined by its peak intensity value (the optimized parameter $\theta$) and a fixed base width [S1]. The opacity is zero outside the tent base and linearly rises to a peak opacity at the center [G].
*   **ROI Mask:** Binary mask identifying voxels belonging to the selected Region of Interest [S1].

**Steps:**

1.  **Biometric ROI Selection:**
    *   Generate a gazing plane by casting a line along the y-axis connecting the convergence point of both eyes and the center point of the MR-HMD [S1].
    *   Calculate the 3D intersection point between the gazing plane and the pointing vector of the user's finger [S1].
    *   Display a yellow sphere at the intersection point for validation [S1].
    *   Allow manual adjustment of the 3D point in 5-mm units along each axis via a control panel if precise placement is required [S1].

2.  **ROI Segmentation:**
    *   Use the validated 3D point as the seed for a region growing algorithm [S1].
    *   Retrieve the intensity value $I_{\text{seed}}$ of the seed voxel [S1].
    *   Determine the threshold range based on the user-selected level $L$ (via voice command): $\text{Threshold} = L \times 30$, where Level 1 corresponds to $\pm 30$ on the intensity value, increasing by 30 steps per level up to a maximum level of 10 [S1].
    *   Iteratively propagate to adjacent voxels. A voxel is included in the ROI if its intensity $I_v$ satisfies $|I_v - I_{\text{seed}}| \le \text{Threshold}$ [S1].
    *   Stop propagation when no neighboring voxels fall within the threshold range [S1].

3.  **Initial TF Construction:**
    *   Initialize the TF as a set of tent-shaped components mapping the intensity range of the ROI to opacity parameters [S1].
    *   The tent shape is chosen to depict the iso-surface of the ROI and allow semi-transparent exhibition of multiple ROIs [S1].
    *   The bottom side of the tent remains unchanged; only the peak position is optimized [S1].

4.  **Visibility-Based TF Parameter Optimization:**
    *   Define the loss function $F(\theta)$ to minimize: $F(\theta) = \omega F_T(\theta) + (1 - \omega) F_M(\theta)$, where $\theta$ is the set of opacity parameters (peak positions) of the initial TF, and $\omega$ is the weight for visibility tolerance [S1].
    *   Calculate Visibility Tolerance $F_T(\theta)$: $F_T(\theta) = (V_T - V_C)^2$, where $V_T$ is the user-assigned target visibility (expressed as a multiple of the initial visibility of the ROI) and $V_C$ is the computed visibility of the ROI in the current DVR [S1].
    *   Calculate Movement Tolerance $F_M(\theta)$: Not given in the sources. [G: Typically defined as the squared difference between current and previous parameter values to prevent oscillation, but exact formula is not provided in [S1].]
    *   Optimize $\theta$ iteratively using the Nelder-Mead simplex method to minimize $F(\theta)$ [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def mr_tf_approach(volume_data, eye_convergence, head_center, finger_origin, finger_direction, target_visibility_multiple, roi_level):
    # Step 1: Biometric ROI Selection
    # Generate gazing plane line along y-axis from eye convergence to HMD center [S1]
    gazing_direction = [0, 1, 0]
    # Compute 3D intersection between gazing line and finger pointing vector [S1]
    # Standard 3D line-ray intersection algorithm [G]
    intersection_point = compute_intersection(eye_convergence, gazing_direction, finger_origin, finger_direction)
    
    # Validate with yellow sphere and allow manual adjustment in 5-mm units via control panel [S1]
    final_seed_point = intersection_point
    
    # Step 2: ROI Segmentation
    seed_intensity = volume_data[final_seed_point]
    threshold = roi_level * 30  # Level 1 = +/- 30, max level 10 [S1]
    roi_mask = region_growing(volume_data, final_seed_point, threshold)
    
    # Step 3: Initial TF Construction
    # Initialize TF as tent-shaped components mapping ROI intensity to opacity [S1]
    initial_tf_params = [seed_intensity]
    
    # Step 4: Visibility-Based TF Parameter Optimization
    def compute_visibility(tf_params, volume, mask):
        # Simplified DVR pass to compute ROI visibility V_C [G]
        pass
    
    def loss_function(tf_params):
        V_C = compute_visibility(tf_params, volume_data, roi_mask)
        if not hasattr(loss_function, 'initial_V_C'):
            loss_function.initial_V_C = compute_visibility(initial_tf_params, volume_data, roi_mask)
        V_T = target_visibility_multiple * loss_function.initial_V_C
        F_T = (V_T - V_C) ** 2
        # Movement Tolerance F_M is not given in sources [G]
        F_M = 0.0
        omega = 0.5  # Example weight, not specified in sources [G]
        return omega * F_T + (1 - omega) * F_M
    
    # Optimize theta iteratively using Nelder-Mead simplex method to minimize F(theta) [S1]
    # Standard Nelder-Mead implementation [G]
    optimized_tf_params = nelder_mead(loss_function, initial_tf_params)
    
    return optimized_tf_params

def compute_intersection(p1, d1, p2, d2):
    # Standard 3D line intersection solver [G]
    pass

def region_growing(volume, seed, threshold):
    mask = create_zero_mask(volume.shape)
    queue = [seed]
    mask[seed] = True
    while queue:
        current = queue.pop(0)
        for neighbor in get_adjacent_voxels(current, volume.shape):
            if not mask[neighbor] and abs(volume[neighbor] - volume[seed]) <= threshold:
                mask[neighbor] = True
                queue.append(neighbor)
    return mask
```

## Operating characteristics
*   **Time Complexity:** Depends on the region growing algorithm and the number of Nelder-Mead iterations [S1]. Region growing is generally $O(N)$ where $N$ is the number of voxels in the ROI [G]. Nelder-Mead is a derivative-free optimization method with no guaranteed convergence rate but is efficient for low-dimensional parameter spaces (number of tent peaks) [G].
*   **Memory Complexity:** $O(N)$ for storing the volume data and ROI mask [G]. The TF itself is low memory, defined by a small number of parameters [S1].
*   **Performance:** Designed for on-device implementation on low-spec commercial MR-HMDs, implying real-time or near-real-time interactivity is a goal [S1].
*   **Strengths:** Intuitive user interaction via biometrics; robust to noise due to region growing; simple implementation; suitable for complex ROI-based DVR with semi-transparent rendering [S1].
*   **Limitations:** Relies on accurate biometric tracking; the specific weight $\omega$ and movement tolerance $F_M$ are not fully detailed in the sources [S1].

## Background
The MR-TF approach was introduced in a 2025 paper titled "An intuitive and semi-automated transfer function design for interactive region of interest-based direct volume rendering in mixed reality head mounted devices" [S1]. It addresses the challenge of interactive volume visualization in Mixed Reality environments, where users need to intuitively select and visualize specific regions of interest (ROIs) amidst occluding structures [S1]. The method builds on earlier work in transfer function parameterization, such as tent-shaped components [S1], and region growing segmentation [S1].

## Sources
[S1] An intuitive and semi-automated transfer function design for interactive region of interest-based direct volume rendering in mixed reality head mounted devices, https://doi.org/10.1007/s10055-025-01121-4, fetched 2026-10-30

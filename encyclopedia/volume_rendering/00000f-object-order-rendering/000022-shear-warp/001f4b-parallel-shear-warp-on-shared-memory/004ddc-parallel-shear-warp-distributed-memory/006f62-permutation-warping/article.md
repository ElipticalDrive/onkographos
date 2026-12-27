# Permutation Warping

Also called: Octree-Permutation Warping, PermWeb

## Overview
Permutation warping is a parallel volume rendering algorithm that achieves asymptotically time and space optimal resampling on the EREW PRAM by using a one-to-one processor assignment to map volume data directly to view rays [S2]. It solves the communication bottlenecks and aliasing artifacts of prior methods like Shear Warp and EM-Cube by employing a single-pass, one-to-one communication scheme that avoids multiple resampling passes [S2]. Unlike its siblings, it computes gradients and shading on original sample points in object space without offline preprocessing, ensuring high fidelity for biomedical datasets [S2].

## How it works
Permutation warping calculates a 2D output image from a 3D scalar volume by processing it in three distinct stages: the Preprocessing Stage (PPS), the Volume Warping Stage (VWS), and the Compositing Stage (CS) [S2]. The algorithm assumes a spatial assignment where processors are mapped to voxels, though virtualization schemes allow mapping to fewer processors [S1, unofficial][S2].

### Inputs and Outputs
*   **Inputs:** A scalar-valued volume dataset (typically regular rectilinear grids such as MRI, CT, or PET data), view specification (angles), and classification/shading parameters [S2].
*   **Outputs:** A 2D output image with composited intensities and opacities [S2].

### Data Structures
*   **Volume Data:** Stored in object space, with each processor assigned to a voxel [S1, unofficial][S2].
*   **Processor Assignment:** A one-to-one mapping between object-space processors and screen-space processors [S2].
*   **Virtualization Layout:** For virtualized permutation warping, the rotated screen space view is overlapped with the non-rotated object space [S1, unofficial]. Subimages are computed in object space, communicated to aligned screen space, and sorted for compositing [S1, unofficial].
*   **Octree Encoding:** Used for data-dependent acceleration to exploit empty space and data coherency [S2]. Quadtree encoding is noted for 4-processor machines, while octrees are used for larger parallel machines [S2]. Load balancing is required to maintain efficiency with octrees [S2].

### Steps

1.  **Preprocessing Stage (PPS):**
    *   Processors calculate gradients, opacities, and intensities for their assigned voxels [S2].
    *   Gradients are computed on original sample points using near-neighbor communication [S2].
    *   Classification and shading are applied, either via general functions or lookup tables [S2]. Pre-classified/shaded values can be used to save compute time [S2].

2.  **Volume Warping Stage (VWS):**
    *   Processors operate in parallel to transform intensities and opacities to 3D screen space via resampling [S2].
    *   Each processor performs the following sub-steps [S2]:
        1.  **Calculate Processor Assignments:** Determine the target screen-space processor for the current voxel based on the viewing transform [S2]. A new decomposition is used to avoid numerical instability in the $\tan()$ function used in angle processor communication assignments [S2].
        2.  **Calculate Reconstruction Point:** Compute the reconstruction point in screen space using the inverse view transform [S2].
        3.  **Resample:** Perform resampling of opacity and intensity [S2]. This uses a one-pass resampling with a local area support reconstruction filter (e.g., trilinear interpolation) [S2]. This avoids the multiple aliasing and distortion caused by the two-pass resamplings used in Shear Warp and EM-Cube [S2].
        4.  **Send Data:** Send the resampled opacity and intensity values to the corresponding screen-space processors [S2].
    *   The method uses a rule that calculates processor assignments to achieve a provable one-to-one single communication step, avoiding the many rounds of communication required by straightforward resampling [S1, unofficial].

3.  **Compositing Stage (CS):**
    *   Screen-space processors receive the resampled values from object-space processors [S2].
    *   Parallel compositing combines the resampled intensities and opacities to produce the 2D output image [S2].
    *   Binary tree combining is used to compute the compositing efficiently [S2]. The standard front-to-back compositing formula is applied:
        $$ \alpha_{new} = (1 - \alpha_{front})\alpha_{back} + \alpha_{front} $$
        where $\alpha_{front}$ is the accumulated opacity from previous steps and $\alpha_{back}$ is the opacity of the current voxel [S2].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Permutation Warping Algorithm
# Assumes N processors, one per voxel in a V x V x V volume.
# View is defined by rotation angles.

def permutation_warping(volume, view_angles, num_processors):
    # Stage 1: Preprocessing Stage (PPS)
    processor_data = [None] * num_processors
    for p in range(num_processors):
        voxel = volume[p]
        # Compute gradient on original sample points using near-neighbor communication [G]
        gradient = compute_gradient(voxel, p, volume)
        # Compute opacity and intensity via classification/shading [G]
        opacity, intensity = classify_and_shade(voxel, gradient)
        processor_data[p] = {'opacity': opacity, 'intensity': intensity, 'pos': p}

    # Stage 2: Volume Warping Stage (VWS)
    # Each processor transforms its data to screen space
    screen_contributions = [[] for _ in range(num_processors)]
    for p in range(num_processors):
        data = processor_data[p]
        # 2.1 Calculate processor assignments
        # Determine target screen-space processor index based on viewing transform [G]
        target_screen_p = calculate_screen_assignment(p, view_angles)
        
        # 2.2 Calculate reconstruction point
        # Inverse view transform to find screen coordinates [G]
        screen_coords = inverse_view_transform(data['pos'], view_angles)
        
        # 2.3 Resample
        # One-pass resampling using local area support filter (e.g., trilinear) [G]
        resampled_opacity, resampled_intensity = resample(
            data['opacity'], data['intensity'],
            screen_coords, volume, p
        )
        
        # 2.4 Send resampled values to screen processors
        # One-to-one communication step [S1, unofficial]
        screen_contributions[target_screen_p].append({
            'opacity': resampled_opacity,
            'intensity': resampled_intensity
        })

    # Stage 3: Compositing Stage (CS)
    # Binary tree combining for parallel compositing [S2]
    output_image = []
    for screen_p in range(num_processors):
        acc_alpha = 0.0
        acc_I = 0.0
        # Receive all contributions and composite front-to-back
        for contrib in screen_contributions[screen_p]:
            op = contrib['opacity']
            int_val = contrib['intensity']
            # Standard front-to-back compositing [G]
            acc_I = acc_I * (1.0 - op) + int_val * (1.0 - acc_alpha)
            acc_alpha = acc_alpha * (1.0 - op) + op
        output_image.append((acc_I, acc_alpha))
    return output_image

# Standard helper operations not detailed in sources [G]
def compute_gradient(voxel, p, volume):
    return [voxel[(i+1)%len(voxel)] - voxel[i] for i in range(len(voxel)-1)]

def classify_and_shade(voxel, gradient):
    return 0.5, 0.8

def calculate_screen_assignment(p, view_angles):
    return p

def inverse_view_transform(pos, view_angles):
    return pos

def resample(op, I, coords, vol, p):
    return op, I
```

### Parameters and Edge Cases
*   **View Specification:** Views are specified via angles [S2]. A new decomposition is required to avoid numerical instability in the $\tan()$ function during angle processor communication assignments [S2].
*   **Equiareal View Transform:** The permutation can be computed for any equiareal view transform [S2].
*   **Virtualization:** Virtualized permutation warping overlaps the rotated screen space view with the non-rotated object space [S1, unofficial][S2]. Subimages are computed, communicated, and sorted [S1, unofficial].
*   **Load Balancing:** When using octrees for data-dependent acceleration, load balancing is necessary to maintain high efficiency [S2].
*   **Precision:** The method is asymptotically optimal for EREW PRAM, but numerical instability in $\tan()$ must be handled via decomposition [S2].

## Operating characteristics
*   **Complexity:** Asymptotically time and space optimal for resampling on the EREW PRAM [S2]. It achieves linear speedup and linear storage on parallel machines [S1, unofficial].
*   **Communication:** Uses a one-to-one communication scheme for optimal O(1) communication on massively parallel computers [S2].
*   **Performance:**
    *   On a MasPar MP-2 (SIMD, 16,384 processors), it achieves 14 frames/second on $128^3$ volumes using trilinear reconstruction, representing a 400% runtime improvement over previous results [S2].
    *   On a Proteus MIMD (32 processors), it achieves 1 frame/second (12 Mvoxels/second) on $128^3$ volumes [S2].
    *   Data-dependent acceleration (octrees) yields a 260% to 400% runtime improvement over baseline on MasPar MP-2 [S2].
*   **Scalability:**
    *   MasPar MP-2: 3.6 speedup (vs ideal 4) scaling from 4,096 to 16,384 processors using octree encodings [S2].
    *   Proteus: 22 speedup (vs ideal 32) for 32 processors [S2].
    *   Better scalability than Lacroute's method (3.6 vs 12.5 speedup relative to ideal, though direct comparison is limited by hardware differences) [S2].
*   **Strengths:** High fidelity, one-pass resampling avoids aliasing, no offline preprocessing for gradients, supports arbitrary view directions, large datasets, and high-order filters [S1, unofficial][S2].
*   **Limitations:** Requires massive parallelism (thousands to millions of processors for full voxel-per-processor mapping, though virtualization helps) [S1, unofficial]. Numerical instability in $\tan()$ requires careful decomposition [S2].

## Background
Permutation warping was developed by Craig M. Wittenbrink at Hewlett-Packard Laboratories [S2]. It was introduced as an extension to parallel volume rendering techniques to address the shortcomings of slow preprocessing and inaccurate resampling in methods like Shear Warp, EM-Cube, Vizard, and 3D texture mapping [S2]. The algorithm is asymptotically time and space optimal for resampling on the EREW PRAM [S2]. It has been implemented on MasPar MP-2 (SIMD) and Proteus (MIMD) architectures [S2]. The PermWeb software architecture was also developed to provide remote volume rendering access via WWW [S1, unofficial][S2].

## Sources
[S1] Perm Web: remote parallel and distributed volume visualization, https://doi.org/10.2172/642523, fetched 2026-10-26 (unofficial)
[S2] Extensions to permutation warping for parallel volume rendering, https://www.sciencedirect.com/science/article/pii/S0167819198000635, fetched 2026-12-26

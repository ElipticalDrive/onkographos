# Normal Consistency

Also called: Mean Cosine Error

## Overview
Normal Consistency (NC) is a metric for 3D surface reconstruction measuring consistency between estimated and ground truth surface normals [S1]. It quantifies the angular deviation between exact and estimated normals by averaging the angle or cosine difference across sampled points [S2].

## How it works
**Inputs and Outputs:**
- **Inputs:** A set of $N$ surface points. For each point $i$, the estimated normal vector $\mathbf{n}_i$ (or $N_i$) and the ground-truth normal vector $\mathbf{n}_i^*$ (or $N_i^*$) [S1].
- **Output:** A scalar value representing the average angular error, typically expressed as a percentage or in radians/degrees [S1, S2].

**Data Structures:**
- Two arrays or lists of 3D vectors: `estimated_normals` of size $N$ and `ground_truth_normals` of size $N$ [G].
- Each vector is a 3-tuple of floats $(x, y, z)$ [G].

**Formulas:**
There are two common formulations found in literature, which differ in their normalization and range:

1.  **Percentage-based NC [S1]:**
    $$ \text{NC} = \frac{1}{N} \sum_{i=1}^N (1 - \cos(N_i, N_i^*)) \times 100\% $$
    Where $N_i, N_i^*$ are estimated and ground truth surface normals for the $i$-th point, $\cos(N_i, N_i^*)$ is the cosine similarity between the vectors, and $N$ is the number of points [S1]. This formulation yields a value between 0% (perfect match) and 200% (opposite normals) [G].

2.  **Mean Cosine Error (MCE) [S2]:**
    $$ \text{MCE} = \frac{1}{N} \sum_{i=1}^N \cos^{-1} (\mathbf{n}_i \cdot \hat{\mathbf{n}}_i) $$
    Where $\mathbf{n}_i$ is the exact normal and $\hat{\mathbf{n}}_i$ is the estimated normal at point $i$ [S2]. This yields the average angle in radians between the vectors [G]. Note that $\mathbf{n}_i \cdot \hat{\mathbf{n}}_i$ assumes normalized vectors [G].

**Parameters:**
- $N$: The number of points on the surface. The normalization term $1/N$ ensures the metric is independent of the number of points on the surface [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def calculate_normal_consistency(estimated_normals, ground_truth_normals):
    """
    Calculates Normal Consistency (NC) as defined in [S1].
    
    Args:
        estimated_normals: List of 3D vectors (x, y, z) representing estimated normals.
        ground_truth_normals: List of 3D vectors (x, y, z) representing ground truth normals.
        
    Returns:
        float: The NC score as a percentage.
    """
    n = len(estimated_normals)
    if n == 0:
        return 0.0
    
    total_error = 0.0
    valid_count = 0
    
    for i in range(n):
        e_n = estimated_normals[i]
        g_n = ground_truth_normals[i]
        
        # Calculate dot product
        dot_product = e_n[0]*g_n[0] + e_n[1]*g_n[1] + e_n[2]*g_n[2]
        
        # Calculate magnitudes
        mag_e = math.sqrt(e_n[0]**2 + e_n[1]**2 + e_n[2]**2)
        mag_g = math.sqrt(g_n[0]**2 + g_n[1]**2 + g_n[2]**2)
        
        # Handle degenerate zero-length vectors [G]
        if mag_e == 0 or mag_g == 0:
            continue
            
        # Calculate cosine similarity
        cos_sim = dot_product / (mag_e * mag_g)
        
        # Clamp to [-1, 1] to handle floating point errors [G]
        cos_sim = max(-1.0, min(1.0, cos_sim))
        
        # Add to sum: (1 - cos_sim)
        total_error += (1.0 - cos_sim)
        valid_count += 1
        
    # Average and convert to percentage
    if valid_count == 0:
        return 0.0
    nc_score = (total_error / valid_count) * 100.0
    return nc_score

def calculate_mean_cosine_error(estimated_normals, ground_truth_normals):
    """
    Calculates Mean Cosine Error (MCE) as defined in [S2].
    
    Args:
        estimated_normals: List of 3D vectors (x, y, z).
        ground_truth_normals: List of 3D vectors (x, y, z).
        
    Returns:
        float: The MCE score in radians.
    """
    n = len(estimated_normals)
    if n == 0:
        return 0.0
    
    total_angle = 0.0
    valid_count = 0
    
    for i in range(n):
        e_n = estimated_normals[i]
        g_n = ground_truth_normals[i]
        
        # Calculate dot product
        dot_product = e_n[0]*g_n[0] + e_n[1]*g_n[1] + e_n[2]*g_n[2]
        
        # Calculate magnitudes
        mag_e = math.sqrt(e_n[0]**2 + e_n[1]**2 + e_n[2]**2)
        mag_g = math.sqrt(g_n[0]**2 + g_n[1]**2 + g_n[2]**2)
        
        if mag_e == 0 or mag_g == 0:
            continue
            
        cos_sim = dot_product / (mag_e * mag_g)
        cos_sim = max(-1.0, min(1.0, cos_sim))
        
        # Calculate angle in radians
        angle = math.acos(cos_sim)
        total_angle += angle
        valid_count += 1
        
    if valid_count == 0:
        return 0.0
    return total_angle / valid_count
```

**Edge Cases and Pitfalls:**
- **Vector Normalization:** The formulas assume unit vectors [G]. If inputs are not normalized, magnitudes must be computed as shown in the pseudocode [G].
- **Sign Ambiguity:** In some contexts (e.g., unoriented normals), the absolute value of the dot product is used before the arccosine to treat opposite normals as similar [G]. The standard definitions in [S1] and [S2] do not explicitly include the absolute value, implying oriented normals are expected.
- **Degenerate Points:** Points with zero-length normals (e.g., from invalid SDF gradients) should be excluded or handled to avoid division by zero [G].

## Subtopics

### [Angular Normal Error Metric](13243-angular-normal-error-metric.md)
The Angular Normal Error Metric quantifies surface orientation accuracy by comparing ground-truth mesh normals with network-computed SDF gradients at sampled surface points. It is distinct from distance-based metrics because it detects orientation mismatches (e.g., parallel surfaces with different normals) that distance analysis may miss.

### RMSE Normal Error
Root Mean Square Error of the normal angle. Defined as $\sqrt{\frac{1}{n} \sum_{i=1}^n (\cos^{-1}(\frac{|\mathbf{n}_i \cdot \mathbf{n}_i^*|}{\|\mathbf{n}_i\| \|\mathbf{n}_i^*\|}))^2}$, where $\mathbf{n}$ and $\mathbf{n}^*$ are predicted and ground truth normals [S3].

### Prop 30 deg
The proportion of points where the angle between predicted and ground truth normals is less than 30 degrees. Defined as $\frac{1}{n} \sum_{i=1}^n \mathbb{I}(\cos^{-1}(\frac{|\mathbf{n}_i \cdot \mathbf{n}_i^*|}{\|\mathbf{n}_i\| \|\mathbf{n}_i^*\|}) < 30^\circ)$ [S3].

## Operating characteristics
- **Time Complexity:** $O(N)$, where $N$ is the number of surface points [G]. The calculation involves a single pass over the points with constant-time vector operations [G].
- **Memory Complexity:** $O(N)$ to store the normal vectors [G].
- **Strengths:** Directly measures geometric orientation accuracy [S1, S2]. It is sensitive to surface smoothness and orientation consistency [G].
- **Limitations:** It does not measure spatial accuracy (distance) [G]. It is sensitive to the orientation (sign) of the normals; flipped normals will result in high error unless absolute values are used [G].
- **When to use:** When evaluating the quality of surface orientation in 3D reconstruction, particularly for mesh-based or implicit surface methods where gradient accuracy is key [G].

## Background
Normal Consistency was introduced as a standard metric for evaluating 3D surface reconstruction tasks, often used in conjunction with Chamfer Distance [S1]. The Mean Cosine Error (MCE) variant was specifically highlighted in the context of comparing gradient estimation methods for volume rendering on unstructured meshes, where it served to quantify the accuracy of gradient reconstruction [S2]. It is widely used in neural implicit surface learning and depth/normal map evaluation [S3].

## Sources
[S1] Self-Supervised Dual Contouring, https://doi.org/10.1109/cvpr52733.2024.00448, fetched 2026-10-26
[S2] A Comparison of Gradient Estimation Methods for Volume Rendering on Unstructured Meshes, https://www.computer.org/csdl/journal/tg/2011/03/ttg2011030305/13rRUx0xPi5, fetched 2026-11-01
[S3] HelixSurf: A Robust and Efficient Neural Implicit Surface Learning of Indoor Scenes with Iterative Intertwined Regularization, https://arxiv.org/abs/2302.14340v2, fetched 2026-10-26

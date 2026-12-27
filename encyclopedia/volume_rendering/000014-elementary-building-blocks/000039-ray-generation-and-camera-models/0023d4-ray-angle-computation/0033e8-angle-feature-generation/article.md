# Angle Feature Generation
## Overview
Angle Feature Generation creates features based on the angular relationship between rays and camera positions for multi-view stereo rendering [S1, unofficial]. It builds on [Ray Angle Computation](3156-ray-angle-computation.md) by converting angular differences into explicit feature vectors [S1, unofficial].
## How it works
**Inputs and Outputs:**
- Input: Camera positions, ray points, and ray directions [S1, unofficial].
- Output: Computed angle features (dot products) [S1, unofficial].

**Data Structures:**
- Feature values: Scalar dot products between computed direction vectors and ray directions [S1, unofficial].
- Direction vectors: Vectors from camera centers to ray points [S1, unofficial].

**Steps:**
1. **Compute Directions:** Determine the direction vectors from each camera center to the ray point [S1, unofficial].
2. **Compute Dot Products:** Calculate the dot product between each computed direction vector and the corresponding ray direction to obtain the angle features [S1, unofficial]. The angle feature $f$ is given by:
   $$ f = \mathbf{v} \cdot \mathbf{d}_{\text{ray}} $$
   where $\mathbf{v} = \mathbf{P} - \mathbf{C}$ is the direction from camera center $\mathbf{C}$ to ray point $\mathbf{P}$, and $\mathbf{d}_{\text{ray}}$ is the ray direction [S1, unofficial].

**Parameters:**
- Not given in the sources.

**Edge Cases and Pitfalls:**
- **Zero-length rays:** If the point coincides with a camera center, the direction is undefined; guard against division by zero [G].
- **Precision:** Dot products are sensitive to floating-point precision; ensure directions are normalized if required by the downstream model [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def gen_angle_feature(cam_positions, ray_point, ray_directions):
    """
    Compute angle features based on dot products between camera-to-point directions and ray directions.
    
    Args:
        cam_positions: (N, 3) tensor, camera positions in world space
        ray_point: (3,) tensor, 3D point in world space
        ray_directions: (N, 3) tensor, ray directions corresponding to each camera
        
    Returns:
        features: (N,) tensor, angle features (dot products)
    """
    # Step 1: Compute directions from camera centers to ray points
    directions = ray_point - cam_positions  # (N, 3)
    
    # Step 2: Compute the dot product between these directions and ray directions
    features = torch.sum(directions * ray_directions, dim=1)  # (N,)
    
    return features
```
## Subtopics

### Direction Feature Generation
Generates features based on the direction of rays in the reference camera coordinate system [S1, unofficial]. It sets itself apart by transforming ray directions using the world-to-camera rotation matrix rather than computing dot products between multiple rays [S1, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
- Time: Not given in the sources.
- Memory: Not given in the sources.
**Measured Performance:**
- Not given in the sources.
**Scaling:**
- Not given in the sources.
**Strengths and Limitations:**
- Strengths: Not given in the sources.
- Limitations: Not given in the sources.
**When to Use:**
- Not given in the sources.
## Background
Originated in the context of multi-view stereo rendering [S1, unofficial].
## Sources
[S1] Xharlie/pointnerf, https://github.com/Xharlie/pointnerf, fetched 2026-10-26 (unofficial)

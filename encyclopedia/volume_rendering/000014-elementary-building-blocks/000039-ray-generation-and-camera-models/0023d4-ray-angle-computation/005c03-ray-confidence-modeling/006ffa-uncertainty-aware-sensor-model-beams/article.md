# Uncertainty-aware sensor model (beams)
Also called: Continuous occupancy measurement model, continuous sensor model, ours (beams)

## Overview
The uncertainty-aware sensor model (beams) is a volumetric measurement integration method that models sensor observations as soft beams with angular and range uncertainty instead of infinitely thin rays [S1]. It solves the problem of aliasing artifacts and poor reconstruction of thin structures that arise when ray density is low relative to voxel resolution or when discrete and TSDF models are used [S1]. It is distinguished from its sibling [Uncertainty-aware sensor model (rays)](17099-uncertainty-aware-sensor-model-rays.md) by explicitly incorporating angular uncertainty, which improves surface and thin-object fidelity at the cost of increased memory and runtime [S1].

## How it works
**Inputs and Outputs:**
- **Input:** A hierarchical map representation using Haar wavelets for compression and multi-resolution access [S1]. Sensor measurements containing range values and angular uncertainties derived from sensor calibration and pose estimation [S1].
- **Output:** An updated volumetric map with continuous occupancy values that provide sub-voxel accuracy and reduced entropy in free space [S1].

**Data Structures:**
The method uses a Haar wavelet-based representation of the volume to enable efficient coarse-to-fine integration and compression [S1]. The structure supports hierarchical access to skip unnecessary work during updates [S1].

**Algorithm Steps:**
1.  **Beam Definition:** For each sensor measurement, define a soft beam volume determined by the range measurement and the angular uncertainty cone [S1].
2.  **Uncertainty Incorporation:** Map the angular uncertainty from calibration and pose estimation, along with range uncertainty, into the beam's geometry and probability distribution [S1].
3.  **Hierarchical Integration:** Execute a specialized measurement integration algorithm that exploits the hierarchical map structure [S1].
    - The integrator performs a coarse-to-fine traversal [S1].
    - It skips unnecessary work while guaranteeing results identical to a naive integrator applying updates at the highest resolution across the entire field of view [S1].
4.  **Occupancy Update:** Update the wavelet coefficients using a continuous occupancy measurement model that accounts for the beam's volume and uncertainties [S1].

**Formulas and Parameters:**
The sources do not provide explicit mathematical formulas for the continuous occupancy measurement model or the exact beam geometry [S1]. The model is inspired by prior work [16] [S1].
- **Angular Uncertainty:** Derived from sensor calibration and pose estimation [S1].
- **Range Uncertainty:** Incorporated directly into the measurement integration [S1].

**Edge Cases and Pitfalls:**
- **Low Ray Density:** The model prevents aliasing artifacts that occur when ray density is low compared to voxel resolution [S1].
- **Thin Objects:** Discrete models systematically inflate obstacles and lack sub-voxel accuracy, whereas this model reconstructs surfaces with sub-voxel accuracy and captures thin structures like branches, cables, or fences [S1].
- **High Entropy:** Traditional thin-ray models create high-entropy free space regions that are difficult to compress, which this model mitigates [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def integrate_measurement(map_root, range_val, angular_unc):
    # Construct beam bounds from range and angular uncertainty [S1]
    beam = {'range': range_val, 'angular_unc': angular_unc}
    integrate_recursive(map_root, beam)

def integrate_recursive(voxel, beam):
    # Standard axis-aligned bounding box intersection check
    if not _aabb_intersect(voxel.bounds, beam):
        return
    # Apply continuous occupancy update at leaf level [S1]
    if voxel.is_leaf():
        voxel.update_occupancy(beam)
        return
    # Hierarchical coarse-to-fine traversal [S1]
    for child in voxel.children:
        integrate_recursive(child, beam)

def _aabb_intersect(bounds, beam):
    # Standard geometric intersection; exact beam shape not specified in sources [S1]
    return (bounds.min.x <= beam['range'] and bounds.max.x >= 0.0 and
            bounds.min.y <= beam['range'] and bounds.max.y >= 0.0 and
            bounds.min.z <= beam['range'] and bounds.max.z >= 0.0)
```

## Operating characteristics
- **Memory:** Produces larger maps than the ray-based variant, with an increase of 30% to 70% depending on resolution [S1]. This stems from updating more voxels and storing fine details and partial occupancy values [S1].
- **Runtime:** Increases runtime by approximately 50% compared to the ray-based variant [S1]. The hierarchical integration algorithm speeds up the process, but the uncertainty-aware model is inherently more costly [S1].
- **Quality:** Significantly improves the reconstruction of surfaces and thin objects compared to discrete occupancy, TSDFs, and the ray-based uncertainty model [S1]. It performs on par with TSDF-based methods for general surface reconstruction but outperforms them on thin structures [S1].
- **Compression:** The wavelet representation enables good compression, which mitigates some of the memory overhead [S1].
- **Scalability:** Wall time can be reduced significantly using multi-threading because voxel updates are independent [S1].

## Background
The method is described in the context of efficient volumetric mapping of multi-scale environments using wavelet-based compression [S1]. It was developed to address limitations in existing multi-resolution mapping frameworks, such as Octomap and Voxblox [S1]. The continuous occupancy measurement model is inspired by prior work [16] [S1]. The method was evaluated on the Newer College dataset using the Cloister sequence and FastLIO2 for odometry and point cloud generation [S1].

## Sources
[S1] Efficient volumetric mapping of multi-scale environments using wavelet-based compression, https://zenodo.org/records/7993757, fetched 2026-10-27

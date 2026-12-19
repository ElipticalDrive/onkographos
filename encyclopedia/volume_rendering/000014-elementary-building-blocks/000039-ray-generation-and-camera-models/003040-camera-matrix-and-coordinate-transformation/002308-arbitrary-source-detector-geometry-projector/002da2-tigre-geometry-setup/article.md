# TIGRE Geometry Setup

Also called: TIGRE Geometry Configuration, TIGRE Scanner Mode Setup

## Overview
TIGRE Geometry Setup configures a TIGRE geometry object from a configuration dictionary, setting detector, voxel, and offset parameters for cone or parallel beam modes [S1, unofficial]. It defines the spatial parameters for the projector, mapping 3D voxel coordinates to 2D detector pixels [G]. It differs from [ConeBeamGeometry](12312-conebeamgeometry.md) by providing a specific configuration interface for the TIGRE library ecosystem, and from [Arbitrary Source-Detector Geometry Projector](2975-arbitrary-source-detector-geometry-projector.md) by assuming a standard rigid scanner geometry rather than per-ray source-detector pairs [G].

## How it works
**Inputs and Outputs:**
- Input: `cfg` (dictionary containing scanner parameters) [S1, unofficial].
- Output: `geo` (geometry object with fields `DSD`, `DSO`, `nDetector`, `sDetector`, `dDetector`, `nVoxel`, `sVoxel`, `dVoxel`, `offset`) [S1, unofficial].

**Data Structures:**
The geometry object `geo` contains the following fields:
- `mode`: String, either `"parallel"` or `"cone"` [S1, unofficial].
- `DSD`: Float, Source-to-Detector distance [S1, unofficial].
- `DSO`: Float, Source-to-Origin distance [S1, unofficial].
- `nDetector`: Tuple `(N_u, N_v)`, number of detector pixels in u and v directions [S1, unofficial].
- `sDetector`: Tuple `(s_u, s_v)`, size of a single detector pixel in mm [S1, unofficial].
- `dDetector`: Tuple `(D_u, D_v)`, total detector size in mm, where $D_u = N_u \times s_u$ and $D_v = N_v \times s_v$ [G].
- `nVoxel`: Tuple $(N_x, N_y, N_z)$, number of voxels in x, y, z directions [S1, unofficial].
- `sVoxel`: Tuple $(s_x, s_y, s_z)$, size of a single voxel in mm [S1, unofficial].
- `dVoxel`: Tuple $(D_x, D_y, D_z)$, total volume size in mm, where $D_x = N_x \times s_x$, etc. [G].
- `offset`: Tuple $(O_x, O_y, O_z)$, offset of the volume center from the origin [S1, unofficial].

**Steps:**
1. Initialize `geo` object based on `cfg["mode"]` (parallel or cone) [S1, unofficial].
2. Set `geo.DSD` from `cfg["DSD"]` and `geo.DSO` from `cfg["DSO"]` [S1, unofficial].
3. Set `geo.nDetector` from `cfg["nDetector"]` [S1, unofficial].
4. Set `geo.sDetector` from `cfg["sDetector"]` [S1, unofficial].
5. Calculate `geo.dDetector` as the element-wise product of `nDetector` and `sDetector` [S1, unofficial].
6. Set `geo.nVoxel` from `cfg["nVoxel"]` [S1, unofficial].
7. Set `geo.sVoxel` from `cfg["sVoxel"]` [S1, unofficial].
8. Calculate `geo.dVoxel` as the element-wise product of `nVoxel` and `sVoxel` [S1, unofficial].
9. Set `geo.offset` from `cfg["offset"]` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def setup_tigre_geometry(cfg):
    """
    Configures TIGRE geometry from a dictionary.
    cfg keys: mode, DSD, DSO, nDetector, sDetector, nVoxel, sVoxel, offset
    """
    geo = {}
    
    # 1. Set mode
    geo['mode'] = cfg['mode']
    
    # 2. Set distances
    geo['DSD'] = cfg['DSD']
    geo['DSO'] = cfg['DSO']
    
    # 3. Set detector parameters
    geo['nDetector'] = cfg['nDetector']
    geo['sDetector'] = cfg['sDetector']
    
    # 4. Calculate total detector size
    geo['dDetector'] = (
        geo['nDetector'][0] * geo['sDetector'][0],
        geo['nDetector'][1] * geo['sDetector'][1]
    )
    
    # 5. Set voxel parameters
    geo['nVoxel'] = cfg['nVoxel']
    geo['sVoxel'] = cfg['sVoxel']
    
    # 6. Calculate total volume size
    geo['dVoxel'] = (
        geo['nVoxel'][0] * geo['sVoxel'][0],
        geo['nVoxel'][1] * geo['sVoxel'][1],
        geo['nVoxel'][2] * geo['sVoxel'][2]
    )
    
    # 7. Set offset
    geo['offset'] = cfg['offset']
    
    return geo
```

**Parameters:**
- `cfg["mode"]`: Scanner mode, either `"parallel"` or `"cone"` [S1, unofficial].
- `cfg["accuracy"]`: Accuracy setting for forward projection [S1, unofficial].
- `cfg["filter"]`: Reconstruction filter type [S1, unofficial].

**Edge Cases:**
- If `mode` is `"parallel"`, `DSD` and `DSO` may be ignored or set to infinity depending on the specific TIGRE implementation version [G].
- Mismatch between `nDetector`/`sDetector` and `dDetector` if `dDetector` is explicitly provided and inconsistent [G].

## Subtopics

### [TIGRE DRR Generation](7212-tigre-drr-generation.md)
TIGRE DRR Generation converts 3D Computed Tomography (CT) volumes into 2D Digitally Reconstructed Radiographs (DRR) by simulating X-ray projection through the volume. This method addresses the scarcity of paired clinical datasets (2D X-ray and 3D CT acquired simultaneously) by synthetically generating 2D projections from existing 3D volumes, enabling the training of neural networks for tasks such as single-X-ray-to-3D-CT reconstruction. It differs from standard volume rendering by explicitly targeting the physics of X-ray attenuation for medical imaging applications and relying on external projection tools for geometric consistency.

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.

## Background
The TIGRE (Tomographic Iterative GPU-based Reconstruction Toolbox) library is a widely used tool for CT reconstruction [G]. The geometry setup is a fundamental component that defines the scanner parameters for the projector and backprojector operators [G]. It is commonly used in medical imaging research for simulating projections and reconstructing volumes [G].

## Sources
[S1] wskingdom/DGR, https://github.com/wskingdom/DGR, fetched 2026-10-26 (unofficial)

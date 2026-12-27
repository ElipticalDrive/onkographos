# Volume Geometry Transformations

Also called: Spatial attribute modification, VolumeGeometry methods, multiply, reshape, translate, untranslate

## Overview
Volume Geometry Transformations modify the spatial attributes (position, size, shape) of a 3D volume geometry while preserving the underlying voxel grid topology, except for `reshape` which changes the grid dimensions [S1, unofficial]. This method solves the problem of adjusting volumetric data for alignment or geometric manipulation without altering the discrete voxel grid structure itself [S1, unofficial].

## How it works
The method operates on a `VolumeGeometry` object defined by its `shape` (number of voxels per axis), `pos` (position coordinates), and `size` (physical dimensions of the bounding box) [S1, unofficial]. The transformations are applied to these attributes to produce a new `VolumeGeometry` instance [S1, unofficial].

### Inputs and Outputs
- **Input**: A `VolumeGeometry` object with attributes `shape` (tuple of integers), `pos` (tuple of coordinates where `pos[0]` serves as the base position vector), and `size` (tuple of floats representing physical extent) [S1, unofficial].
- **Output**: A new `VolumeGeometry` object with updated attributes [S1, unofficial].

### Data Structures
The `VolumeGeometry` is assumed to have the following layout:
- `shape`: tuple of integers representing voxel counts per axis [S1, unofficial].
- `pos`: tuple of coordinates, with `pos[0]` used as the reference position vector [S1, unofficial].
- `size`: tuple of floats representing physical dimensions along each axis [S1, unofficial].

### Steps and Formulas

#### 1. Translate
Shifts the volume geometry by a translation vector $t$ [S1, unofficial].
- **Formula**: $pos_{new} = pos_{old} + t$ (element-wise addition on `pos[0]`) [S1, unofficial].
- **Pseudocode**:
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def translate(self, t):
    new_pos = tuple(p + t_val for p, t_val in zip(self.pos[0], t))
    return VolumeGeometry(shape=self.shape, pos=new_pos, size=self.size)
```

#### 2. Scale
Changes the physical size of the volume geometry by a scale factor $s$, keeping the position unchanged [S1, unofficial].
- **Formula**: $size_{new} = size_{old} \times s$ [S1, unofficial].
- **Pseudocode**:
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def scale(self, scale):
    new_size = tuple(a * b for a, b in zip(scale, self.size))
    return VolumeGeometry(shape=self.shape, pos=self.pos[0], size=new_size)
```

#### 3. Multiply
Scales the volume geometry and adjusts the position such that the geometry is scaled relative to the origin [S1, unofficial]. This is equivalent to scaling the size and the position coordinates [S1, unofficial].
- **Formula**: $size_{new} = size_{old} \times s$, $pos_{new} = pos_{old} \times s$ [S1, unofficial].
- **Pseudocode**:
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def multiply(self, scale):
    new_size = tuple(a * b for a, b in zip(scale, self.size))
    new_pos = tuple(a * b for a, b in zip(scale, self.pos[0]))
    return VolumeGeometry(shape=self.shape, pos=new_pos, size=new_size)
```

#### 4. With Voxel Size
Recalculates the grid shape and size to fit a target voxel size, centering the volume on the origin [S1, unofficial].
- **Formula**: 
  - $shape_{new} = \lfloor size_{old} / voxel\_size \rfloor$ [S1, unofficial].
  - $size_{new} = shape_{new} \times voxel\_size$ [S1, unofficial].
- **Pseudocode**:
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def with_voxel_size(self, voxel_size):
    if not hasattr(voxel_size, '__len__'):
        voxel_size = (voxel_size, voxel_size, voxel_size)
    new_shape = tuple(int(s / v) for s, v in zip(self.size, voxel_size))
    new_size = tuple(n * v for n, v in zip(new_shape, voxel_size))
    return VolumeGeometry(shape=new_shape, pos=self.pos[0], size=new_size)
```

#### 5. Reshape
Changes the grid dimensions (number of voxels) while keeping the physical size and position unchanged [S1, unofficial].
- **Formula**: $shape_{new} = new\_shape$ [S1, unofficial].
- **Pseudocode**:
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def reshape(self, new_shape):
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape, new_shape)
    return VolumeGeometry(shape=new_shape, pos=self.pos[0], size=self.size)
```

#### 6. Right Multiply (`__rmul__`)
Handles multiplication by a `Transform` object [S1, unofficial].
- **Logic**:
  1. If the `Transform` has `num_steps == 1`:
     - Extract translation $t = matrix[0, :3, 3]$ [S1, unofficial].
     - Extract scale $s = |matrix[0].diagonal()[:3]|$ [S1, unofficial].
     - Construct a temporary transform $T = translate(t) \times scale(s)$ [S1, unofficial].
     - If $T$ equals the original transform, return `self.multiply(scale).translate(translation)` [S1, unofficial].
     - Otherwise, warn and convert to `VolumeVectorGeometry` via `other * self.to_vec()` [S1, unofficial].
  2. If `num_steps != 1`, the behavior is not explicitly detailed in the provided notes [S1, unofficial].
- **Pseudocode**:
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def __rmul__(self, other):
    if hasattr(other, 'num_steps') and other.num_steps == 1:
        translation = other.matrix[0, :3, 3]
        scale = abs(other.matrix[0].diagonal()[:3])
        T = self.translate(translation) * self.scale(scale)
        if T == other:
            return self.multiply(scale).translate(translation)
        else:
            import warnings
            warnings.warn("Transform mismatch, converting to VolumeVectorGeometry")
            return other * self.to_vec()
```

### Parameters
- **voxel_size**: Target voxel dimension used to recalculate grid shape [S1, unofficial].
- **new_shape**: Target grid dimensions for reshape, accepting a single integer or a 3-tuple of integers [S1, unofficial].

### Edge Cases and Pitfalls
- **Negative Scaling**: The `__rmul__` method uses `abs()` on the matrix diagonal to extract scale because the underlying scale function throws an error on negative values [S1, unofficial]. This masks negative scaling, potentially altering geometry orientation if the original transform included reflection [S1, unofficial].
- **Precision**: When calculating `new_shape` in `with_voxel_size`, integer truncation (rounding down) may result in a volume that does not exactly fill the original physical space, potentially leaving empty voxels or cutting off data at the boundaries [S1, unofficial].
- **Centering**: The `with_voxel_size` documentation states the resulting volume is centered on the origin, but the implementation retains `self.pos[0]` [S1, unofficial].

## Subtopics

### [Rotation](19376-rotation.md)
Rotation modifies the spatial orientation of a 3D volume geometry by applying angular transformations to voxel coordinates. It solves the problem of reorienting volumetric data for alignment or geometric manipulation while preserving the underlying voxel grid topology.

### [MulAdd Grid Transform](23715-muladd-grid-transform.md)
The MulAdd Grid Transform applies a linear scaling and offset operation to every voxel in a volume grid, computing $out = src \times scale + offset$. It modifies the scalar data values while preserving the underlying grid topology, unlike spatial transformations that alter geometric coordinates.

### Volume Unbending
Straightens a map near a path formed by atoms/bonds, mapping the path to the Z-axis of the result [S2]. Steps: Fit a cubic spline through the path points defined by `path-spec` [S2]. Interpolate the input volume values on planes perpendicular to the splined path [S2]. Map the path to the Z-axis of the new map [S2]. Map the existing volume's Y-axis (default) to the new map's Y-axis, as specified by `yaxis` [S2]. Parameters: `gridSpacing s` sets the separation between grid points in the new map, defaulting to the minimum spacing along the three axes of the input map [S2]. `xsize xs` and `ysize ys` set the X and Y dimensions of the new map in physical units (Å), defaulting to 10 times the new grid spacing [S2].

### Axis Permutation
Rearranges the grid axes to a specified permutation order [S2]. Supports any of the 6 ordered combinations of x, y, z, with the original order being xyz [S2]. Steps: Reverse data planes along a specified axis, defaulting to z [S2]. Parameters: `axis` accepts x, y, z, xy, yz, or xyz [S2].

## Operating characteristics
Time and memory complexity are not given in the sources [S1, unofficial]. Strengths include efficient modification of volume metadata without data movement and preservation of voxel topology [S1, unofficial]. Limitations include the inability to handle complex deformations like unbending or rotation directly within the basic `VolumeGeometry` methods [S1, unofficial]. Use when adjusting physical dimensions or position for alignment or projection [S1, unofficial].

## Background
The `VolumeGeometry` class and its transformation methods originate from the `tomosipo` library, a Python library for tomographic reconstruction [S1, unofficial]. These methods provide a high-level interface for managing geometric properties of volumes in tomographic operators [S1, unofficial]. The `volume unbend` and `axis permutation` commands originate from the ChimeraX software suite, used for structural biology visualization [S2].

## Sources
[S1] cicwi/tomosipo, https://github.com/cicwi/tomosipo, fetched 2026-10-26 (unofficial)
[S2] Command: volume, https://www.rbvi.ucsf.edu/chimerax/docs/user/commands/volume.html, fetched 2026-10-27

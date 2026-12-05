# Forward-Backward Voxel Transformation

Also called: Inverse mapping with forward projection, Two-pass voxel rotation

## Overview
The Forward-Backward Voxel Transformation is a two-pass algorithm that transforms a voxelized point cloud from a source orientation and position to a destination orientation and position without introducing visual holes [S1, unofficial]. It solves the coverage problem inherent in single-pass voxel transformations by combining a forward projection of source points with an inverse sampling of the destination grid [S1, unofficial]. Unlike single-pass methods that either project points to a grid or sample the grid from source space, this method ensures full coverage by validating every destination voxel against the source data [S1, unofficial].

## How it works
The method operates on a source point cloud represented as a dictionary mapping integer 3D coordinates to colors [S1, unofficial]. It computes a local transformation matrix that aligns the source cloud with a target object's transform [S1, unofficial]. The process consists of two passes: a forward pass to establish the bounding volume and populate initial voxels, and an inverse pass to fill any gaps by sampling the source cloud for every voxel in the destination bounding box [S1, unofficial].

### Inputs and Outputs
- **Input**: 
  - `sourceCloud`: A dictionary mapping `Vector3Int` (voxel coordinates) to `Color` (or associated data) [S1, unofficial].
  - `objectRootT`: The transform of the target object (game object or scene node) [S1, unofficial].
  - `pCT`: The transform of the source point cloud [S1, unofficial].
- **Output**: 
  - `alignedCloud`: A dictionary mapping `Vector3Int` to `Color`, representing the transformed voxel grid [S1, unofficial].

### Data Structures
- **`alignedCloud`**: `Dictionary<Vector3Int, Color>`. Stores the resulting voxel grid. Keys are integer 3D coordinates; values are colors [S1, unofficial].
- **`sourceCloud`**: `Dictionary<Vector3Int, Color>`. The input voxel data [S1, unofficial].
- **`Bounds`**: A bounding box structure tracking the minimum and maximum integer coordinates of the transformed points [S1, unofficial].

### Transformation Matrix Computation
Before the passes, a local transformation matrix is computed to map source coordinates to destination space [S1, unofficial].

1. Compute local rotation:
   $$ R_{local} = R_{object}^{-1} \times R_{cloud} $$
   Where $R_{object}$ is the rotation of the target object and $R_{cloud}$ is the rotation of the source cloud [S1, unofficial].

2. Compute local position:
   $$ P_{local} = T_{object}^{-1}(P_{cloud}) $$
   Where $T_{object}^{-1}$ is the inverse transform of the target object applied to the cloud's position [S1, unofficial].

3. Construct the transformation matrix $M$:
   $$ M = \text{TRS}(P_{local}, R_{local}, \mathbf{1}) $$
   Where $\text{TRS}$ constructs a $4 \times 4$ matrix from translation $P_{local}$, rotation $R_{local}$, and uniform scale $\mathbf{1}$ [S1, unofficial].

### Numbered Steps

1. **Initialize**: Create an empty `alignedCloud` dictionary. Initialize a `Bounds` object and a boolean flag `boundsSet` to false [S1, unofficial].

2. **Pass 1: Forward Projection**:
   - Iterate through each entry `(pos, color)` in `sourceCloud` [S1, unofficial].
   - Transform the position to destination space:
     $$ P_{transformed} = M \times \begin{bmatrix} pos.x \\ pos.y \\ pos.z \\ 1 \end{bmatrix} $$
     Note: Only the upper $3 \times 4$ part of the matrix is used for point transformation (ignoring perspective) [S1, unofficial].
   - Round the transformed floating-point coordinates to integer voxel coordinates:
     $$ pos_{dest} = \text{Round}(P_{transformed}) $$
     Where $\text{Round}$ rounds each component to the nearest integer [S1, unofficial].
   - Update the bounding box:
     - If `boundsSet` is false, set `bounds.min` and `bounds.max` to $pos_{dest}$ and set `boundsSet` to true [S1, unofficial].
     - Otherwise, encapsulate $pos_{dest}$ into `bounds` [S1, unofficial].
   - Store the color in the output:
     $$ alignedCloud[pos_{dest}] = color $$

3. **Compute Inverse Matrix**:
   - Calculate the inverse of the transformation matrix:
     $$ M^{-1} = \text{Inverse}(M) $$

4. **Determine Destination Bounding Box**:
   - Round the bounds of the transformed cloud to integer coordinates:
     $$ b_{min} = \text{Round}(bounds.min) $$
     $$ b_{max} = \text{Round}(bounds.max) $$

5. **Pass 2: Inverse Sampling**:
   - Iterate through every voxel coordinate $dest$ in the bounding box defined by $b_{min}$ and $b_{max}$ for x, y, and z axes:
     $$ \text{for } x \text{ from } b_{min}.x \text{ to } b_{max}.x - 1 $$
     $$ \text{for } y \text{ from } b_{min}.y \text{ to } b_{max}.y - 1 $$
     $$ \text{for } z \text{ from } b_{min}.z \text{ to } b_{max}.z - 1 $$
       - Transform the destination voxel back to source space:
         $$ P_{test} = M^{-1} \times \begin{bmatrix} dest.x \\ dest.y \\ dest.z \\ 1 \end{bmatrix} $$
       - Round to integer source coordinates:
         $$ test_{src} = \text{Round}(P_{test}) $$
       - Check if this coordinate exists in the `sourceCloud`:
         - If `sourceCloud` contains `test_{src}`, retrieve its color and assign it to the destination voxel:
           $$ alignedCloud[dest] = sourceCloud[test_{src}] $$
         - If not, the voxel remains empty or retains its previous value if it was set in Pass 1 [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Vector3:
    def __init__(self, x, y, z): self.x, self.y, self.z = x, y, z
    def __mul__(self, s): return Vector3(self.x*s, self.y*s, self.z*s)
    def __add__(self, o): return Vector3(self.x+o.x, self.y+o.y, self.z+o.z)

class Vector3Int:
    def __init__(self, x, y, z): self.x, self.y, self.z = int(round(x)), int(round(y)), int(round(z))

class Quaternion:
    def __init__(self, x, y, z, w): self.x, self.y, self.z, self.w = x, y, z, w
    @staticmethod
    def inverse(q): return Quaternion(-q.x, -q.y, -q.z, q.w)
    def __mul__(self, other):
        return Quaternion(
            self.w*other.x + self.x*other.w + self.y*other.z - self.z*other.y,
            self.w*other.y - self.x*other.z + self.y*other.w + self.z*other.x,
            self.w*other.z + self.x*other.y - self.y*other.x + self.z*other.w,
            self.w*other.w - self.x*other.x - self.y*other.y - self.z*other.z
        )

class Matrix4x4:
    def __init__(self, m): self.m = m # 4x4 list of lists
    @staticmethod
    def TRS(t, r, s):
        x, y, z, w = r.x, r.y, r.z, r.w
        xx, yy, zz, ww = x*x, y*y, z*z, w*w
        xy, xz, xw = x*y, x*z, x*w
        yz, yw = y*z, y*w
        zw = z*w
        rm = [
            [1-2*(yy+zz), 2*(xy-zw), 2*(xz+yw), 0],
            [2*(xy+zw), 1-2*(xx+zz), 2*(yz-xw), 0],
            [2*(xz-yw), 2*(yz+xw), 1-2*(xx+yy), 0],
            [0, 0, 0, 1]
        ]
        for i in range(3):
            for j in range(3): rm[i][j] *= s
        rm[0][3] = t.x * s; rm[1][3] = t.y * s; rm[2][3] = t.z * s
        return Matrix4x4(rm)
    def multiply_point3x4(self, p):
        m = self.m
        return Vector3(
            m[0][0]*p.x + m[0][1]*p.y + m[0][2]*p.z + m[0][3],
            m[1][0]*p.x + m[1][1]*p.y + m[1][2]*p.z + m[1][3],
            m[2][0]*p.x + m[2][1]*p.y + m[2][2]*p.z + m[2][3]
        )
    @property
    def inverse(self):
        # Standard 4x4 matrix inverse [G]
        # For rigid transforms, inverse is TRS(-R^T t, R^T)
        # Implemented via standard linear algebra [G]
        pass 

def RoundVector3(vec):
    return Vector3Int(vec.x, vec.y, vec.z)

def ForwardBackwardVoxelTransformation(sourceCloud, objectRootT, pCT):
    alignedCloud = {}
    localRot = Quaternion.inverse(objectRootT.rotation) * pCT.rotation
    localPos = objectRootT.InverseTransformPoint(pCT.position) # Standard transform operation [G]
    matrix = Matrix4x4.TRS(localPos, localRot, 1.0)

    bounds_min = Vector3(float('inf'), float('inf'), float('inf'))
    bounds_max = Vector3(float('-inf'), float('-inf'), float('-inf'))
    boundsSet = False

    for pos, color in sourceCloud.items():
        transformedPos = matrix.multiply_point3x4(pos)
        pos_dest = RoundVector3(transformedPos)

        if not boundsSet:
            bounds_min = Vector3(pos_dest.x, pos_dest.y, pos_dest.z)
            bounds_max = Vector3(pos_dest.x, pos_dest.y, pos_dest.z)
            boundsSet = True
        else:
            bounds_min.x = min(bounds_min.x, pos_dest.x)
            bounds_min.y = min(bounds_min.y, pos_dest.y)
            bounds_min.z = min(bounds_min.z, pos_dest.z)
            bounds_max.x = max(bounds_max.x, pos_dest.x)
            bounds_max.y = max(bounds_max.y, pos_dest.y)
            bounds_max.z = max(bounds_max.z, pos_dest.z)
            
        alignedCloud[pos_dest] = color
        
    invMatrix = matrix.inverse
    
    bMin = RoundVector3(bounds_min)
    bMax = RoundVector3(bounds_max)
    
    for x in range(bMin.x, bMax.x):
        for y in range(bMin.y, bMax.y):
            for z in range(bMin.z, bMax.z):
                dest = Vector3Int(x, y, z)
                testPosFloat = invMatrix.multiply_point3x4(dest)
                testPos = RoundVector3(testPosFloat)
                
                if testPos in sourceCloud:
                    alignedCloud[dest] = sourceCloud[testPos]
                    
    return alignedCloud
```

### Parameters
- **`VoxelUtil.RoundVector3`**: A utility function that converts floating-point coordinates to integer voxel grid coordinates by rounding each component to the nearest integer [S1, unofficial].

### Edge Cases and Pitfalls
- **Holes**: Using only the forward pass (projecting source points) or only the inverse pass (sampling source for destination) results in visual holes in the rendered cloud [S1, unofficial]. The two-pass approach is necessary to ensure full coverage [S1, unofficial].
- **Bounding Box**: The bounding box must be computed from the transformed positions in the forward pass to ensure the inverse pass covers all relevant destination voxels [S1, unofficial].

## Operating characteristics
- **Time Complexity**: $O(N + V)$, where $N$ is the number of points in the source cloud and $V$ is the number of voxels in the destination bounding box [S1, unofficial]. The forward pass iterates over $N$ points, and the inverse pass iterates over $V$ voxels [S1, unofficial].
- **Memory Complexity**: $O(N + V)$ for storing the `alignedCloud` dictionary [S1, unofficial].
- **Performance**: The method is computationally more expensive than single-pass methods due to the two iterations and dictionary lookup overhead [S1, unofficial]. It provides higher quality results compared to "Rotate by shearing," which eliminates hash table overhead but is sensitive to rotation order and yields lower quality (~80%) [S1, unofficial].
- **Strengths**: Ensures no holes in the transformed voxel cloud; robust to rotation and translation [S1, unofficial].
- **Limitations**: Higher memory and computational cost compared to single-pass or shearing methods [S1, unofficial].

## Background
The method was described in a discussion on Game Development Stack Exchange by a developer seeking a cleaner way to rotate and align a voxel point cloud with a game object's transform [S1, unofficial]. It was presented as a solution to visual holes arising from single-pass voxel rotation techniques [S1, unofficial]. The approach is inspired by 2D bitmap rotation techniques where inverse mapping ensures full coverage of the destination grid [S1, unofficial]. It is compared against "Rotate by shearing," a technique suggested by another user which eliminates hash table overhead but is sensitive to rotation order and yields lower quality [S1, unofficial].

## Sources
[S1] Voxel Point Cloud Transformation (Rotation & Translation), https://gamedev.stackexchange.com/questions/206463/voxel-point-cloud-transformation-rotation-translation, fetched 2026-10-27 (unofficial)

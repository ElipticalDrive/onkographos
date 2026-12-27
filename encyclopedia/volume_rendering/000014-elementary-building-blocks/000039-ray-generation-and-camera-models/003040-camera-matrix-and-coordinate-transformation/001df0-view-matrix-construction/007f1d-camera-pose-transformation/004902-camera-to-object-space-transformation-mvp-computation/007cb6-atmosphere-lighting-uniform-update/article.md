# Atmosphere Lighting Uniform Update

Also called: Atmosphere Lighting Pack

## Overview
This method updates the positional uniform buffer with the camera position and sun direction, transformed into the appropriate coordinate space and scaled by length units [S1, unofficial]. It ensures that the atmosphere shader receives correct lighting vectors and camera coordinates relative to the scene's scale and orientation [S1, unofficial].

## How it works
**Inputs:**
- `_viewMatrix`: The current model-view matrix.
- `_atmosphereData`: A data structure containing `sunDirection`, `lengthUnitInMeters`, and other atmospheric constants.
- `exposure`: A float member variable controlling sun intensity scaling.
- `transform`: A boolean or pointer indicating if a specific coordinate transformation is required.
- `_positional`: The uniform buffer object to be updated.

**Outputs:**
- Updated `_positional` uniform buffer containing `sunDirectionExp` and `cameraPos` [S1, unofficial].

**Data Structures:**
- `vsg::vec4`: A 4-component vector type. `directionExposure` uses x,y,z for direction and w for exposure.
- `vsg::dvec3`: A 3-component double-precision vector type.
- `_positional->value()`: The underlying data structure of the uniform buffer.
  - `sunDirectionExp`: A `vsg::vec4` field.
  - `cameraPos`: A `vsg::vec4` field.

**Steps:**
1. Retrieve the model-view matrix from `_viewMatrix` [S1, unofficial].
2. Calculate the eye direction (sun direction in view space) [S1, unofficial]:
   - If `transform` exists:
     - Extract the 3x3 rotation component from the model-view matrix [S1, unofficial].
     - Compute the inverse of this 3x3 rotation matrix [S1, unofficial].
     - Transform `_atmosphereData->sunDirection` by this inverse rotation [S1, unofficial].
     - Negate the result [S1, unofficial].
     - Normalize the vector [S1, unofficial].
   - Else:
     - Negate `_atmosphereData->sunDirection` [S1, unofficial].
     - Normalize the result [S1, unofficial].
   - Formula:
     $$ \text{eye\_direction} = -\frac{\mathbf{R}_{mv}^{-1} \cdot \text{sunDirection}}{\|\mathbf{R}_{mv}^{-1} \cdot \text{sunDirection}\|} \quad \text{if transform} $$
     $$ \text{eye\_direction} = -\frac{\text{sunDirection}}{\|\text{sunDirection}\|} \quad \text{else} $$
     Where $\mathbf{R}_{mv}$ is the upper-left 3x3 submatrix of the model-view matrix [S1, unofficial].
3. Create a `vsg::vec4` named `directionExposure` [S1, unofficial]:
   - $x, y, z$ components are set to the components of `eye_direction` [S1, unofficial].
   - $w$ component is set to $\text{exposure} \times 10^{-6}$ [S1, unofficial].
4. Assign `directionExposure` to `_positional->value().sunDirectionExp` [S1, unofficial].
5. Calculate the eye position (camera position in view space) [S1, unofficial]:
   - If `transform` exists:
     - Multiply the model-view matrix by a zero vector `vsg::dvec3(0, 0, 0)` [S1, unofficial].
     - Extract the x, y, z components of the result [S1, unofficial].
   - Else:
     - Extract the x, y, z components from the fourth column (translation part) of the model-view matrix (`mv[3].xyz`) [S1, unofficial].
   - Divide the resulting position vector by `_atmosphereData->lengthUnitInMeters` [S1, unofficial].
   - Formula:
     $$ \text{eye\_position} = \frac{\text{mv} \cdot \begin{bmatrix} 0 \\ 0 \\ 0 \\ 1 \end{bmatrix}_{xyz}}{\text{lengthUnitInMeters}} \quad \text{if transform} $$
     $$ \text{eye\_position} = \frac{\text{mv}_{3, xyz}}{\text{lengthUnitInMeters}} \quad \text{else} $$
6. Set `_positional->value().cameraPos` [S1, unofficial]:
   - $x, y, z$ components are set to the components of `eye_position` [S1, unofficial].
   - $w$ component is set to $0.0$ [S1, unofficial].
7. Mark `_positional` as dirty to indicate the uniform buffer has changed [S1, unofficial].
8. Call `vsg::ViewDependentState::pack()` to finalize the update [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def update_atmosphere_lighting_uniform(_viewMatrix, _atmosphereData, exposure, transform, _positional):
    mv = _viewMatrix
    
    # Step 2: Calculate eye direction
    if transform:
        # Extract 3x3 rotation matrix from mv (upper-left 3x3)
        R_mv = [[mv[i][j] for j in range(3)] for i in range(3)]
        # Compute inverse of 3x3 rotation matrix
        R_inv = inverse_3x3(R_mv)
        # Transform sun direction
        transformed_sun = mat_vec_mul(R_inv, _atmosphereData.sunDirection)
        # Negate and normalize
        eye_direction = neg_vec(normalize_vec(transformed_sun))
    else:
        # Negate and normalize original sun direction
        eye_direction = neg_vec(normalize_vec(_atmosphereData.sunDirection))
        
    # Step 3: Create directionExposure
    directionExposure = vec4(eye_direction[0], eye_direction[1], eye_direction[2], exposure * 1e-6)
    
    # Step 4: Assign to uniform buffer
    _positional.value.sunDirectionExp = directionExposure
    
    # Step 5: Calculate eye position
    if transform:
        # Multiply mv by zero vector (treated as homogeneous 4D vector)
        zero_vec = [0.0, 0.0, 0.0, 1.0]
        eye_position_vec = mat_vec_mul(mv, zero_vec)
        eye_position = vec3(eye_position_vec[0], eye_position_vec[1], eye_position_vec[2])
    else:
        # Extract translation part (4th column, index 3)
        eye_position = vec3(mv[3][0], mv[3][1], mv[3][2])
        
    # Divide by length unit
    inv_len = 1.0 / _atmosphereData.lengthUnitInMeters
    eye_position = vec3(eye_position[0] * inv_len, eye_position[1] * inv_len, eye_position[2] * inv_len)
    
    # Step 6: Set cameraPos
    _positional.value.cameraPos = vec4(eye_position[0], eye_position[1], eye_position[2], 0.0)
    
    # Step 7: Mark dirty
    _positional.mark_dirty()
    
    # Step 8: Pack state
    ViewDependentState.pack()

# Helper definitions
def inverse_3x3(M):
    inv_det = 1.0 / (M[0][0]*(M[1][1]*M[2][2]-M[1][2]*M[2][1]) - M[0][1]*(M[1][0]*M[2][2]-M[1][2]*M[2][0]) + M[0][2]*(M[1][0]*M[2][1]-M[1][1]*M[2][0]))
    return [[inv_det*(M[1][1]*M[2][2]-M[1][2]*M[2][1]), inv_det*(M[0][2]*M[2][1]-M[0][1]*M[2][2]), inv_det*(M[0][1]*M[1][2]-M[0][2]*M[1][1])],
            [inv_det*(M[1][2]*M[2][0]-M[1][0]*M[2][2]), inv_det*(M[0][0]*M[2][2]-M[0][2]*M[2][0]), inv_det*(M[0][2]*M[1][0]-M[0][0]*M[1][2])],
            [inv_det*(M[1][0]*M[2][1]-M[1][1]*M[2][0]), inv_det*(M[0][1]*M[2][0]-M[0][0]*M[2][1]), inv_det*(M[0][0]*M[1][1]-M[0][1]*M[1][0])]]

def mat_vec_mul(M, v):
    return [M[0][0]*v[0]+M[0][1]*v[1]+M[0][2]*v[2],
            M[1][0]*v[0]+M[1][1]*v[1]+M[1][2]*v[2],
            M[2][0]*v[0]+M[2][1]*v[1]+M[2][2]*v[2],
            M[3][0]*v[0]+M[3][1]*v[1]+M[3][2]*v[2]+v[3]]

def normalize_vec(v):
    mag = (v[0]**2 + v[1]**2 + v[2]**2)**0.5
    return [v[0]/mag, v[1]/mag, v[2]/mag]

def neg_vec(v):
    return [-v[0], -v[1], -v[2]]

class vec3:
    def __init__(self, x, y, z): self.x, self.y, self.z = x, y, z
    def __getitem__(self, i): return [self.x, self.y, self.z][i]
class vec4:
    def __init__(self, x, y, z, w): self.x, self.y, self.z, self.w = x, y, z, w
class ViewDependentState:
    @staticmethod
    def pack(): pass
```

**Parameters:**
- `exposure`: A float member variable used to scale the sun direction's w-component by $10^{-6}$ [S1, unofficial].
- `lengthUnitInMeters`: A member of `_atmosphereData` used to scale the camera position [S1, unofficial].

**Edge Cases and Pitfalls:**
- Degenerate Input: If `sunDirection` is zero, normalization will fail [S1, unofficial].

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] asafran/vsgAtmosphere, https://github.com/asafran/vsgAtmosphere, fetched 2026-11-08 (unofficial)

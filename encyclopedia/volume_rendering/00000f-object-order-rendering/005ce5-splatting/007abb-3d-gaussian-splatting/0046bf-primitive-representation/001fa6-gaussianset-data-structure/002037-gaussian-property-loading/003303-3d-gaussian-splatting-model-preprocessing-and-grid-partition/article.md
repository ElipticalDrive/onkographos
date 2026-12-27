# 3D Gaussian Splatting Model Preprocessing and Grid Partitioning

Also called: PLY Gaussian Loading with Fallbacks

## Overview
This method loads 3D Gaussian splat models from PLY files, transforms their properties into a target coordinate system, and partitions them into a spatial grid for efficient rendering and distributed processing [S1, unofficial]. It differs from basic PLY parsers by integrating coordinate conversion, property normalization, and grid-based spatial indexing in a single preprocessing pipeline [S1, unofficial].

## How it works
The method consists of two main phases: loading and transforming Gaussian properties from a PLY file, and partitioning the Gaussians into a spatial grid for distributed processing [S1, unofficial].

### Inputs and Outputs
**Inputs:**
- `FilePath`: Relative path to the PLY file within the project content directory [S1, unofficial].
- `PLY Data`: Binary or ASCII PLY file containing vertex attributes [S1, unofficial].

**Outputs:**
- `Partitioned Gaussians`: A set of Gaussians assigned to grid cells, with transformed properties (Position, Scale, Rotation, Color, Opacity, Harmonics) [S1, unofficial].
- `Grid Metadata`: Bounding box (`BoundsMin`, `BoundsMax`), `CellsPerEdge`, and directory structure for storage [S1, unofficial].

### Data Structures
The implementation uses a grid-based partitioning scheme [S1, unofficial].
- **Grid Cell Index**: Determined by mapping the Gaussian's mean position into a 3D integer grid [S1, unofficial].
- **Gaussian Properties Storage**:
  - **Position**: Stored as `FLinearColor` (R=x, G=-z, B=-y, A=0) after scaling by 100.0f and coordinate swap [S1, unofficial].
  - **Scale**: Stored as `FLinearColor` (R=exp(s0), G=exp(s2), B=exp(s1), A=0) [S1, unofficial].
  - **Rotation**: Stored as `FLinearColor` representing a quaternion (X, Y, Z, W) where X=Quat.X, Y=-Quat.Z, Z=-Quat.Y, W=Quat.W [S1, unofficial].
  - **Color/Opacity**: Stored as `FLinearColor` (R=BaseColor.R, G=BaseColor.G, B=BaseColor.B, A=ClampedOpacity) [S1, unofficial].
  - **Harmonics (L1)**: Stored in a texture-like structure `harmonicsL1TextureData` if higher-order harmonics exist [S1, unofficial].

### Step-by-Step Method

1. **File Path Construction and Validation**:
   - Construct the absolute file path: `AbsolutePath = ProjectContentDir + "Models/" + FilePath` [S1, unofficial].
   - Initialize a PLY reader and validate the file: check if `reader.valid()` is false [S1, unofficial].

2. **Header Parsing and Element Iteration**:
   - Iterate through PLY header elements using `reader.has_element()` and `reader.next_element()` [S1, unofficial].
   - Identify the vertex element: `reader.element_is(miniply::kPLYVertexElement)` [S1, unofficial].
   - Load the element data: `reader.load_element()` [S1, unofficial].
   - Get the number of vertices: `numVertices = reader.num_rows()` [S1, unofficial].

3. **Property Extraction**:
   - For each property in the vertex element, allocate a float array: `float* columnData = new float[numVertices]` [S1, unofficial].
   - Extract property data: `reader.extract_properties(indexes, 1, miniply::PLYPropertyType::Float, columnData)` [S1, unofficial].
   - Store extracted data in a map `vertexData` keyed by property name [S1, unofficial].
   - **Required Properties**: `x`, `y`, `z` (Position); `rot_0`..`rot_3` (Orientation); `scale_0`..`scale_2` (Scale); `opacity`; `f_dc_0`..`f_dc_2` (Zero Order Harmonics) [S1, unofficial].
   - **Optional Properties**: `f_rest_0`..`f_rest_44` (Higher Order Harmonics) [S1, unofficial].

4. **Bounding Box Calculation**:
   - Initialize `BoundsMin` and `BoundsMax` with the first vertex's transformed position [S1, unofficial].
   - Transform the first vertex to Unreal coordinates: `Pos = 100.0f * (x, -z, -y)` [S1, unofficial].
   - Iterate through all vertices:
     - Transform position: `Pos = 100.0f * (x, -z, -y)` [S1, unofficial].
     - Update `BoundsMin` and `BoundsMax` by comparing with `Pos` [S1, unofficial].
   - Compute `BoxEdgeLengths = BoundsMax - BoundsMin` [S1, unofficial].

5. **Grid Resolution Determination**:
   - Determine `CellsPerEdge` based on `numVertices`:
     - If `numVertices <= 1.5M`, `CellsPerEdge = 1` [S1, unofficial].
     - If `1.5M < numVertices <= 3.5M`, `CellsPerEdge = 2` [S1, unofficial].
     - If `numVertices > 3.5M`, `CellsPerEdge = 4` [S1, unofficial].

6. **Directory Creation**:
   - Create directory structure for the model and emitters using `CreateDirectory` [S1, unofficial].

7. **Gaussian Transformation and Grid Assignment**:
   - Iterate through all vertices:
     - **Position**: Transform to Unreal coords: `Pos = 100.0f * (x, -z, -y)`. Calculate grid index: `gridIdx = getGridIndex(Pos, BoundsMin, BoundsMax, CellsPerEdge)` [S1, unofficial]. Store as `FLinearColor(R=Pos.x, G=Pos.y, B=Pos.z, A=0)` [S1, unofficial].
     - **Scale**: Apply exponential: `s0 = exp(scale_0)`, `s1 = exp(scale_1)`, `s2 = exp(scale_2)`. Scale by 100.0f. Store as `FLinearColor(R=s0, G=s2, B=s1, A=0)` [S1, unofficial].
     - **Rotation**: Construct `FQuat` from `(rot_1, rot_2, rot_3, rot_0)`. Normalize the quaternion. Store as `FLinearColor(X=Quat.X, Y=-Quat.Z, Z=-Quat.Y, W=Quat.W)` [S1, unofficial].
     - **Color and Opacity**: Extract `f_dc_0..2` as `BaseColor` [S1, unofficial]. Apply sigmoid to opacity: `Opacity = 1.0f / (1.0f + exp(-opacity))` [S1, unofficial]. Clamp opacity. Store as `FLinearColor(R=BaseColor.R, G=BaseColor.G, B=BaseColor.B, A=ClampedOpacity)` [S1, unofficial].
     - **Higher Order Harmonics**: If `higherOrderHarmonicsExists`:
       - Iterate `y` from 0 to 9 step 3 [S1, unofficial].
       - Extract `f_rest_y`, `f_rest_y+1`, `f_rest_y+2` [S1, unofficial].
       - Store as `FLinearColor` in `harmonicsL1TextureData` [S1, unofficial].

8. **Cross-Boundary Gaussian Handling (for Distributed Rendering)**:
   - Identify cross-boundary Gaussians $Q_{\text{cross}}$ whose spatial support spans adjacent partitions $k$ and $s$ [S2, unofficial].
   - For a ray $r$ of pixel $p$, remove $G_i \in Q_{\text{cross}}$ if:
     - $d_i \in \mathcal{D}_{\text{overlap}}$ (depth within overlapped interval) AND [S2, unofficial]
     - $p \in \Omega_v^k \cap \Omega_v^s$ (pixel in overlapped visibility region) [S2, unofficial].
   - Otherwise, retain the Gaussian [S2, unofficial].
   - Each partition composites its local Gaussians independently [S2, unofficial].
   - Communicate partial pixels for global composition [S2, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

# Helper definitions to ensure self-contained valid Python
class PLYPropertyType:
    Float = "Float"

class PLYReader:
    def __init__(self, path):
        # Standard PLY parsing logic would go here [G]
        self._valid = True
        self._elements = []
        self._data = {}
    def valid(self):
        return self._valid
    def elements(self):
        return self._elements
    def load(self):
        pass
    def num_rows(self):
        return len(self._data.get("x", []))
    def find_property(self, name):
        return 0 if name in self._data else None
    def extract_properties(self, indices, count, ptype, dest):
        # Populates dest with data from self._data
        pass

def CreateDirectory(path):
    # Standard OS directory creation logic [G]
    pass

def preprocess_and_partition_gaussians(FilePath, ProjectContentDir):
    # 1. File Path Construction and Validation
    AbsolutePath = ProjectContentDir + "Models/" + FilePath
    reader = PLYReader(AbsolutePath)
    if not reader.valid():
        raise ValueError("PLY file invalid")

    # 2. Header Parsing and Element Iteration
    vertex_element = None
    for element in reader.elements():
        if element.name == "vertex":
            vertex_element = element
            break
    
    if vertex_element is None:
        raise ValueError("No vertex element found")
    
    vertex_element.load()
    numVertices = vertex_element.num_rows()

    # 3. Property Extraction
    vertexData = {}
    required_props = ["x", "y", "z", "rot_0", "rot_1", "rot_2", "rot_3", 
                      "scale_0", "scale_1", "scale_2", "opacity", 
                      "f_dc_0", "f_dc_1", "f_dc_2"]
    
    for prop_name in required_props:
        prop_idx = vertex_element.find_property(prop_name)
        if prop_idx is None:
            raise ValueError(f"Missing required property: {prop_name}")
        
        columnData = [0.0] * numVertices
        vertex_element.extract_properties([prop_idx], 1, PLYPropertyType.Float, columnData)
        vertexData[prop_name] = columnData

    # Check for optional higher order harmonics
    has_ho_harmonics = vertex_element.find_property("f_rest_0") is not None

    # 4. Bounding Box Calculation
    x0 = vertexData["x"][0]
    y0 = vertexData["y"][0]
    z0 = vertexData["z"][0]
    Pos0 = [100.0 * x0, -100.0 * z0, -100.0 * y0]
    BoundsMin = Pos0.copy()
    BoundsMax = Pos0.copy()

    for i in range(1, numVertices):
        x = vertexData["x"][i]
        y = vertexData["y"][i]
        z = vertexData["z"][i]
        Pos = [100.0 * x, -100.0 * z, -100.0 * y]
        BoundsMin = [min(BoundsMin[j], Pos[j]) for j in range(3)]
        BoundsMax = [max(BoundsMax[j], Pos[j]) for j in range(3)]

    # 5. Grid Resolution Determination
    if numVertices <= 1.5e6:
        CellsPerEdge = 1
    elif numVertices <= 3.5e6:
        CellsPerEdge = 2
    else:
        CellsPerEdge = 4

    # 6. Directory Creation
    CreateDirectory("Models/" + FilePath)
    CreateDirectory("Emitters/" + FilePath)

    # 7. Gaussian Transformation and Grid Assignment
    Gaussians = []
    for i in range(numVertices):
        x = vertexData["x"][i]
        y = vertexData["y"][i]
        z = vertexData["z"][i]
        rot_0 = vertexData["rot_0"][i]
        rot_1 = vertexData["rot_1"][i]
        rot_2 = vertexData["rot_2"][i]
        rot_3 = vertexData["rot_3"][i]
        scale_0 = vertexData["scale_0"][i]
        scale_1 = vertexData["scale_1"][i]
        scale_2 = vertexData["scale_2"][i]
        opacity = vertexData["opacity"][i]
        f_dc_0 = vertexData["f_dc_0"][i]
        f_dc_1 = vertexData["f_dc_1"][i]
        f_dc_2 = vertexData["f_dc_2"][i]

        # Position
        Pos = [100.0 * x, -100.0 * z, -100.0 * y]
        gridIdx = getGridIndex(Pos, BoundsMin, BoundsMax, CellsPerEdge)

        # Scale
        s0 = math.exp(scale_0)
        s1 = math.exp(scale_1)
        s2 = math.exp(scale_2)
        ScaleColor = [100.0 * s0, 100.0 * s2, 100.0 * s1, 0.0]

        # Rotation
        Quat = normalize_quat((rot_1, rot_2, rot_3, rot_0))
        RotColor = [Quat[0], -Quat[2], -Quat[1], Quat[3]]

        # Color and Opacity
        BaseColor = [f_dc_0, f_dc_1, f_dc_2]
        Opacity = 1.0 / (1.0 + math.exp(-opacity))
        ClampedOpacity = max(0.0, min(1.0, Opacity))
        ColorOpacity = [BaseColor[0], BaseColor[1], BaseColor[2], ClampedOpacity]

        # Higher Order Harmonics
        HoHarmonics = None
        if has_ho_harmonics:
            HoHarmonics = []
            # Iterate y from 0 to 9 step 3 as specified in sources [S1, unofficial]
            for y_idx in range(0, 10, 3):
                r = vertexData["f_rest_" + str(y_idx)][i]
                g = vertexData["f_rest_" + str(y_idx+1)][i]
                b = vertexData["f_rest_" + str(y_idx+2)][i]
                HoHarmonics.append([r, g, b, 0.0])

        Gaussian = {
            "gridIdx": gridIdx,
            "Pos": Pos,
            "ScaleColor": ScaleColor,
            "RotColor": RotColor,
            "ColorOpacity": ColorOpacity,
            "HoHarmonics": HoHarmonics
        }
        Gaussians.append(Gaussian)

    return Gaussians, BoundsMin, BoundsMax, CellsPerEdge

def normalize_quat(q):
    norm = math.sqrt(sum(c*c for c in q))
    return tuple(c / norm for c in q)

def getGridIndex(Pos, BoundsMin, BoundsMax, CellsPerEdge):
    # Calculate grid index based on position within bounding box [G]
    idx = []
    for j in range(3):
        edge_len = max(1e-6, BoundsMax[j] - BoundsMin[j])
        ratio = (Pos[j] - BoundsMin[j]) / edge_len
        idx.append(max(0, min(CellsPerEdge - 1, int(ratio * CellsPerEdge))))
    return tuple(idx)
```

### Parameters
- `CellsPerEdge`: Determined by vertex count (1, 2, or 4) [S1, unofficial].
- `Scale Factor`: 100.0f for position and scale [S1, unofficial].
- `Opacity Sigmoid`: `1.0 / (1.0 + exp(-opacity))` [S1, unofficial].

### Edge Cases and Pitfalls
- **Missing Properties**: The method requires specific property names (`x`, `y`, `z`, `rot_0`..`rot_3`, etc.). If these are missing, the loader fails [S1, unofficial].
- **Coordinate System Mismatch**: The transformation assumes a specific input coordinate system (e.g., Blender/OpenGL) and outputs to Unreal Engine coordinates. Using the wrong input or output convention will result in incorrect orientation and position [S1, unofficial].
- **Axis Swaps**: The scale and rotation transformations involve axis swaps and sign flips. Incorrect implementation will lead to distorted shapes and incorrect orientations [S1, unofficial].
- **Cross-Boundary Artifacts**: Without proper handling of cross-boundary Gaussians, distributed rendering can suffer from PSNR degradation due to incorrect alpha-composition [S2, unofficial].

## Subtopics

### Cross-boundary Gaussians Handling
A technique to prevent incorrect alpha-composition and PSNR degradation in distributed rendering caused by Gaussians whose spatial support spans multiple partition boundaries, which breaks the global visibility order [S2, unofficial]. It involves identifying cross-boundary Gaussians $Q_{\text{cross}}$ and removing them from rays where their depth falls within the overlapped depth interval and the pixel lies in the overlapped visibility region between adjacent partitions [S2, unofficial]. This ensures consistent depth ordering [S2, unofficial]. Performance improvement: PSNR increases by 0.2–0.4 dB across all scenes [S2, unofficial]. Training time overhead is negligible [S2, unofficial].

## Operating characteristics
- **Time Complexity**: Linear $O(N)$ with respect to the number of vertices for loading, transformation, and grid assignment [G].
- **Memory Complexity**: Linear $O(N)$ for storing transformed properties and grid metadata [G].
- **Performance**: The method is efficient for loading and preprocessing [S1, unofficial]. The grid partitioning helps in balancing load for distributed rendering [S1, unofficial].
- **Strengths**: Handles coordinate system conversion, property extraction, and spatial partitioning in a single pass [S1, unofficial]. Supports higher-order harmonics [S1, unofficial].
- **Limitations**: Requires specific property names in the PLY file [S1, unofficial]. The grid resolution is fixed based on vertex count, which may not be optimal for all scenes [S1, unofficial].
- **When to Use**: When preprocessing 3D Gaussian splat models for distributed rendering or when coordinate system conversion is needed [S1, unofficial].
- **When Not to Use**: If the PLY file does not contain the required properties or if a different coordinate system is used without modification [S1, unofficial].

## Background
The method originates from the implementation of 3D Gaussian Splatting in Unreal Engine, specifically the `unreal-splat` project [S1, unofficial]. It implements the loading and preprocessing pipeline for 3D Gaussian splat models stored in PLY format [S1, unofficial]. The cross-boundary handling technique is derived from research on distributed training of 3D Gaussian Splatting, such as the Splaxel method [S2, unofficial].

## Sources
[S1] JI20/unreal-splat, https://github.com/JI20/unreal-splat, fetched 2026-10-27 (unofficial)
[S2] Splaxel: Efficient Distributed Training of 3D Gaussian Splatting for Large-scale Scene Reconstruction via Pixel-level Communication, https://doi.org/10.48550/arxiv.2606.18588, fetched 2026-10-26 (unofficial)

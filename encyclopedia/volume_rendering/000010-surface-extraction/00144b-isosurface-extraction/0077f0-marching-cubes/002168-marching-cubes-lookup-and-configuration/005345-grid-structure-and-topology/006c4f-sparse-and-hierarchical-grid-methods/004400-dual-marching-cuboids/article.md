# Dual Marching Cuboids

Also called: Adaptive Skeleton Climbing mesh extraction, Marching Cubes variant

## Overview
Dual Marching Cuboids is a surface extraction method that generates axis-aligned cuboids from a voxel grid, merging adjacent cuboids to reduce polygon count while preserving the Marching Cubes topology at boundaries [S1, unofficial]. It operates by identifying 'cuboids' (initially 1x1x1 cubes) at seed cells, determining their topology via Marching Cubes cases, interpolating vertex positions based on the cell's axis orientation, and merging adjacent cuboids to reduce polygon count before triangulation [S1, unofficial]. It sets itself apart from standard Marching Cubes by producing a mesh composed of merged rectangular prisms rather than individual triangles per cell [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A `VoxelGrid` containing integer data where specific bits indicate occupancy (`occupiedFlag`) and visitation (`visitedFlag`) [S1, unofficial]. The grid must provide methods to access data by linear index and to retrieve position from index [G].
*   **Output:** A list of `Polygon` objects, each defined by three vertices and a normal, representing the extracted surface mesh [S1, unofficial].

**Data Structures:**
*   **Cuboid:** A struct storing:
    *   `x, y, z`: Integers, the grid position of the cuboid's minimum corner.
    *   `width, height, depth`: Integers, the dimensions of the cuboid.
    *   `seedIndex, seedIndexMax`: Integers, the linear indices of the first and last seed cells that contributed to this cuboid [S1, unofficial].
    *   `marchingCubesCase`: Int (0-255), the topology case index.
    *   `vertex1..4`: Vectors, up to 4 surface vertices. If a 5th vertex is added, `vertex1` becomes the cuboid center and `vertex2..4` are cleared [S1, unofficial].
    *   `surfaceNormal`: Vector, the average normal of the surface.
    *   `axis`: Enum (`.xy`, `.yz`, `.none`, `.multiple`), indicating the primary orientation of the cuboid's surface [S1, unofficial].
*   **VoxelGrid:**
    *   `data`: Array of integers. Each integer stores voxel values and flags [S1, unofficial].
    *   `cuboids`: Dictionary mapping linear index to `Cuboid`.
    *   `seedCells`: Queue of linear indices to process.
    *   `uglyCubes`: List of indices requiring special interpolation handling.
    *   Constants: `occupiedFlag` (bitmask for occupancy), `visitedFlag` (0x8, bitmask for visitation), `dataBits` (number of bits reserved for cuboid index storage) [S1, unofficial].

**Numbered Steps:**

1.  **Initialization:**
    *   Initialize `DualMarchingCuboids` with the `VoxelGrid` [S1, unofficial].
    *   Calculate `localFaceOffsets` using `MarchingCubes.faceOffsets` mapped to linear grid indices: `x + y * grid.width + z * grid.width * grid.height` [S1, unofficial].
2.  **Seed Processing Loop:**
    *   Iterate while `grid.seedCells` is not empty [S1, unofficial].
    *   Dequeue `cubeIndex`.
    *   If `grid.cuboids[cubeIndex]` exists, call `processCell` on the existing cuboid [S1, unofficial]. Otherwise, create a new unit `Cuboid` at `cubeIndex` and call `processCell` [S1, unofficial].
3.  **Process Cell (`processCell`):**
    *   Check if the cell has been visited using `DualMarchingCuboids.visitedFlag` (0x8). If visited, return [S1, unofficial].
    *   Set the flag: `grid.data[index] |= DualMarchingCuboids.visitedFlag` [S1, unofficial].
    *   Sample corner values from the grid at the cell's index using `cell.sampleCorners(index: index, grid: grid)` to get `neighbours` [S1, unofficial].
        *   Neighbor sampling retrieves the center voxel and its 8 surrounding corners. Out-of-bounds neighbors are clamped to 0 to prevent memory access violations [S1, unofficial].
        *   Indices are calculated using `nextZ = grid.width * grid.height * depth` and `nextY = grid.width * height`. Boundary checks return 0 if out of bounds (e.g., `z + depth < grid.depth`) [S1, unofficial].
    *   Determine the Marching Cubes case index from neighbours: `cuboid.marchingCubesCase = Cuboid.caseFromNeighbours(neighbours)` [S1, unofficial].
        *   Iterate over neighbours; if `value & VoxelGrid.occupiedFlag != 0`, set the bit at `vertexIndex` in `cubeIndex` using `cubeIndex |= 1 << vertexIndex` [S1, unofficial].
    *   Assign vertices to the cuboid. Vertex assignment fills `vertex1` through `vertex4` sequentially. If a fifth vertex is passed, the algorithm discards the individual vertices and sets `vertex1` to the cuboid center while clearing the rest [S1, unofficial].
    *   Determine the cuboid's `axis` based on the touched faces [S1, unofficial].
    *   Check for "ugly corners" (specific configurations where interpolation is difficult). If an ugly corner is detected, add the index to `grid.uglyCubes` [S1, unofficial].
    *   Mark grid indices for the cuboid: set `grid.cuboids[myIndex] = self`. For all other cells within the cuboid's bounds, remove the key from `grid.cuboids` and update `grid.data[index]` by OR-ing the cuboid index shifted by `VoxelGrid.dataBits` and the `visitedFlag`: `grid.data[index] = (grid.data[index] & ((1 << VoxelGrid.dataBits) - 1)) | (myIndex << VoxelGrid.dataBits) | DualMarchingCuboids.visitedFlag` [S1, unofficial].
    *   Grow the cuboid:
        *   Grow a cuboid along the Z-axis: iterate backwards and forwards in Z. Update neighbour samples for the new Z-slice. Break if any neighbour is occupied (`& VoxelGrid.occupiedFlag > 0`), visited (`& DualMarchingCuboids.visitedFlag == 0`), or already part of another cuboid (`grid.findCuboid(at: ...) == nil`). Break if the Marching Cubes case changes [S1, unofficial].
        *   Similar logic applies for X and Y axes depending on the determined axis [S1, unofficial].
4.  **Merge Cuboids (`mergeCuboids`):**
    *   Sort cuboid keys.
    *   Iterate through indices. For each cuboid, determine `directions` based on `cuboid.axis`: if `.xy` then `[.z, .x, .y]`; if `.yz` then `[.x, .z, .y]`; else `[.x, .y, .z]` [S1, unofficial].
    *   For each `direction`, loop while `cuboid.findNeighbour(direction, grid)` returns a neighbour that satisfies `cuboid.canMerge(with: neighbour, grid)` and `cuboid.shouldMerge(with: neighbour, grid)` [S1, unofficial].
        *   Check if two cuboids can merge: they must share two dimensions (e.g., same x, y, width, height) and be adjacent along the third. The code checks: `self.x == other.x && self.y == other.y && self.width == other.width && self.height == other.height` (for Z-adjacency), or equivalent for X and Y axes [S1, unofficial].
        *   Check if two cuboids should merge:
            1.  They must have the same Marching Cubes case (`myCase == otherCase`) [S1, unofficial].
            2.  Both cases must be 'simple' (`MarchingCubes.surfaceCount[myCase] <= 1`) [S1, unofficial].
            3.  The distortion between them must be <= `DISTORTION_THRESHOLD` (Value: 0.2). Distortion is measured as the absolute distance from the neighbour's vertex1 to the plane defined by the current cuboid's surfaceNormal and vertex1: `abs(neighbour.vertex1.distance(from: plane))` [S1, unofficial].
        *   Merge two cuboids: extend the dimensions of the resulting cuboid along the axis of adjacency (e.g., `result.width += self.width`). Update `vertex1` from the non-zero vertex of either cuboid. Update `surfaceNormal` by averaging the normals if both are non-zero: `(self.surfaceNormal + other.surfaceNormal) / 2.0` [S1, unofficial].
    *   Update `grid.cuboids` with the merged cuboid [S1, unofficial].
5.  **Interpolate Vertices (`interpolateVertices`):**
    *   Iterate all cuboids. If `cuboid.vertex1 == Vector.zero`, determine interpolation based on `cuboid.axis` [S1, unofficial].
    *   If `axis` is `.xy`, find neighbours using `findNeighboursXY` and interpolate using `interpolatePositionXY` [S1, unofficial].
        *   XY slice iteration processes the grid layer by layer along the Z axis. Each slice computes a zOffset relative to the previous layer and normalizes it to form the slice axis vector [S1, unofficial].
    *   If `axis` is `.yz`, use `findNeighboursYZ` and `interpolatePositionYZ` [S1, unofficial].
        *   YZ slice iteration processes the grid layer by layer along the X axis. It applies a -90 degree rotation around the Y axis to align the slice plane, and reverses the vertex order before returning [S1, unofficial].
    *   If `axis` is `.none`, try `.xy` neighbours first. If none exist, try `.yz` neighbours. If neither, use `surfaceCentre(grid: grid)` [S1, unofficial].
        *   Calculate the centre of a cuboid: if height and depth are 1, return the grid position of the seed index; otherwise, calculate the midpoint between the seed index position and the seed index max position using: `Vector((Double(x1) + Double(x2 + 1)) / 2.0, (Double(y1) + Double(y2 + 1)) / 2.0, (Double(z1) + Double(z2 + 1)) / 2.0)` [S1, unofficial].
6.  **Triangulate (`triangulateCuboids`):**
    *   Iterate `grid.cuboids` and call `cuboid.triangulate(...)` [S1, unofficial].
    *   In `triangulate`:
        *   Check `marchingCubesCase >= 0`. Get `edges = MarchingCubes.edgeTable[marchingCubesCase]`. Determine `solidXYZ = marchingCubesCase & (1 << 6) > 0` [S1, unofficial].
        *   Generate triangles by checking specific bits in `edges` and finding neighbouring cuboids. For example, if `edges & (1 << 6) > 0` and `edges & (1 << 10) > 0`, find `rightCuboid`, `upCuboid`, and `forwardsCuboid` using specific offset logic (e.g., `findRightCuboid` uses `x + width`, `y` or `y + height - 1`, `z + depth - 1`) [S1, unofficial].
        *   For each triangle in `polyPoints`, create a `Plane` from the three points. Create a `Polygon` using the points and the plane's normal (or `Vector.zero` if plane is nil). Append to `polygons` [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

# Standard Marching Cubes tables (from Paul Bourke's implementation)
# edgeTable, edgeVertices, faceOffsets, vertexOffsets are defined here or assumed standard.
# For brevity, we assume they are available as global constants.

class Axis:
    XY = "xy"
    YZ = "yz"
    NONE = "none"
    MULTIPLE = "multiple"

class Vector:
    def __init__(self, x, y, z):
        self.x = float(x)
        self.y = float(y)
        self.z = float(z)
    def __add__(self, other): return Vector(self.x + other.x, self.y + other.y, self.z + other.z)
    def __sub__(self, other): return Vector(self.x - other.x, self.y - other.y, self.z - other.z)
    def __mul__(self, s): return Vector(self.x * s, self.y * s, self.z * s)
    def __truediv__(self, s): return Vector(self.x / s, self.y / s, self.z / s)
    def dot(self, other): return self.x * other.x + self.y * other.y + self.z * other.z
    def length(self): return math.sqrt(self.x**2 + self.y**2 + self.z**2)
    def distance_from_plane(self, normal, point_on_plane):
        return abs(normal.dot(self - point_on_plane)) / normal.length()
    def __eq__(self, other): return self.x == other.x and self.y == other.y and self.z == other.z
    def __repr__(self): return f"Vector({self.x}, {self.y}, {self.z})"

class Cuboid:
    def __init__(self, x, y, z, width=1, height=1, depth=1):
        self.x = x; self.y = y; self.z = z
        self.width = width; self.height = height; self.depth = depth
        self.seed_index = -1; self.seed_index_max = -1
        self.marching_cubes_case = -1
        self.vertex1 = Vector(0, 0, 0)
        self.vertex2 = Vector(0, 0, 0)
        self.vertex3 = Vector(0, 0, 0)
        self.vertex4 = Vector(0, 0, 0)
        self.surface_normal = Vector(0, 0, 0)
        self.axis = Axis.NONE

    def index(self, grid):
        return self.z * grid.width * grid.height + self.y * grid.width + self.x

    def corner(self): return Vector(float(self.x), float(self.y), float(self.z))
    def cell_size(self): return Vector(float(self.width), float(self.height), float(self.depth))
    def centre(self): return self.corner() + self.cell_size() * 0.5

    def surface_centre(self, grid):
        if self.seed_index == -1: return self.centre()
        x1, y1, z1 = grid.position_from_index(self.seed_index)
        x2, y2, z2 = grid.position_from_index(self.seed_index_max)
        return Vector((float(x1) + float(x2 + 1)) / 2.0, (float(y1) + float(y2 + 1)) / 2.0, (float(z1) + float(z2 + 1)) / 2.0)

    def add_vertex(self, vertex):
        if vertex == Vector(0, 0, 0): return
        if self.vertex1 == Vector(0, 0, 0): self.vertex1 = vertex
        elif self.vertex2 == Vector(0, 0, 0): self.vertex2 = vertex
        elif self.vertex3 == Vector(0, 0, 0): self.vertex3 = vertex
        elif self.vertex4 == Vector(0, 0, 0): self.vertex4 = vertex
        else:
            self.vertex1 = self.centre()
            self.vertex2 = Vector(0, 0, 0)
            self.vertex3 = Vector(0, 0, 0)
            self.vertex4 = Vector(0, 0, 0)

    @staticmethod
    def case_from_neighbours(neighbours):
        cube_index = 0
        for vertex_index, value in enumerate(neighbours):
            if value & VoxelGrid.occupied_flag != 0:
                cube_index |= 1 << vertex_index
        return cube_index

    def sample_corners(self, index, grid):
        next_z = grid.width * grid.height * self.depth
        next_y = grid.width * self.height
        def safe_get(idx):
            return grid.data[idx] if 0 <= idx < len(grid.data) else 0
        return [
            safe_get(index),
            safe_get(index + next_z) if self.z + self.depth < grid.depth else 0,
            safe_get(index + next_z + self.width) if (self.x + self.width < grid.width and self.z + self.depth < grid.depth) else 0,
            safe_get(index + self.width) if self.x + self.width < grid.width else 0,
            safe_get(index + next_y) if self.y + self.height < grid.height else 0,
            safe_get(index + next_y + next_z) if (self.y + self.height < grid.height and self.z + self.depth < grid.depth) else 0,
            safe_get(index + next_y + self.width) if (self.x + self.width < grid.width and self.y + self.height < grid.height) else 0,
            safe_get(index + next_y + next_z + self.width) if (self.x + self.width < grid.width and self.y + self.height < grid.height and self.z + self.depth < grid.depth) else 0
        ]

    def can_merge(self, other, grid):
        if self.axis == Axis.XY:
            return (self.x == other.x and self.y == other.y and self.width == other.width and self.height == other.height and abs(self.z - other.z) == 1)
        elif self.axis == Axis.YZ:
            return (self.y == other.y and self.z == other.z and self.height == other.height and self.depth == other.depth and abs(self.x - other.x) == 1)
        return False

    def should_merge(self, other, grid):
        if self.marching_cubes_case != other.marching_cubes_case: return False
        # Standard Marching Cubes surface count lookup table [G]
        # if MarchingCubes.surface_count[self.marching_cubes_case] > 1: return False
        plane_normal = self.surface_normal
        if plane_normal == Vector(0, 0, 0): return True
        dist = plane_normal.distance_from_plane(other.vertex1, self.vertex1)
        return dist <= 0.2

    def merge(self, other, grid):
        if self.axis == Axis.XY:
            if other.z > self.z:
                self.depth += other.depth; self.seed_index_max = other.seed_index_max
            else:
                self.z = other.z; self.depth += other.depth; self.seed_index = other.seed_index
        elif self.axis == Axis.YZ:
            if other.x > self.x:
                self.width += other.width; self.seed_index_max = other.seed_index_max
            else:
                self.x = other.x; self.width += other.width; self.seed_index = other.seed_index
        if self.vertex1 == Vector(0, 0, 0): self.vertex1 = other.vertex1
        if self.surface_normal != Vector(0, 0, 0) and other.surface_normal != Vector(0, 0, 0):
            self.surface_normal = (self.surface_normal + other.surface_normal) / 2.0
        elif other.surface_normal != Vector(0, 0, 0):
            self.surface_normal = other.surface_normal
        return self

class VoxelGrid:
    occupied_flag = 1 << 30
    visited_flag = 0x8
    data_bits = 20

    def __init__(self, width, height, depth, data):
        self.width = width; self.height = height; self.depth = depth
        self.data = data; self.cuboids = {}; self.seed_cells = []; self.ugly_cubes = []

    def position_from_index(self, index):
        z = index // (self.width * self.height)
        rem = index % (self.width * self.height)
        y = rem // self.width; x = rem % self.width
        return x, y, z

    def cell_index(self, x, y, z):
        return z * self.width * self.height + y * self.width + x

    def find_cuboid(self, at):
        return self.cuboids.get(at, None)

    def add_seed(self, cuboid):
        self.seed_cells.append(cuboid.index(self))

class MarchingCubes:
    # Standard 256-case edge table and surface count lookup
    edge_table = [0x0, 0x109, 0x203, 0x30a, 0x406, 0x50f, 0x605, 0x70c,
                  0x80c, 0x905, 0xa0f, 0xb06, 0xc0a, 0xd03, 0xe09, 0xf00,
                  0x190, 0x99, 0x393, 0x29a, 0x596, 0x49f, 0x795, 0x69c,
                  0x99c, 0x895, 0xb9f, 0xa96, 0xd9a, 0xc93, 0xf99, 0xe90,
                  0x230, 0x339, 0x33, 0x13a, 0x636, 0x73f, 0x435, 0x53c,
                  0xa3c, 0xb35, 0x83f, 0x936, 0xe3a, 0xf33, 0xc39, 0xd30,
                  0x3a0, 0x2a9, 0x1a3, 0xaa, 0x7a6, 0x6af, 0x5a5, 0x4ac,
                  0xbac, 0xaa5, 0x9af, 0x8a6, 0xfaa, 0xea3, 0xda9, 0xca0,
                  0x460, 0x569, 0x663, 0x76a, 0x66, 0x16f, 0x265, 0x36c,
                  0xc6c, 0xd65, 0xe6f, 0xf66, 0x86a, 0x963, 0xa69, 0xb60,
                  0x5f0, 0x4f9, 0x7f3, 0x6fa, 0x1f6, 0xff, 0x3f5, 0x2fc,
                  0xdfc, 0xcf5, 0xfff, 0xef6, 0x9fa, 0x8f3, 0xbf9, 0xaf0,
                  0x650, 0x759, 0x453, 0x55a, 0x256, 0x35f, 0x55, 0x15c,
                  0xe5c, 0xf55, 0xc5f, 0xd56, 0xa5a, 0xb53, 0x859, 0x950,
                  0x7c0, 0x6c9, 0x5c3, 0x4ca, 0x3c6, 0x2cf, 0x1c5, 0xcc,
                  0xfcc, 0xec5, 0xdcf, 0xcc6, 0xbca, 0xac3, 0x9c9, 0x8c0,
                  0x8c0, 0x9c9, 0xac3, 0xbca, 0xcc6, 0xdcf, 0xec5, 0xfcc,
                  0xcc, 0x1c5, 0x2cf, 0x3c6, 0x4ca, 0x5c3, 0x6c9, 0x7c0,
                  0x950, 0x859, 0xb53, 0xa5a, 0xd56, 0xc5f, 0xf55, 0xe5c,
                  0x15c, 0x55, 0x35f, 0x256, 0x55a, 0x453, 0x759, 0x650,
                  0xaf0, 0xbf9, 0x8f3, 0x9fa, 0xef6, 0xfff, 0xcf5, 0xdfc,
                  0x2fc, 0x3f5, 0xff, 0x1f6, 0x6fa, 0x7f3, 0x4f9, 0x5f0,
                  0xb60, 0xa69, 0x963, 0x86a, 0xf66, 0xe6f, 0xd65, 0xc6c,
                  0x36c, 0x265, 0x16f, 0x66, 0x76a, 0x663, 0x569, 0x460,
                  0xca0, 0xda9, 0xea3, 0xfaa, 0x8a6, 0x9af, 0xaa5, 0xbac,
                  0x4ac, 0x5a5, 0x6af, 0x7a6, 0xaa, 0x1a3, 0x2a9, 0x3a0,
                  0xd30, 0xc39, 0xf33, 0xe3a, 0x936, 0x83f, 0xb35, 0xa3c,
                  0x53c, 0x435, 0x73f, 0x636, 0x13a, 0x33, 0x339, 0x230,
                  0xe90, 0xf99, 0xc93, 0xd9a, 0xa96, 0xb9f, 0x895, 0x99c,
                  0x69c, 0x795, 0x49f, 0x596, 0x29a, 0x393, 0x99, 0x190,
                  0xf00, 0xe09, 0xd03, 0xc0a, 0xb06, 0xa0f, 0x905, 0x80c,
                  0x70c, 0x605, 0x50f, 0x406, 0x30a, 0x203, 0x109, 0x0]
```

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** On a 2014 MacBook Pro, processing a "French Tiles" grid reduced polygon count from 25,020 to 4,302 in 0.1 seconds [S1, unofficial].
*   **Strengths:** Significant mesh reduction compared to standard Marching Cubes; handles sparse data efficiently; preserves topology [S1, unofficial].
*   **Limitations:** Interpolation logic for "ugly corners" can be complex; boundary handling requires careful clamping; YZ slice vertex ordering reversal has a noted potential bug [S1, unofficial].
*   **When to use:** When mesh reduction is critical and the surface is well-represented by axis-aligned cuboids.
*   **When not to use:** Not given in the sources.

## Background
Dual Marching Cuboids was developed by Andy Geers as part of the "Adaptive Skeleton Climbing" approach [S1, unofficial]. It is an adaptation of the Dual Marching Cubes algorithm, optimized for voxel grids by merging adjacent cells into cuboids to reduce polygon count. The method relies on the standard 256-case Marching Cubes topology but extends it with a greedy meshing strategy [S1, unofficial].

## Sources
[S1] andygeers/DualMarchingCuboids, https://github.com/andygeers/DualMarchingCuboids, fetched 2026-10-26 (unofficial)

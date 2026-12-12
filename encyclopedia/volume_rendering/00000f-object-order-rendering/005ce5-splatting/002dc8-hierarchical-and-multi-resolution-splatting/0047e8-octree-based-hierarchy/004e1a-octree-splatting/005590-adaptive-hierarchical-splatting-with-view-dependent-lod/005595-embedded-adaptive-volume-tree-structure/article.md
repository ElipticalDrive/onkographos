# Embedded, Adaptive Volume Tree Structure

Also called: Global earth-based hierarchy, Lat/lon quadtree with volume tree leaves

## Overview
This method organizes multiresolution splats of 3D non-uniform data into a hierarchical structure capable of handling different data types and large spatial magnitude differences between overviews and details [S1]. It is specifically designed for earth-based environments, such as atmospheric data, where the domain is a thin layer relative to the planetary ellipsoid [S1]. It sets itself apart from standard octree splatting by using a lat/lon quadtree for the global overview and switching to an embedded volume tree only when local dimensions become comparable, allowing for efficient view-dependent LOD selection as described in [Adaptive Hierarchical Splatting with View-Dependent LOD](15498-adaptive-hierarchical-splatting-with-view-dependent-lod.md) [S1].

## How it works
**Inputs:** Non-uniform 3D data points (e.g., atmospheric measurements) defined by longitude, latitude, and altitude coordinates, along with scalar field values [S1].
**Outputs:** A hierarchical tree structure consisting of a top-level forest of quadtrees, mid-level volume trees, and leaf nodes containing the data points, along with aggregated metadata for each node [S1].

**Data Structures:**
1. **Quadtree Node:** Represents a region of the earth's surface [S1]. Contains pointers to child quadtree nodes or a volume tree root [S1].
2. **Volume Tree Node:** Represents a 3D bin or aggregated region [S1].
    * **Fields:**
        * `total_raw_elements`: Integer count of raw volumetric data elements in children [S1].
        * `total_filled_bins`: Integer count of non-empty bins in children [S1].
        * `avg_scalar`: Float, average scalar field value of children [S1].
        * `var_scalar`: Float, variance of scalar field values of children [S1].
        * `children`: Array of pointers to child nodes [S1].
        * `points`: Array of data points (retained in bins for full resolution rendering if needed) [S1].
    * **Dimensions:** Node dimensions ($D_x, D_y, D_z$) are not stored explicitly but calculated on-the-fly based on the tree level and bin counts [S1].

**Algorithm Steps:**

1. **Construct Top-Level Hierarchy:** Create a forest of lat/lon quadtrees covering the entire domain (e.g., Earth) [S1]. This structure is appropriate because the atmosphere is a thin layer relative to the Earth's ellipsoid [S1].
2. **Determine Switch Point:** Traverse the quadtree. When a quadtree node's lat/lon dimensions are of the same order of magnitude as its altitude dimension, switch from the quadtree structure to a volume tree structure for that region [S1].
3. **Define Bin Grid:** For each region requiring a volume tree, divide the space into $N_x \times N_y \times N_z$ bins, where $x, y, z$ correspond to longitude, latitude, and altitude directions, respectively [S1].
    * **Constraint:** $N_x, N_y, N_z$ must be powers of 2 ($N_x = 2^m, N_y = 2^n, N_z = 2^p$) to permit straightforward binary hierarchy construction [S1].
4. **Bin Sort Data:** Sort the non-uniform data points into the defined bins [S1].
    * **Complexity:** $O(n)$, where $n$ is the number of data points [S1].
    * **Note:** Bins are not rectilinear in Cartesian space due to Earth's curvature. This effect is ignored during volume rendering as curvature is small for rendered bins, except at high latitudes where lat/lon quadcells are nearly rectilinear [S1]. Bin widths may be non-uniform to accommodate data density variations (e.g., higher concentration near the ground) [S1].
5. **Construct Volume Hierarchy:** Build the hierarchy levels based on the exponents $m, n, p$ [S1]. The number of children at a node is determined by the dimensions:
    * If $m > n > p$: $p$ levels with 8-fold branching (each parent has 8 children), $n - p$ levels with 4-fold branching, and $m - n$ levels with 2-fold branching [S1].
    * If two exponents are equal, there are only 8-fold and 4-fold levels [S1].
    * The placement of these branching factors depends on the specific data distribution [S1].
6. **Aggregate Properties:** Accumulate bins to form parent nodes [S1]. Derive parent properties from weighted averages of child properties [S1].
    * `total_raw_elements` = Sum of `total_raw_elements` of children [S1].
    * `total_filled_bins` = Sum of `total_filled_bins` of children [S1].
    * `avg_scalar` and `var_scalar` are computed as weighted averages of children's scalar statistics [S1].
7. **Store Leaf Data:** Store the specific data element positions in the leaf bins [S1]. This allows for full-resolution rendering if needed, while the hierarchy enables memory savings by retrieving coordinates only for viewable bins at the appropriate LOD [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class QuadTreeNode:
    def __init__(self, min_lon, max_lon, min_lat, max_lat, min_alt, max_alt):
        self.min_lon, self.max_lon = min_lon, max_lon
        self.min_lat, self.max_lat = min_lat, max_lat
        self.min_alt, self.max_alt = min_alt, max_alt
        self.children = []
        self.volume_tree_root = None

class VolumeTreeNode:
    def __init__(self, children=None):
        self.children = children if children else []
        self.total_raw_elements = 0
        self.total_filled_bins = 0
        self.avg_scalar = 0.0
        self.var_scalar = 0.0
        self.points = []

def build_embedded_adaptive_volume_tree(data_points, domain_bounds, max_quad_depth=4):
    # Step 1: Construct Top-Level Lat/Lon Quadtree
    # Standard lat/lon quadtree construction covering the domain [S1]
    quadtree_root = _build_quadtree(domain_bounds.min_lon, domain_bounds.max_lon,
                                    domain_bounds.min_lat, domain_bounds.max_lat,
                                    domain_bounds.min_alt, domain_bounds.max_alt, max_quad_depth)

    # Step 2 & 3: Traverse and Switch to Volume Trees
    for quad_node in _get_all_nodes(quadtree_root):
        lon_width = quad_node.max_lon - quad_node.min_lon
        lat_width = quad_node.max_lat - quad_node.min_lat
        alt_height = quad_node.max_alt - quad_node.min_alt

        # Switch when lat/lon dims are same order of magnitude as altitude [S1]
        if _is_same_order_magnitude(lon_width, alt_height) or _is_same_order_magnitude(lat_width, alt_height):
            # Define bin dimensions as powers of 2 [S1]
            Nx = 2 ** _next_power_of_2(lon_width)
            Ny = 2 ** _next_power_of_2(lat_width)
            Nz = 2 ** _next_power_of_2(alt_height)

            # Step 4: Bin Sort Data
            bins = _create_bins(Nx, Ny, Nz)
            for point in data_points:
                if _point_in_bounds(point, quad_node):
                    x_idx = int((point.lon - quad_node.min_lon) / (quad_node.max_lon - quad_node.min_lon) * Nx)
                    y_idx = int((point.lat - quad_node.min_lat) / (quad_node.max_lat - quad_node.min_lat) * Ny)
                    z_idx = int((point.alt - quad_node.min_alt) / (quad_node.max_alt - quad_node.min_alt) * Nz)
                    x_idx = min(x_idx, Nx - 1)
                    y_idx = min(y_idx, Ny - 1)
                    z_idx = min(z_idx, Nz - 1)
                    idx = (x_idx * Ny + y_idx) * Nz + z_idx
                    bins[idx].points.append(point)

            # Step 5 & 6: Construct Hierarchy and Aggregate
            m = int(math.log2(Nx))
            n = int(math.log2(Ny))
            p = int(math.log2(Nz))
            volume_tree_root = _build_volume_hierarchy(bins, m, n, p)
            quad_node.volume_tree_root = volume_tree_root

    return quadtree_root

def _build_volume_hierarchy(bins, m, n, p):
    # Aggregate bins into a hierarchy based on exponents [S1]
    # Placement of branching factors depends on data distribution [S1]
    current_level = bins
    for _ in range(p):
        current_level = _aggregate_8_fold(current_level)
    for _ in range(n - p):
        current_level = _aggregate_4_fold(current_level)
    for _ in range(m - n):
        current_level = _aggregate_2_fold(current_level)
    return current_level[0]

def _aggregate_8_fold(bins):
    parents = []
    for i in range(0, len(bins), 8):
        children = bins[i:i+8]
        parent = VolumeTreeNode(children)
        parent.total_raw_elements = sum(c.total_raw_elements for c in children)
        parent.total_filled_bins = sum(c.total_filled_bins for c in children)
        parent.avg_scalar = _weighted_avg([c.avg_scalar for c in children], [c.total_raw_elements for c in children])
        parent.var_scalar = _compute_variance(children)
        parents.append(parent)
    return parents

def _aggregate_4_fold(bins):
    parents = []
    for i in range(0, len(bins), 4):
        children = bins[i:i+4]
        parent = VolumeTreeNode(children)
        parent.total_raw_elements = sum(c.total_raw_elements for c in children)
        parent.total_filled_bins = sum(c.total_filled_bins for c in children)
        parent.avg_scalar = _weighted_avg([c.avg_scalar for c in children], [c.total_raw_elements for c in children])
        parent.var_scalar = _compute_variance(children)
        parents.append(parent)
    return parents

def _aggregate_2_fold(bins):
    parents = []
    for i in range(0, len(bins), 2):
        children = bins[i:i+2]
        parent = VolumeTreeNode(children)
        parent.total_raw_elements = sum(c.total_raw_elements for c in children)
        parent.total_filled_bins = sum(c.total_filled_bins for c in children)
        parent.avg_scalar = _weighted_avg([c.avg_scalar for c in children], [c.total_raw_elements for c in children])
        parent.var_scalar = _compute_variance(children)
        parents.append(parent)
    return parents

def _weighted_avg(values, weights):
    total_w = sum(weights)
    if total_w == 0: return 0.0
    return sum(v * w for v, w in zip(values, weights)) / total_w

def _compute_variance(children):
    # Variance of scalar field values across children [G]
    if not children: return 0.0
    n = len(children)
    mean = sum(c.avg_scalar for c in children) / n
    return sum((c.avg_scalar - mean) ** 2 for c in children) / n

def _build_quadtree(min_lon, max_lon, min_lat, max_lat, min_alt, max_alt, depth):
    node = QuadTreeNode(min_lon, max_lon, min_lat, max_lat, min_alt, max_alt)
    if depth == 0: return node
    mid_lon, mid_lat, mid_alt = (min_lon+max_lon)/2, (min_lat+max_lat)/2, (min_alt+max_alt)/2
    for i in range(4):
        node.children.append(_build_quadtree(
            min_lon if i < 2 else mid_lon, max_lon if i < 2 else max_lon,
            min_lat if i % 2 == 0 else mid_lat, max_lat if i % 2 == 0 else max_lat,
            min_alt, max_alt, depth - 1))
    return node

def _get_all_nodes(root):
    nodes = [root]
    for node in nodes:
        nodes.extend(node.children)
    return nodes

def _is_same_order_magnitude(a, b):
    return abs(math.log10(a) - math.log10(b)) <= 1.0

def _next_power_of_2(val):
    return int(math.ceil(math.log2(val))) if val > 0 else 0

def _create_bins(Nx, Ny, Nz):
    return [VolumeTreeNode() for _ in range(Nx * Ny * Nz)]

def _point_in_bounds(point, node):
    return node.min_lon <= point.lon <= node.max_lon and \
           node.min_lat <= point.lat <= node.max_lat and \
           node.min_alt <= point.alt <= node.max_alt
```

**Parameters:**
* $N_x, N_y, N_z$: Bin dimensions in longitude, latitude, and altitude directions. Must be powers of 2 [S1].

**Edge Cases and Pitfalls:**
* **Curvature:** Bins are not rectilinear in Cartesian space. The method ignores this effect during volume rendering because Earth's curvature is small for rendered bins, and lat/lon quadcells are nearly rectilinear except at high latitudes [S1].
* **Dynamic Data:** The bin structure and volume hierarchy are static in space. The method can be applied to moving volumetric elements only if the range of local spatial densities and the volume of the data do not change much over time [S1].

## Operating characteristics
* **Time Complexity:** The bin sort of non-uniform data points is $O(n)$, where $n$ is the number of points [S1].
* **Memory Complexity:** The hierarchy provides significant savings in memory space and retrieval cost since only data element coordinates for viewable bins at the appropriate LOD are retrieved [S1].
* **Strengths:** Efficiently supports different data types and spatial magnitudes. The bin sort is fast, and the hierarchy enables quick aggregation for detail management and view frustum culling [S1].
* **Limitations:** The structure is static in space, limiting applicability to highly dynamic data distributions. The approximation of ignoring Earth's curvature may introduce errors at high latitudes or for very high-resolution rendering of small bins [S1].

## Background
This method was presented by Jang, Ribarsky, Shaw, and Faust in 2002 as part of their work on View-Dependent Multiresolution Splatting [S1]. It particularizes to earth-based data, specifically atmospheric data and whole earth environments, where the atmosphere is a thin layer relative to the Earth's ellipsoid [S1]. The approach builds on the need for automatic generation of volume tree structures in environments with different data organizations and spatial magnitudes [S1].

## Sources
[S1] View-Dependent Multiresolution Splatting of Non-Uniform Data, https://doi.org/10.2312/vissym/vissym02/125-132, fetched 2026-10-30

# Quantized Voxel Projection

Also called: Object-order voxel projection, Quantized Voxel Projection with Precomputed Tables, Voxel Projection

## Overview
Quantized Voxel Projection is an object-order volume rendering algorithm for orthographic projections that accelerates voxel projection by quantizing voxel positions using precomputed lookup tables [S1]. It reduces the computational cost of determining which pixels a voxel projects onto, requiring only one addition and one addressing instruction per projected pixel in the best case [S1]. Unlike shear-warp rendering, it avoids blurring artifacts from resampling and artifacts from treating voxels as faces, while maintaining higher image quality than one-ray-per-voxel methods [S1].

## How it works
**Inputs:**
- A 3D volume dataset [S1].
- An orthographic projection matrix (or camera parameters defining the view direction and image plane) [S1].
- Image dimensions ($W \times H$) [S1].
- Subdivision size $n$ (typically 64 or 128) [S1].

**Outputs:**
- A rendered image (color and opacity buffer) [G].

**Data Structures:**
1.  **Preprocessing Table:** Indexed by subdivision class number [S1].
    -   **Class Number:** Stored in one octet (1 byte) [S1]. The number of classes rarely exceeds 100 [S1].
    -   **Point List:** An array of integer pixel indices relative to the current 4-pixel square [S1].
    -   **Edge Equation List:** A small list of edge parameters $(a, b, c)$ for classes crossed by Area of Effect (AOE) edges [S1].
2.  **Edge Equation Array:** Stores parameters $(a, b, c)$ for all AOE edges crossing the 4-pixel square [S1].
3.  **Image Dimensions:** Required to convert relative pixel coordinates to absolute image coordinates [S1].

**Preprocessing Steps:**
1.  **Define the 4-Pixel Square:** Identify the repetitive pattern of Areas of Effect (AOE) around a pixel. Quantization is reduced to a square formed by four neighboring pixels [S1].
2.  **Subdivision:** Subdivide this 4-pixel square into smaller regions of size $n \times n$ [S1].
3.  **Rasterization:** Compute intersections between the square subdivisions and all edges of all AOEs around the square. Result: one temporary edge list per subdivision [S1].
4.  **Segmentation/Classification:** Classify subdivisions based on their edge lists using a region-growing algorithm. Subdivisions with the same point list properties are grouped into a single class. Assign a class number to each subdivision [S1].
    -   **Empty Subdivisions:** Free of AOE edges [S1]. Share a single point list for any center falling within [S1].
    -   **Edge-Crossed Subdivisions:** Crossed by an AOE edge [S1]. Require additional computation during rendering [S1].
5.  **List Generation:**
    -   For each class, determine the **undecided pixel list** from the edge list [S1].
    -   Determine the **sure pixel list** by taking an arbitrary point in the square belonging to the class and finding all AOEs containing it [S1].
    -   For edge-crossed classes, store the parameters $(a, b, c)$ of the edge equations in an array. Associate an equation number with each undecided pixel [S1].

**Rendering Steps:**
1.  **Project Voxel Center:** For each voxel, calculate the projection of its center $C$ onto the image plane [S1].
2.  **Determine Subdivision:** Determine which subdivision the projected center $C$ falls into within the 4-pixel square [S1].
3.  **Retrieve Class:** Look up the class number for that subdivision in the preprocessing table [S1].
4.  **Process Sure Pixels:** Retrieve the precomputed point list of pixels (sure pixels) for that class. These pixels are definitively within the projection [S1].
5.  **Process Undecided Pixels:**
    -   Retrieve the list of undecided pixels and their associated equation numbers [S1].
    -   For each undecided pixel, perform an edge test using the stored edge parameters $(a, b, c)$ and the center coordinates $(x, y)$ relative to the square:
        $$a \cdot x + b \cdot y \geq -c \quad (5)$$
    -   If the test is true, include the pixel in the final projection list [S1].
6.  **Compute Pixel Coordinates:** For each pixel in the final projection list, compute its absolute coordinate in the image:
    $$\text{Pixel\_Coordinate} = \text{Square\_Coordinate} + A[i] \quad (4)$$
    Where $A$ is the array of integer values (relative offsets) associated with the subdivision, and $i$ is the index in the point list [S1]. $A[i]$ is derived from the image dimensions (e.g., for $512 \times 512$, pixel $(u,v)$ is $u \cdot 512 + v$) [S1].
7.  **Render:** Update the image buffer for the computed pixel coordinates with the voxel's contribution [S1].

**Formulas:**
- Edge Test: $a \cdot x + b \cdot y \geq -c$, where $(a, b, c)$ are edge parameters and $(x, y)$ are the fractional coordinates of the projected voxel center relative to the 4-pixel square [S1].
- Pixel Addressing: $\text{Pixel\_Coordinate} = \text{Square\_Coordinate} + A[i]$, where $\text{Square\_Coordinate}$ is the base index of the 4-pixel square, $A[i]$ is the precomputed relative offset for the $i$-th pixel, and $i$ is the list index [S1].

**Parameters:**
- Subdivision size $n$: The dimension of the square subdivisions used for quantization. Typical values are 64 or 128. A size of 64 results in a 4 Kb table size; 128 results in 16 Kb [S1].

**Pitfalls:**
- Cache Misses: The algorithm accesses preprocessed tables multiple times per voxel. If tables are too large, they will not fit in the data cache, degrading performance significantly [S1].
- Memory Addressing: Naive implementation storing two relative coordinates per pixel is inefficient. Instead, pixels are addressed by a single integer coordinate related to the square, requiring image dimensions to be known [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def preprocess(image_width, image_height, subdivision_size):
    """
    Preprocesses the image plane to build lookup tables for fast projection.
    """
    n = subdivision_size
    num_subs = n * n
    class_map = [0] * num_subs
    classes = {}
    class_id = 0
    # [G] Edge parameters (a, b, c) for the projection kernel are computed from the AOE geometry
    aoe_edges = [] 

    # Step 1 & 2: Rasterization & Segmentation/Classification
    for i in range(num_subs):
        sub_x, sub_y = i % n, i // n
        edges_in_sub = []
        for idx, (a, b, c) in enumerate(aoe_edges):
            # Check if edge crosses the subdivision bounds
            if a * sub_x + b * sub_y < -c or a * (sub_x + 1) + b * (sub_y + 1) >= -c:
                edges_in_sub.append(idx)
        edge_key = tuple(sorted(edges_in_sub))
        if edge_key not in classes:
            classes[edge_key] = class_id
            class_id += 1
        class_map[i] = classes[edge_key]

    # Step 3: List Generation
    class_data = {}
    for edge_key, cid in classes.items():
        sure_pixels = []
        undecided_pixels = []
        eq_indices = []
        # Arbitrary point in subdivision (center)
        ref_x, ref_y = 0.5 / n, 0.5 / n
        for px in range(4):
            for py in range(4):
                pixel_idx = px * image_width + py
                # Check if pixel is inside all AOEs
                inside = all(a * ref_x + b * ref_y >= -c for a, b, c in aoe_edges)
                if inside:
                    sure_pixels.append(pixel_idx)
                else:
                    # Check if affected by edges in this class
                    affected = False
                    eq_idx = -1
                    for idx in edge_key:
                        a, b, c = aoe_edges[idx]
                        if abs(a * ref_x + b * ref_y + c) < 1e-6:
                            affected = True
                            eq_idx = idx
                            break
                    if affected:
                        undecided_pixels.append(pixel_idx)
                        eq_indices.append(eq_idx)
        class_data[cid] = {'sure': sure_pixels, 'undecided': undecided_pixels, 'eq_indices': eq_indices}

    return class_map, class_data, aoe_edges, image_width, image_height

def render(volume, class_map, class_data, aoe_edges, image_width, image_height, subdivision_size):
    """
    Renders the volume using quantized voxel projection.
    """
    image = [0.0] * (image_width * image_height)
    n = subdivision_size
    for voxel in volume:
        if voxel.value == 0:
            continue
        # Project center (orthographic)
        cx, cy = voxel.center_x, voxel.center_y
        # Determine subdivision in 4-pixel square
        square_x, square_y = int(cx) % 4, int(cy) % 4
        sub_x, sub_y = (cx % 1) * n, (cy % 1) * n
        sub_idx = int(sub_y) * n + int(sub_x)
        cid = class_map[sub_idx]
        data = class_data[cid]
        square_base = (int(cx) // 4) * 4 * image_width + (int(cy) // 4) * 4

        # Process sure pixels
        for i, p_idx in enumerate(data['sure']):
            abs_idx = square_base + p_idx
            image[abs_idx] = voxel.value  # [G] Standard compositing logic

        # Process undecided pixels
        x, y = cx % 1, cy % 1
        for i, p_idx in enumerate(data['undecided']):
            eq_idx = data['eq_indices'][i]
            a, b, c = aoe_edges[eq_idx]
            # Edge test: a*x + b*y >= -c
            if a * x + b * y >= -c:
                abs_idx = square_base + p_idx
                image[abs_idx] = voxel.value  # [G] Standard compositing logic
    return image
```

## Subtopics

### [Quantized Splatting](24003-quantized-splatting.md)
Quantized Splatting is an object-order volume rendering algorithm that accelerates the calculation of voxel contributions to the screen plane by using precomputed lookup tables based on subdivided pixel areas of effect. It sets itself apart from standard splatting by reducing the per-pixel computational cost to two addressing instructions and one integer addition, achieving interactive frame rates where traditional fuzzy splatting is too slow. It builds on Quantized Voxel Projection by applying similar quantization principles to fuzzy splats rather than hexagonal projections.

## Operating characteristics
- **Time Complexity:** The rendering step requires one addition and one addressing instruction per projected pixel in the best case (empty subdivision) [S1]. For edge-crossed subdivisions, it requires two multiplications, one addition, and one comparison per undecided pixel [S1]. The more subdivisions, the higher the probability of falling into empty subdivisions, so the additional computation does not increase rendering time perceptibly [S1].
- **Memory Complexity:** The preprocessing table size depends on the subdivision size. A subdivision size of 64 results in a 4 Kb table size; 128 results in 16 Kb [S1]. The number of classes rarely exceeds 100, so one octet per subdivision is sufficient [S1].
- **Performance:** The algorithm is well-suited for low-end platforms when no hardware acceleration is available [S1]. It avoids cache misses if tables are kept small enough to fit in the data cache [S1].
- **Strengths:** Fast projection processing; avoids blurring artifacts from resampling (unlike shear-warp); avoids artifacts from treating voxels as faces; allows coherent memory runs (unlike image-order techniques); high image quality [S1].
- **Limitations:** Requires preprocessing; table size must be carefully chosen to balance cache fit and speed; requires image dimensions to be known for pixel addressing [S1].

## Background
Quantized Voxel Projection was introduced to accelerate volume rendering with orthographic projections, addressing the high computational cost of voxel projection in large datasets [S1]. It was developed as an alternative to shear-warp rendering, which, while fast, suffers from blurring and quality limitations [S1]. The method leverages the repetitive nature of Areas of Effect in orthographic projections to precompute pixel lists, enabling interactive frame rates even on low-end platforms [S1].

## Sources
[S1] Accelerating volume rendering with quantized voxels, https://doi.org/10.1145/353888.353900, fetched 2026-10-29

# Page Assignment and Merging

Also called: Gaussian Page Grouping, Mesh-to-Page Mapping

## Overview
Page Assignment and Merging partitions a 3D Gaussian Splatting scene into fixed-size memory pages mapped to a proxy triangular mesh, enabling virtual memory paging for scenes exceeding system RAM [S1]. It differs from sibling methods like Progressive Partitioning [8057-progressive-partitioning-for-large-scale-3dgs.md] and Chunking [8353-large-scene-reconstruction-via-chunking.md] by explicitly linking pages to mesh topology and using random ellipsoid sampling to handle inter-page Gaussian overlaps, rather than relying solely on axis-aligned bounding boxes or hierarchical octrees [S1][G].

## How it works
The method consists of three phases: initial page assignment via mesh subdivision, greedy page merging, and page linking to handle overlapping Gaussians [S1].

### Inputs and Outputs
- **Inputs**: A set of 3D Gaussians (position, scale, rotation, opacity, color), a proxy triangular mesh representing the scene geometry, and a target page size $N_{page}$ (number of Gaussians per page) [S1].
- **Outputs**: A mapping of each Gaussian to a page ID, a list of page-to-page links, and a memory layout where Gaussians are grouped by page ID [S1].

### Data Structures
- **Page**: A contiguous block of memory holding up to $N_{page}$ Gaussian properties [S1]. If a page has fewer than $N_{page}$ Gaussians, it is padded with zero-property Gaussians (all properties zeroed) to maintain fixed-size alignment [S1].
- **Mesh Face**: Each triangle in the proxy mesh is associated with a page ID [S1]. Initially, each face may map to one or no pages [S1].
- **Page Link**: A bidirectional or unidirectional reference between two page IDs, indicating that if one page is visible, the other must also be loaded [S1].

### Step 1: Initial Page Assignment and Subdivision
1. **Initial Mapping**: Assign each Gaussian to the page corresponding to the mesh face nearest to its mean position [S1]. Initially, each mesh face gets a separate page [S1].
2. **Subdivision**: If a face accumulates more Gaussians than $N_{page}$, subdivide the face [S1]:
   - Select an edge of the triangle.
   - Add a new vertex at the midpoint of the selected edge.
   - Split the triangle into two new triangles.
   - Reassign Gaussians to the new faces based on proximity to their means.
   - Repeat subdivision until no face exceeds $N_{page}$ Gaussians [S1].
3. **Mitigating Degeneracy**: To prevent thin triangles and T-junctions caused by floating-point inaccuracies during repeated subdivisions, rotate the vertex order and choose different edges for subsequent subdivisions on adjacent faces [S1]. This is a heuristic to reduce artifacts but is not optimal [S1].

### Step 2: Greedy Page Merging
1. **Merge Neighbors**: Merge pages associated with neighboring mesh faces to approach the target size $N_{page}$ without exceeding it [S1].
   - Use a greedy breadth-first search starting from small pages [S1].
   - Merge with adjacent faces' pages if the combined count $\le N_{page}$ [S1].
2. **Handle Isolated Pages**: If a page remains under $N_{page}$ and has no unmerged neighbors, select a nearby page (spatially close) to merge with [S1].
3. **Overflow Handling**: If adding a neighbor exceeds $N_{page}$, do not merge directly [S1]. Instead, use the current page as the basis for a new merged page and add more neighbors to it until the limit is reached [S1].
4. **Memory Grouping**: Once assigned, Gaussians are grouped in memory by page ID [S1]. Unassigned faces (those with no Gaussian mean match) are marked as inactive [S1].

### Step 3: Page Linking
Since 3D Gaussians are ellipsoids that may extend into neighboring pages, naive visibility culling might incorrectly hide visible Gaussians [S1]. Page linking establishes dependencies between pages [S1].
1. **Sampling**: For each Gaussian, generate $K$ random points uniformly in a unit sphere using spherical coordinates $(\theta, \phi)$:
   $$
   x = \sin(\theta) \cos(\phi) \\
   y = \sin(\theta) \sin(\phi) \\
   z = \cos(\theta)
   $$
   where $\theta \in [0, \pi]$ and $\phi \in [0, 2\pi)$ [S1].
2. **Transform**: Apply the Gaussian's scale, rotation, and translation transforms to these points to map them into the Gaussian's ellipsoid [S1]. Note that the distribution is non-uniform within the ellipsoid due to the initial uniform sampling in the unit sphere [S1].
3. **Nearest Face**: For each transformed point, identify the nearest face on the proxy mesh [S1].
4. **Link Establishment**:
   - Let $P_G$ be the page ID assigned to the Gaussian [S1].
   - Let $P_F$ be the page ID of the nearest mesh face for a sample point [S1].
   - If $P_G \neq P_F$, establish a link between page $P_G$ and page $P_F$ [S1].
   - If a mesh face is not yet assigned to a page, mark it with the page ID that has the most sample points close to it [S1].
   - If multiple pages overlap a single face, the page with the most overlap takes precedence, and other overlapping pages are linked to it [S1].
5. **Visibility Rule**: When a page is determined to be visible (e.g., via frustum culling or screen-space coverage), all linked pages must also be loaded into GPU memory [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def assign_pages_and_merge(gaussians, mesh_faces, target_page_size, samples_per_gaussian=100):
    """
    Assigns Gaussians to pages, merges them, and establishes page links.
    Args:
        gaussians: List of dicts with keys 'id', 'mean' (3,), 'scale' (3,), 'rotation' (3,3), 'translation' (3,)
        mesh_faces: List of dicts with keys 'id', 'vertices' (3,3)
        target_page_size: int
        samples_per_gaussian: int
    Returns:
        gaussian_to_page: dict mapping g_id to page_id
        final_page_layout: dict mapping page_id to list of gaussian dicts (padded)
        page_links: set of tuples (page_id_a, page_id_b)
    """
    # Step 1: Initial Assignment
    gaussian_to_page = {}
    face_to_gaussians = {f['id']: [] for f in mesh_faces}
    face_to_page_id = {}
    page_counter = 0
    
    for f in mesh_faces:
        face_to_page_id[f['id']] = page_counter
        page_counter += 1

    for g in gaussians:
        min_dist = float('inf')
        nearest_face = None
        for f in mesh_faces:
            centroid = [sum(v[i] for v in f['vertices']) / 3.0 for i in range(3)]
            dist = math.sqrt(sum((g['mean'][i] - centroid[i])**2 for i in range(3)))
            if dist < min_dist:
                min_dist = dist
                nearest_face = f
        face_to_gaussians[nearest_face['id']].append(g['id'])
        gaussian_to_page[g['id']] = face_to_page_id[nearest_face['id']]

    # Step 2: Subdivision
    faces_to_process = list(mesh_faces)
    while faces_to_process:
        face = faces_to_process.pop(0)
        while len(face_to_gaussians[face['id']]) > target_page_size:
            v0, v1, v2 = face['vertices']
            mid = [(v0[i] + v1[i]) / 2.0 for i in range(3)]
            new_face1 = {'id': f"{face['id']}_1", 'vertices': [v0, v1, mid]}
            new_face2 = {'id': f"{face['id']}_2", 'vertices': [v0, mid, v2]}
            face_to_page_id[new_face1['id']] = page_counter; page_counter += 1
            face_to_page_id[new_face2['id']] = page_counter; page_counter += 1
            faces_to_process.extend([new_face1, new_face2])

            g_ids = face_to_gaussians.pop(face['id'])
            face_to_gaussians[new_face1['id']] = []
            face_to_gaussians[new_face2['id']] = []

            c1 = [sum(v[i] for v in new_face1['vertices']) / 3.0 for i in range(3)]
            c2 = [sum(v[i] for v in new_face2['vertices']) / 3.0 for i in range(3)]

            for gid in g_ids:
                g = next(g for g in gaussians if g['id'] == gid)
                d1 = math.sqrt(sum((g['mean'][i] - c1[i])**2 for i in range(3)))
                d2 = math.sqrt(sum((g['mean'][i] - c2[i])**2 for i in range(3)))
                target = new_face1 if d1 < d2 else new_face2
                face_to_gaussians[target['id']].append(gid)
                gaussian_to_page[gid] = face_to_page_id[target['id']]

    # Step 3: Merging (Greedy breadth-first)
    page_to_gaussians = {}
    for gid, pid in gaussian_to_page.items():
        page_to_gaussians.setdefault(pid, []).append(gid)

    merged_pages = {}
    used_pages = set()
    pages_by_size = sorted(page_to_gaussians.items(), key=lambda x: len(x[1]))

    for pid, g_list in pages_by_size:
        if pid in used_pages:
            continue
        current_gaussians = list(g_list)
        current_id = pid
        used_pages.add(pid)

        candidates = [(p, page_to_gaussians[p]) for p in page_to_gaussians if p not in used_pages]
        current_centroid = [sum(gaussians[g]['mean'][i] for g in current_gaussians) / len(current_gaussians) for i in range(3)]
        candidates.sort(key=lambda x: math.sqrt(sum((current_centroid[i] - (sum(gaussians[g]['mean'][i] for g in x[1]) / len(x[1])))**2 for i in range(3))))

        for cand_pid, cand_g in candidates:
            if len(current_gaussians) + len(cand_g) <= target_page_size:
                current_gaussians.extend(cand_g)
                used_pages.add(cand_pid)
                for gid in cand_g:
                    gaussian_to_page[gid] = current_id
            else:
                new_id = page_counter; page_counter += 1
                merged_pages[new_id] = cand_g
                used_pages.add(cand_pid)
                for gid in cand_g:
                    gaussian_to_page[gid] = new_id
                continue
        merged_pages[current_id] = current_gaussians

    # Step 4: Page Linking
    page_links = set()
    for g in gaussians:
        pid = gaussian_to_page[g['id']]
        theta = [random.uniform(0, math.pi) for _ in range(samples_per_gaussian)]
        phi = [random.uniform(0, 2 * math.pi) for _ in range(samples_per_gaussian)]
        points = [(math.sin(t) * math.cos(p), math.sin(t) * math.sin(p), math.cos(t)) for t, p in zip(theta, phi)]

        transformed = []
        for pt in points:
            scaled = [pt[i] * g['scale'][i] for i in range(3)]
            rotated = [sum(scaled[j] * g['rotation'][j][i] for j in range(3)) for i in range(3)]
            translated = [rotated[i] + g['mean'][i] for i in range(3)]
            transformed.append(translated)

        for pt in transformed:
            min_dist = float('inf')
            nearest_face = None
            for f in mesh_faces:
                centroid = [sum(v[i] for v in f['vertices']) / 3.0 for i in range(3)]
                dist = math.sqrt(sum((pt[i] - centroid[i])**2 for i in range(3)))
                if dist < min_dist:
                    min_dist = dist
                    nearest_face = f
            if nearest_face is None: continue

            face_pid = face_to_page_id.get(nearest_face['id'])
            if face_pid is not None and face_pid != pid:
                page_links.add(tuple(sorted((pid, face_pid))))

    # Padding
    zero_gaussian = {'id': None, 'mean': [0,0,0], 'scale': [0,0,0], 'rotation': [[1,0,0],[0,1,0],[0,0,1]], 'translation': [0,0,0]}
    final_page_layout = {}
    for pid, g_list in merged_pages.items():
        padded = list(g_list) + [zero_gaussian] * (target_page_size - len(g_list))
        final_page_layout[pid] = padded

    return gaussian_to_page, final_page_layout, page_links
```

### Parameters
- **Target Page Size ($N_{page}$)**: The maximum number of Gaussians per page. Not given in the sources. [G]
- **Sample Points per Gaussian ($K$)**: Number of random points generated per Gaussian for page linking. Not given in the sources. [G]

### Edge Cases and Pitfalls
- **Thin Triangles**: Repeated subdivisions can create degenerate triangles [S1]. Mitigated by rotating vertex order and choosing different edges, but T-junctions may still occur due to floating-point inaccuracies [S1].
- **Non-Uniform Sampling**: Random points in a unit sphere, when transformed to an ellipsoid, do not yield a uniform distribution within the ellipsoid [S1]. This is an approximation and may miss some overlaps [S1].
- **Zero-Property Gaussians**: Padding with zero-property Gaussians allows for easy culling but wastes memory if pages are significantly underfilled [S1].

## Subtopics

### Page Linking
A technique to handle overlapping 3D Gaussians that extend into surrounding pages, preventing incorrect invisibility marking by establishing uni- or bi-directional links between pages [S1]. It uses random sampling within Gaussian ellipsoids to find intersecting mesh faces and links the corresponding pages [S1]. Choose this when handling overlapping Gaussians efficiently to avoid O(n^2) pairwise intersection tests [S1]. It has O(n) time complexity, where n is the number of Gaussians or points processed [S1].

### Submap Merging
A method for merging multiple submaps (chunks of Gaussians) into a single coherent map by deduplicating Gaussians based on spatial proximity [S2, unofficial]. It uses a FAISS index for efficient nearest-neighbor search [S2, unofficial]. Choose this when integrating Gaussians from different training segments or submaps [S2, unofficial]. It involves initializing a FAISS index, searching for nearest neighbors, and filtering duplicates based on a radius threshold (default 0.0001) [S2, unofficial]. Points are then downsampled and outlier removal is applied [S2, unofficial].

## Operating characteristics
- **Time Complexity**: Page assignment and merging is dominated by the initial face-Gaussian assignment and the merging process [S1]. Page linking has O(n) complexity, where n is the number of Gaussians, assuming constant-time nearest-face queries [S1]. Naive ellipsoid intersection testing would be O(n^2), but the proxy mesh approximation avoids this [S1].
- **Memory Complexity**: Memory usage is proportional to the number of pages times the page size [S1]. Padding with zero-property Gaussians ensures fixed-size pages but may lead to some memory waste if pages are sparsely populated [S1].
- **Performance**: Enables virtual memory paging, allowing scenes larger than system RAM to be rendered [S1]. Performance depends on the efficiency of page fault handling and the accuracy of page linking (fewer links mean less memory loaded) [S1].
- **Strengths**: Scalable to large scenes, simple implementation, effective culling [S1].
- **Limitations**: Approximate page linking may miss some overlaps or create unnecessary links [S1]. Subdivision artifacts may require post-processing [S1].

## Background
Page Assignment and Merging was introduced in the context of large-scale 3D Gaussian Splatting to address memory limitations [S1]. It builds on the concept of virtual memory for 3DGS, where Gaussians are stored in memory-mapped files and loaded on demand [S1]. The method was developed to efficiently manage the spatial distribution of Gaussians and handle their overlapping nature in large scenes [S1].

## Sources
[S1] Virtual memory for 3D Gaussian Splatting, https://zenodo.org/records/19690968, fetched 2026-10-26
[S2] VladimirYugay/Gaussian-SLAM, https://github.com/VladimirYugay/Gaussian-SLAM, fetched 2026-10-27 (unofficial)

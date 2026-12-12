# Shading and Context Visualization Modes

Also called: Focus and Context Shading

## Overview
Shading and Context Visualization Modes separates volume data into focus (primary interest) and context (surrounding structure) clusters to reduce visual clutter in complex multiclassified volumes [S1, unofficial]. It applies a single global shading model to both layers while converting context colors to grayscale and modulating context opacity based on cluster hierarchy depth, thereby enhancing the perceptual contrast of the colored focus [S1, unofficial]. It differs from siblings like [Lit Sphere Shading](785-lit-sphere-shading.md) by structuring the rendering pipeline around semantic cluster layers rather than applying a uniform stylized lighting pass to the entire volume [S1, unofficial].

## How it works
The method operates on a pre-segmented volume where voxels are classified into focus and context clusters [S1, unofficial].

**Inputs:**
- Volume data with classification labels [S1, unofficial].
- Focus cluster center and bounding box [S1, unofficial].
- Context cluster hierarchy (depth levels) [S1, unofficial].
- Shading type parameter $\Sigma \in \{\text{Phong}, \text{E+A}, \text{E+A+S}\}$ [S1, unofficial].
- Context visualization mode $\Omega \in \{\text{All Voxels}, \text{Boundary Voxels}, \text{Bounding Boxes}\}$ [S1, unofficial].

**Outputs:**
- Final color $c$ and opacity $\alpha$ for each fragment [S1, unofficial].

**Data Structures:**
- **Context Cluster Hierarchy:** A tree where nodes represent clusters, storing `depth` (ghosting depth) and base color [S1, unofficial].
- **Gradient Modulation Transfer Function (GMTF):** A function mapping local gradient magnitude to a width/opacity factor for boundary context [S1, unofficial].

**Formulas:**
The final fragment color $c$ and opacity $\alpha$ are computed per sample as:
$$c = \begin{cases} c_{\text{shade}} & \text{if sample} \in F \\ c_{\text{gray}} \odot c_{\text{shade}} & \text{if sample} \in C \end{cases}$$
$$\alpha = \begin{cases} 1.0 & \text{if sample} \in F \\ \alpha_{\text{depth}} \cdot g_{\text{GMTF}} & \text{if sample} \in C \end{cases}$$
where $c_{\text{shade}}$ is the result of the global shading model $\Sigma$, $c_{\text{gray}}$ is the grayscale conversion of the context cluster's base color, $\odot$ denotes component-wise multiplication, $\alpha_{\text{depth}}$ decreases with hierarchy depth, and $g_{\text{GMTF}}$ modulates boundary context width/opacity [S1, unofficial].

**Steps:**
1. **Camera Setup:** Compute view reference point as the center of the focus clusters [S1, unofficial]. Compute projection window as the bounding box of the union of focus and all context clusters [S1, unofficial].
2. **Context Opacity Pre-computation (Parser Stage):** If $\Omega = \text{Bounding Boxes}$, set Context Transfer Function (CTF) opacity to zero to prevent context voxels from being rendered during texture slicing [S1, unofficial]. If $\Omega = \text{Boundary Voxels}$, compute GMTF factor $g$ for each context voxel based on its gradient magnitude [S1, unofficial]. Modulate context surface width/opacity using $g$; deeper hierarchy levels (higher ghosting depth) yield thinner, more transparent surfaces [S1, unofficial]. If $\Omega = \text{All Voxels}$, render context voxels with standard opacity derived from their cluster hierarchy depth [S1, unofficial].
3. **Fragment Shader Execution (Per Sample):** Determine if the current sample belongs to Focus ($F$) or Context ($C$) [S1, unofficial]. Compute shading using the global parameter $\Sigma$ for both layers [S1, unofficial]. Convert context cluster colors to grayscale to enhance contrast with the colored focus [S1, unofficial]. Apply per-plane opacity modulation to proxy polygons located in front of the focus bounding box to increase foreground context transparency [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def normalize(v):
    mag = math.sqrt(v[0]**2 + v[1]**2 + v[2]**2)
    if mag == 0.0: return (0.0, 0.0, 0.0)
    return (v[0]/mag, v[1]/mag, v[2]/mag)

def phong_shading(normal, value):
    # Standard Phong approximation; coefficients depend on transfer function [G]
    diffuse = max(0.0, normal[0] * 0.5 + 0.5)
    return (diffuse, diffuse, diffuse)

def emission_absorption(value):
    # Emission scales with value, absorption scales inversely [G]
    return (value, value, value)

def emission_absorption_shading(normal, value):
    shade = phong_shading(normal, value)
    emit = emission_absorption(value)
    return (shade[0]*emit[0], shade[1]*emit[1], shade[2]*emit[2])

def rgb_to_grayscale(rgb):
    # Standard luminance weights [G]
    gray_val = 0.299*rgb[0] + 0.587*rgb[1] + 0.114*rgb[2]
    return (gray_val, gray_val, gray_val)

def compute_gmtf(gradient):
    # Maps gradient magnitude to a 0-1 modulation factor [G]
    mag = math.sqrt(gradient[0]**2 + gradient[1]**2 + gradient[2]**2)
    return min(1.0, mag / 0.5)

def shading_and_context_visualization_mode(sample, focus_cluster_ids, context_hierarchy, shading_type, context_mode):
    """
    sample: dict with 'value', 'gradient', 'cluster_id'
    focus_cluster_ids: set of cluster IDs belonging to focus
    context_hierarchy: dict mapping cluster_id to {'depth': int, 'color': (r,g,b)}
    shading_type: str ('Phong', 'E+A', 'E+A+S')
    context_mode: str ('All Voxels', 'Boundary Voxels', 'Bounding Boxes')
    """
    cluster_id = sample['cluster_id']
    is_focus = cluster_id in focus_cluster_ids
    
    if is_focus:
        normal = normalize(sample['gradient'])
        if shading_type == 'Phong':
            color = phong_shading(normal, sample['value'])
        elif shading_type == 'E+A':
            color = emission_absorption(sample['value'])
        elif shading_type == 'E+A+S':
            color = emission_absorption_shading(normal, sample['value'])
        final_color = color
        alpha = 1.0
    else:
        cluster_info = context_hierarchy[cluster_id]
        depth = cluster_info['depth']
        base_color = cluster_info['color']
        gray_color = rgb_to_grayscale(base_color)
        
        normal = normalize(sample['gradient'])
        if shading_type == 'Phong':
            shade = phong_shading(normal, sample['value'])
        elif shading_type == 'E+A':
            shade = emission_absorption(sample['value'])
        elif shading_type == 'E+A+S':
            shade = emission_absorption_shading(normal, sample['value'])
            
        context_color = (gray_color[0]*shade[0], gray_color[1]*shade[1], gray_color[2]*shade[2])
        
        if context_mode == 'Bounding Boxes':
            alpha = 0.0
        elif context_mode == 'Boundary Voxels':
            gmtf_factor = compute_gmtf(sample['gradient'])
            depth_factor = 1.0 / (1.0 + depth)
            alpha = gmtf_factor * depth_factor
        else:
            alpha = 1.0 / (1.0 + depth)
            
        final_color = context_color
        alpha = max(0.0, min(1.0, alpha))

    return final_color, alpha
```

**Edge Cases and Pitfalls:**
- **Zero Gradient Magnitude:** When the gradient magnitude is zero, normalization fails; the shader must return a default normal or skip shading [G].
- **Boundary Overlap:** If focus cluster boundaries are ill-defined, context bounding boxes may incorrectly overlap focus data, requiring careful parser culling [G].

## Subtopics

### [3-D Contextual Shading (5x5x5)](20379-3-d-contextual-shading-5x5x5.md)
A method for binary voxel models that uses a divide-and-conquer strategy to estimate surface normals from a 3x3x3 neighborhood. It represents the neighborhood with three orthogonal 3x3 planes, computes 2D normal vectors for the 256 possible patterns in each plane into a lookup table, and combines them at runtime. To handle ambiguous cases, multiple normal vectors are encoded and selected based on the viewing direction quadrant. It also adds diagonal vectors from occupied corner voxels to account for vertex-adjacent influences neglected by the orthogonal planes. It achieves a mean error of 0.0337 and standard deviation of 0.0518 compared to polygon models, performing slightly better than gray-level methods near corners. Choose this variant when real-time performance on standard hardware is required and memory constraints limit lookup table size.

### [3-D Contextual Shading (5x5x5)](20379-3-d-contextual-shading-5x5x5.md)
An extension of the 3x3x3 method using a 5x5x5 neighborhood to capture smoother surface inclinations. It sets itself apart by employing systematic elimination of interior and redundant entries to reduce effective combinations to fewer than 1,000, keeping lookup table sizes manageable. Choose this variant when higher surface smoothness is required and memory constraints allow the reduced lookup table.

## Operating characteristics
- **Lookup Table Size:** The 3x3x3 method requires a small lookup table of 256 entries per plane [S2, unofficial]. The 5x5x5 method requires a reduced lookup table of fewer than 1,000 entries [S2, unofficial].
- **Performance:** Real-time performance is achievable for the 3x3x3 method on standard hardware [S2, unofficial].
- **Strengths:** Enhances perception of complex structures by separating focus and context; reduces visual clutter; real-time capable [S1, unofficial][S2, unofficial].
- **Limitations:** Requires pre-segmentation of focus and context; context shading may obscure fine details if opacity is not carefully tuned [S1, unofficial].

## Background
The specific 3-D contextual shading methods (3x3x3 and 5x5x5) were developed by Chen et al. in the mid-1990s to overcome the limitations of existing methods like Hohne’s gray-scale shading, which was sensitive to distance value distributions [S2, unofficial]. The 3x3x3 method was designed for binary voxel models, while the 5x5x5 method extended this to larger neighborhoods with optimized pattern reduction [S2, unofficial].

## Sources
[S1] Structural focus+context rendering of multiclassified volume data, http://hdl.handle.net/2117/86811, fetched 2026-10-26 (unofficial)
[S2] Simple visualization techniques for die casting part and die design. Final report, July 1, 1995--September 30, 1997, https://digital.library.unt.edu/ark:/67531/metadc690873/?q=voxelization triangle mesh, fetched 2026-10-28 (unofficial)

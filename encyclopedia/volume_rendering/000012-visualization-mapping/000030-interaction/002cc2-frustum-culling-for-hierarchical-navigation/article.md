# Frustum Culling for Hierarchical Navigation

Also called: Context-aware Frustum Culling, Focus and Context with Interactive Filtering, Frustum Culling in Navigation, Interactive Filtering

## Overview
Frustum Culling for Hierarchical Navigation is a focus-and-context technique designed to reduce visual clutter during the exploration of large, hierarchical datasets by culling nodes outside the current viewing frustum from the primary rendering window [S1]. It distinguishes itself from standard geometric culling by synchronizing the culling state with interactive selection mechanisms in coordinated 2D views (overview maps and treemaps), ensuring that culled data remains visible as contextual cues rather than disappearing entirely [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Current Level of Detail (LOD) hierarchy, viewing frustum parameters, and 2D view states [S1].
*   **Output:** Rendered 3D window containing visible nodes; updated 2D views where culled nodes are greyed out and non-selectable [S1].

**Data Structures:**
The method operates on a hierarchical dataset organized by Level of Detail (LOD) [S1]. Each node contains a 3D bounding volume for frustum intersection tests, a point location for the overview map, and a corresponding rectangle region for the treemap [S1]. The viewing frustum is defined by standard projection parameters [G]. The 2D views consist of an overview map tracking point locations and a treemap tracking rectangular regions [S1].

**Algorithm Steps:**
1. Identify nodes in the current LOD that are outside the viewing frustum [S1].
2. Cull these nodes from the rendering window (no squares drawn at their point locations) [S1].
3. Deactivate these nodes from selection [S1].
4. Draw line segments through their point locations in the overview map to show the cut for context [S1].
5. Fill their corresponding rectangle regions with grey colors in the treemap to provide context [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def update_hierarchical_navigation(lod_nodes, frustum, overview_map, treemap):
    """
    Updates rendering and 2D views based on frustum culling.
    Assumes frustum.intersects(bounding_volume) performs a standard axis-aligned bounding box vs frustum plane test [G].
    Assumes overview_map and treemap expose draw_square, draw_line_segment, and draw_rectangle.
    """
    render_queue = []
    for node in lod_nodes:
        is_visible = frustum.intersects(node.bounding_volume)
        if is_visible:
            render_queue.append(node.geometry)
            overview_map.draw_square(node.point_location)
            treemap.draw_rectangle(node.rectangle, color=node.default_color)
        else:
            overview_map.draw_line_segment(node.point_location)
            treemap.draw_rectangle(node.rectangle, color="grey")
    return render_queue
```
[G] The returned `render_queue` is passed to the standard rendering pipeline, and the 2D view methods update their respective display buffers.

**Parameters:**
*   **Context Color:** Grey is used for rectangle regions of culled nodes in the treemap [S1].

**Edge Cases and Pitfalls:**
*   **Boundary Precision:** Nodes exactly on the frustum boundary should be treated as visible to prevent flickering during navigation [G].
*   **Selection Consistency:** The selection state in the 2D views must strictly mirror the frustum culling state to prevent users from selecting data not visible in the 3D view [G].

### Subtopics
*   **Interactive Filtering:** The specific implementation of culling nodes based on the viewing frustum and updating 2D views accordingly. It sets itself apart by keeping contextual lines and greyed-out regions rather than hiding data completely [S1]. Choose this when maintaining orientation during hierarchical navigation is more important than maximizing the detail of the visible subset [S1]. [Interactive Filtering](1648-cropping.md)
*   **Direct Transformation:** A complementary technique allowing users to translate, scale, and rotate the 3D volume and 2D maps [S1]. It sets itself apart by providing direct geometric manipulation of the view space rather than filtering data visibility [G]. Choose this when fine-grained control over the view is required [S1]. [Direct Transformation](3001-focus-context-visualization-via-deformation.md)
*   **Siblings:** [Cropping](1648-cropping.md), [3D Cursor](1655-3d-cursor.md), [Focus+Context Visualization via Deformation](3001-focus-context-visualization-via-deformation.md), [Dynamic Focus+Context Framework](5844-dynamic-focus-context-framework.md), [Selection and Manipulation](7919-selection-and-manipulation.md), [Regions of Emphasis (Opacity Modulation)](13967-regions-of-emphasis-opacity-modulation.md), [Focus+Context via Opacity Modulation](14264-focus-context-via-opacity-modulation.md), [Structural and Glyph-based Visualization](14815-structural-and-glyph-based-visualization.md), [Interactive UI for Volume Rendering](18728-interactive-ui-for-volume-rendering.md), [Masking with Gaussian Transition](20849-masking-with-gaussian-transition.md).

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [S1]
*   **Memory Complexity:** Not given in the sources. [S1]
*   **Strengths:** Reduces visual clutter significantly during navigation; maintains user orientation by showing context in 2D views; prevents selection errors by deactivating culled nodes [S1].
*   **Limitations:** Not given in the sources. [S1]
*   **When to use:** When navigating large hierarchical datasets where visual clutter obscures the current focus [S1].
*   **When not to use:** Not given in the sources. [S1]

## Background
This technique originates from the "Hierarchical Navigation Interface" (HNI) presented by Wang et al. in 2005 [S1]. It was developed to address the challenges of visualizing large and high-dimensional datasets, where focus-and-context techniques are employed to assist users in data exploration and Level of Detail (LOD) selection [S1]. The method integrates interactive filtering with coordinated 2D views (overview map and treemap) to provide a seamless navigation experience [S1].

## Sources
[S1] Hierarchical Navigation Interface: Leveraging Multiple Coordinated Views, https://academicweb.nd.edu/~cwang11/papers/iv05-hni.pdf, fetched 2026-10-30

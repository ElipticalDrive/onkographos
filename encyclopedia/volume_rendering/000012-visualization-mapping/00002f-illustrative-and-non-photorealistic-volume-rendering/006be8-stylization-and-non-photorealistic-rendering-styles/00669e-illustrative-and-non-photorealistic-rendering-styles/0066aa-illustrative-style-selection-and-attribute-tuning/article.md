# Illustrative Style Selection and Attribute Tuning

Also called: Object Classification for Illustrative Rendering, Style Selection Strategy

## Overview
This method provides a heuristic strategy for selecting and tuning rendering parameters to create expressive, combined anatomical illustrations from segmented medical data [S1, unofficial]. It solves the problem of visual clutter and ambiguity in complex volume renderings by classifying objects into hierarchical roles—focus, context, and container—and applying distinct visual treatments to each [S1, unofficial]. Unlike generic stylization techniques, this approach relies on explicit object classification and semantic importance to guide aesthetic choices, ensuring that high-interest structures remain visually dominant while surrounding structures recede appropriately [S1, unofficial]. It builds on the shared principles of [Stylization and Non-Photorealistic Rendering Styles](20977-stylization-and-non-photorealistic-rendering-styles.md) [G] and differs from [Volume Illustration](810-volume-illustration.md), [Illustrative Rendering](14479-illustrative-rendering.md), and [Volume Painting](19398-volume-painting.md) by enforcing a strict focus/context/container classification hierarchy [S1, unofficial].

## How it works
**Inputs:**
*   Segmented 3D objects (surfaces or point clouds) representing anatomical structures [S1, unofficial].
*   Classification labels for each object: `Focus`, `Context`, or `Container` [S1, unofficial].
*   Optional segmentation data allowing direct point-based rendering [S1, unofficial].
*   Degree of Interest (doi) values per object [S1, unofficial].

**Outputs:**
*   A rendered image where each object is drawn with specific shading, transparency, color, and silhouette attributes [S1, unofficial].

**Data Structures:**
*   Object list containing geometry, category enum, and doi float [G].

**Steps:**

1.  **Classify Objects:**
    Assign each object to one of three categories [S1, unofficial]:
    *   **Focus:** Objects of highest clinical or visual interest (e.g., internal organs like heart, kidney) [S1, unofficial].
    *   **Context:** Surrounding or neighboring objects that provide spatial reference but are less critical than focus objects [S1, unofficial].
    *   **Container:** Objects that enclose subsets of focus/context objects (e.g., skin, body surface) [S1, unofficial]. The method typically defines only one container object per scene [S1, unofficial].

2.  **Select Rendering Style:**
    Choose between point-based and polygonal-based rendering based on object properties [S1, unofficial]:
    *   **Point-based:** Use for Focus objects of moderate/large size without extreme curvature variances (e.g., internal organs) if segmentation is provided [S1, unofficial].
    *   **Polygonal-based:** Use for Container objects (produces smoother surfaces), objects with sharp edges, and relatively thin structures [S1, unofficial].

3.  **Select Shading Style:**
    Apply shading based on category to ensure distinguishability [S1, unofficial]:
    *   **Container:** Standard or discrete shading [S1, unofficial].
    *   **Context:** Cool-to-warm shading [S1, unofficial]. It is not advisable to apply the same shading style to both container and context objects, as they become hardly distinguishable [S1, unofficial].
    *   **Focus:** Halftoning, especially for large, innermost organs [S1, unofficial].

4.  **Set Degree of Transparency:**
    Control visibility to establish depth hierarchy [S1, unofficial]:
    *   **Container:** Must be very translucent [S1, unofficial].
    *   **Focus:** Rendered almost or totally opaque [S1, unofficial].
    *   **Context & Other Objects:** Apply the degree of interest (doi) concept [S1, unofficial]. For objects at the same nesting level, transparencies are inversely proportional to their doi [S1, unofficial]. The exact mathematical mapping is not given in the sources [G].

5.  **Set Color:**
    Assign colors to enhance expressiveness and hierarchy [S1, unofficial]:
    *   **Container:** Light, skin-like colors (even if not actual skin) [S1, unofficial].
    *   **Focus:** Fully saturated, preferably warm colors (e.g., red, orange) [S1, unofficial].
    *   **Context:** Cooler colors than focus objects [S1, unofficial].

6.  **Set Silhouette:**
    Add outlines to improve shape perception and expressiveness [S1, unofficial]:
    *   **Focus & Context:** Always render with outlined silhouettes [S1, unofficial].
    *   **Container:** May be rendered without silhouettes [S1, unofficial].
    *   **Silhouette Thickness:** Proportional to the degree of object importance; focus objects receive thicker silhouettes than context objects [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_illustrative_scene(objects):
    """
    Renders a scene of segmented anatomical objects using illustrative style selection.
    
    Args:
        objects: List of dicts, each with keys:
            'geometry': mesh or points
            'category': 'FOCUS', 'CONTEXT', or 'CONTAINER'
            'doi': float (0.0 to 1.0)
    """
    for obj in objects:
        category = obj['category']
        doi = obj['doi']
        geometry = obj['geometry']
        
        # Step 2: Select Rendering Style
        if category == 'CONTAINER':
            render_style = 'POLYGONAL'
        elif category == 'FOCUS':
            # Point-based preferred for moderate/large size without extreme curvature variances [S1, unofficial]
            # Implementation-specific curvature check required [G]
            render_style = 'POINT_BASED'
        else: # CONTEXT
            render_style = 'POLYGONAL'
            
        # Step 3: Select Shading Style
        if category == 'CONTAINER':
            shading_style = 'STANDARD'
        elif category == 'CONTEXT':
            shading_style = 'COOL_TO_WARM'
        elif category == 'FOCUS':
            shading_style = 'HALFTONING'
            
        # Step 4: Set Degree of Transparency
        if category == 'CONTAINER':
            transparency = 0.8 # Very translucent [S1, unofficial]
        elif category == 'FOCUS':
            transparency = 0.0 # Almost or totally opaque [S1, unofficial]
        else:
            # Transparencies are inversely proportional to doi for objects at the same nesting level [S1, unofficial]
            # The exact mathematical mapping is not given in the sources [G]
            transparency = 1.0 - doi 
            
        # Step 5: Set Color
        if category == 'CONTAINER':
            color = (0.95, 0.85, 0.75) # Light skin-like colors [S1, unofficial]
        elif category == 'FOCUS':
            color = (1.0, 0.3, 0.1) # Fully saturated, preferably warm colors [S1, unofficial]
        elif category == 'CONTEXT':
            color = (0.2, 0.5, 0.8) # Cooler colors than focus objects [S1, unofficial]
            
        # Step 6: Set Silhouette
        if category in ['FOCUS', 'CONTEXT']:
            has_silhouette = True
            silhouette_thickness = 2.0 if category == 'FOCUS' else 1.0 # Thickness reflects degree of importance [S1, unofficial]
        else:
            has_silhouette = False # Containers might be rendered without silhouettes [S1, unofficial]
            silhouette_thickness = 0.0
            
        # Execute rendering with selected attributes [G]
```

**Edge Cases and Pitfalls:**
*   **Curvature Variance:** Point-based rendering fails on objects with extreme curvature variances; these must fall back to polygonal rendering [S1, unofficial].
*   **Shading Confusion:** Using the same shading style for both container and context objects makes them indistinguishable [S1, unofficial].
*   **Nesting Level Assumption:** The inverse transparency relationship applies strictly to objects at the same nesting level from the viewer; cross-level transparency requires additional scaling [G].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:**
    *   Enhances visual expressiveness and shape perception through silhouettes and color [S1, unofficial].
    *   Provides a clear hierarchy of importance via transparency and silhouette thickness [S1, unofficial].
    *   Flexible combination of rendering and shading styles [S1, unofficial].
*   **Limitations:**
    *   Relies on accurate segmentation and classification [G].
    *   The heuristic rules (e.g., "warm colors for focus") may not suit all clinical or artistic contexts [G].
    *   The "inversely proportional" transparency relationship requires user tuning for cross-level objects [G].
*   **When to use:** Medical visualization where clear distinction between organs (focus), surrounding tissue (context), and body surface (container) is critical [S1, unofficial].
*   **When not to use:** Photorealistic rendering or when semantic classification is unavailable [G].

## Background
The method is described in a paper on expressive anatomical illustrations based on scanned patient data published in the journal *GMS Current Topics in Computer and Robot Assisted Surgery* [S1, unofficial]. It was developed to address the limitations of standard volume rendering, which often fails to convey the hierarchical importance of anatomical structures in complex scenes [S1, unofficial]. The approach integrates algorithms for both point-based and polygonal rendering, along with various shading styles (halftoning, cool-to-warm), to create a flexible illustration system [S1, unofficial].

## Sources
[S1] GMS | GMS Current Topics in Computer and Robot Assisted Surgery | Expressive anatomical illustrations based on scanned patient data..., https://www.egms.de/static/de/journals/curac/2006-1/curac000009.shtml, fetched 2026-10-30 (unofficial)

# Categorical Color Maps

Also called: Categorical colors, Discrete Coloring, Interpret Values As Categories

## Overview
Categorical Color Maps are a visualization mapping technique for rendering data arrays containing discrete enumerations (e.g., element types, gear types) or semantic labels, where numerical values serve as identifiers rather than continuous scalars [S1, S2]. This method solves the problem that traditional interpolated color transfer functions are tedious and cumbersome for discrete data, as they require manual configuration of discrete steps and control points [S1, S2]. It sets itself apart from continuous transfer functions by enforcing exact value matching against a defined lookup table, thereby preventing "color bleeding" between distinct semantic regions [G]. Builds on [Semantic and Label-Based Classification](10722-semantic-and-label-based-classification.md).

## How it works
**Inputs and Outputs**
*   **Input:** A dataset with a scalar array containing discrete integer identifiers or semantic class labels [S1, S2]. The user provides a configuration specifying the mapping of these values to colors [S1, S2].
*   **Output:** A rendered image where each voxel or cell is colored with a deterministic RGB tuple corresponding to its label, or a designated "NaN" color if the label is not in the mapping [S1, S2].

**Data Structures**
The method relies on a lookup structure defined by the user [S1, S2]. In the ParaView implementation, this is managed via specific properties on the Color Transfer Function object:
1.  **InterpretValuesAsCategories:** A boolean flag that enables categorical mode in the color map editor [S1, S2].
2.  **Annotations:** A flattened list of tuples mapping data values to annotation text strings. Format: `[value1, text1, value2, text2, ...]` [S1, S2].
3.  **IndexedColors:** An ordered list of flattened RGB tuples defining the colors for each category [S1, S2]. The list contains floats in the range $[0.0, 1.0]$ [S1, S2]. The first RGB triplet corresponds to the first annotation, the second to the second, etc. Format: `[r1, g1, b1, r2, g2, b2, ...]` [S1, S2].
4.  **NaN Color:** A default color used for values not found in the lookup table [S1, S2].

**Algorithm**
The rendering process for each sample point $\mathbf{x}$ with data value $v$ proceeds as follows:

1.  **Check Mode:** If `InterpretValuesAsCategories` is false, apply standard continuous transfer function interpolation [S1, S2]. If true, proceed to step 2.
2.  **Exact Match:** Compare the data value $v$ against the set of values defined in the `Annotations` list [S1, S2].
3.  **Color Selection:** If $v$ matches a value in the `Annotations` list at index $i$ (where the value is `Annotations[2*i]`), retrieve the color from `IndexedColors` [S1, S2]. The color is the triplet starting at index $3*i$ in the `IndexedColors` list: $(r, g, b) = (\text{IndexedColors}[3i], \text{IndexedColors}[3i+1], \text{IndexedColors}[3i+2])$ [S1, S2]. If $v$ does not match any value in the `Annotations` list exactly, assign the predefined NaN color [S1, S2].
4.  **Rendering:** Render the sample point with the selected color $(r, g, b)$ and appropriate opacity (typically fully opaque for valid categories, or transparent for NaN if configured) [G].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def categorical_color_map(value, annotations, indexed_colors, nan_color):
    """
    Maps a discrete data value to a color using categorical lookup.
    
    Args:
        value: The discrete data value (int or float) to map.
        annotations: List of [val1, text1, val2, text2, ...]. 
                     The values are at even indices (0, 2, 4...).
        indexed_colors: List of [r1, g1, b1, r2, g2, b2, ...].
                        Colors correspond to the order of values in annotations.
        nan_color: Tuple (r, g, b) for unmatched values.
        
    Returns:
        Tuple (r, g, b) representing the color for the value.
    """
    num_categories = len(annotations) // 2
    
    for i in range(num_categories):
        category_value = annotations[2 * i]
        
        if value == category_value:
            color_index = 3 * i
            r = indexed_colors[color_index]
            g = indexed_colors[color_index + 1]
            b = indexed_colors[color_index + 2]
            return (r, g, b)
            
    return nan_color
```

**Parameters**
*   **InterpretValuesAsCategories:** Boolean. `True` enables categorical mode [S1, S2].
*   **Annotations:** List of strings/numbers. Defines the keys for the lookup table [S1, S2].
*   **IndexedColors:** List of floats $[0.0, 1.0]$. Defines the colors for each category in order [S1, S2].
*   **NaN Color:** RGB tuple. Default color for missing keys [S1, S2].

**Edge Cases and Pitfalls**
*   **Floating Point Precision:** When using floating-point data arrays, exact value matching may fail due to precision differences between the annotation value and the dataset value, even if they appear identical. In this case, the NaN color is used instead of the specified category color [S1, S2].
*   **Type Mismatch:** The annotation values and dataset values must be comparable [G]. ParaView examples show annotations as strings (e.g., `'0'`) compared against dataset values [S1, S2].
*   **Missing Keys:** Any value not explicitly listed in `Annotations` will result in the NaN color being rendered [S1, S2].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, S2].
*   **Memory Complexity:** Not given in the sources [S1, S2].
*   **Strengths:** Eliminates interpolation artifacts between distinct semantic regions; simple configuration for discrete data; clear visual separation of classes [S1, S2].
*   **Limitations:** Requires explicit definition of all expected categories; sensitive to floating-point precision issues; not suitable for continuous data where gradients are desired [S1, S2].
*   **When to use:** When the data represents discrete categories (e.g., material types, labels, IDs) and visual distinction between classes is more important than intensity gradients [S1, S2].
*   **When not to use:** For continuous scalar fields where smooth transitions are required [S1, S2].

## Background
Categorical Color Maps are a feature of the ParaView visualization software, introduced to address the limitations of continuous transfer functions for discrete data [S1, S2]. The method is documented in the ParaView Reference Manual, specifically in sections discussing color maps and transfer functions [S1, S2]. It allows users to treat numerical values as enumerations rather than scalars, providing a more intuitive way to visualize categorical data such as element types or gear types [S1, S2].

## Sources
[S1] 4. Color maps and transfer functions, https://docs.paraview.org/en/latest/ReferenceManual/colorMapping.html, fetched 2026-10-29
[S2] 2. Color maps and transfer functions — ParaView ..., https://cep.tacc.utexas.edu/user-guide/ReferenceManual/colorMapping.html, fetched 2026-10-29

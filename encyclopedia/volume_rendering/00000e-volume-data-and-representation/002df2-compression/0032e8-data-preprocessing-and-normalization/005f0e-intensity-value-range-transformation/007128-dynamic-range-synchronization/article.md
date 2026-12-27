# Dynamic Range Synchronization

Also called: Dynamic Range Synchronization via Hypertools, VISU range broadcast, inter-tool dynamic range normalization

## Overview
Dynamic Range Synchronization ensures consistent normalization of floating-point images or volume slices across multiple independent visualization instances [S1, unofficial]. It solves the problem where different visualization tools, potentially running on different systems and displaying images on the same screen, apply different intensity mappings, making visual comparison difficult [S1, unofficial]. It differs from standard normalization by operating across a network of visualization interpreters, broadcasting a computed global range to all active instances rather than transforming the underlying data [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A reference to the currently active image widget ($curr\_img$) and a list of all available visualization interpreters [S1, unofficial].
*   **Output:** All active visualization instances update their internal color mapping to use the synchronized global minimum ($fmin$) and maximum ($fmax$) [S1, unofficial].

**Data Structures:**
*   $visu\_list$: A list of strings containing the names/identifiers of active visualization interpreters [S1, unofficial].
*   $min\_vals$, $max\_vals$: Lists of floating-point values collected from each instance [S1, unofficial].
*   $fmin$, $fmax$: Single floating-point values representing the global bounds [S1, unofficial].

**Steps:**
1.  **Initialize:** Retrieve the list of all interpreters. Initialize temporary lists for minimum and maximum values. Initialize the $visu\_list$ to store only active visualization instances [S1, unofficial].
2.  **Filter:** Iterate through all interpreters. If an interpreter's name matches the pattern "visu*" (indicating a visualization tool), append it to $visu\_list$ [S1, unofficial].
3.  **Query:** For each interpreter in $visu\_list$, send a command to query the current minimum and maximum intensity values of the active image. Collect these values into the $min\_vals$ and $max\_vals$ lists [S1, unofficial].
4.  **Compute Global Bounds:** Initialize $fmin$ and $fmax$ with the first value from the $min\_vals$ and $max\_vals$ lists. Iterate through the remaining values in $min\_vals$ and $max\_vals$ to find the absolute minimum and maximum across all instances [S1, unofficial].
5.  **Broadcast:** For each interpreter in $visu\_list$, send a command to set the dynamic range of the active image to $[fmin, fmax]$ [S1, unofficial].

**Formulas:**
*   $fmin = \min(min\_vals_0, min\_vals_1, \dots, min\_vals_n)$
*   $fmax = \max(max\_vals_0, max\_vals_1, \dots, max\_vals_n)$
where $n$ is the number of active visualization instances [S1, unofficial].

**Parameters:**
*   $curr\_img$: Variable holding the reference to the currently active image widget [S1, unofficial].
*   $fmin$: Computed global minimum intensity value [S1, unofficial].
*   $fmax$: Computed global maximum intensity value [S1, unofficial].
*   $visu\_list$: Tcl list containing the names of all active visualization interpreters [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Update Frequency:** The dynamic range must be recalculated and broadcast every time an image or volume slice is updated, as the range likely differs per slice and across systems [S1, unofficial].
*   **Empty Lists:** If no visualization interpreters are active, the synchronization should abort to avoid errors [G].
*   **Precision:** Floating-point values are used for min/max queries, ensuring precision is maintained during the broadcast [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def synchronize_dynamic_range(curr_img, all_interpreters):
    # Step 1: Initialize structures
    visu_list = []
    min_vals = []
    max_vals = []
    
    # Step 2: Filter active visualization interpreters
    for interp in all_interpreters:
        if interp.startswith("visu"):
            visu_list.append(interp)
            
    # Step 3: Query min/max from each active instance
    for interp in visu_list:
        # [G] Inter-process communication call to execute Tcl command in target interpreter and return result
        val_min = ipc_send_and_get(interp, f"{curr_img} getmin")
        min_vals.append(val_min)
        
        val_max = ipc_send_and_get(interp, f"{curr_img} getmax")
        max_vals.append(val_max)
        
    # Step 4: Compute global bounds
    if not min_vals or not max_vals:
        return  # No active instances
            
    fmin = min_vals[0]
    fmax = max_vals[0]
    
    for i in range(1, len(min_vals)):
        if min_vals[i] < fmin:
            fmin = min_vals[i]
        if max_vals[i] > fmax:
            fmax = max_vals[i]
            
    # Step 5: Broadcast new range to all instances
    for interp in visu_list:
        # [G] Inter-process communication call to set the image range
        ipc_send_command(interp, f"{curr_img} range {fmin} {fmax}")
```

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [G]
*   **Memory Complexity:** Not given in the sources. [G]
*   **Strengths:** Ensures visual consistency across multiple tools without modifying the underlying data. Simple to implement using inter-process communication (IPC) primitives like Tcl's `send` command [S1, unofficial].
*   **Limitations:** Requires all visualization instances to support the specific command interface (e.g., `getmin`, `getmax`, `range`) [S1, unofficial].
*   **When to use:** When comparing multiple views of the same or similar data across different visualization tools [G].
*   **When not to use:** When data consistency is not required across tools, or when tools do not support dynamic range adjustment via external commands [G].

## Background
Dynamic Range Synchronization was introduced as part of the VISU visualization toolkit, which utilized the Tk library to build "hypertools" [S1, unofficial]. Hypertools are defined as stand-alone applications that can interact with each other [S1, unofficial]. The method was demonstrated to allow visualization tools based on the `pict` widget to operate in peer-to-peer or master/slave relationships [S1, unofficial]. The approach leverages the Tcl/Tk scripting environment's ability to send commands between interpreters, making it simple to coordinate visualization parameters across distributed systems [S1, unofficial].

## Sources
[S1] Hypertools in image and volume visualization, https://digital.library.unt.edu/ark:/67531/metadc672944/, fetched 2026-10-26 (unofficial)

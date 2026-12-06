# LOD Download Manager
## Overview
The LOD Download Manager is a component of the Reall3D Viewer that manages the asynchronous, prioritized downloading of 3D Gaussian splat data organized in a Level of Detail (LOD) hierarchy [S1, unofficial]. It solves the problem of efficiently loading large-scale splat clouds over variable network connections by fetching metadata, resolving file URLs, and scheduling downloads based on camera proximity and device constraints [S1, unofficial]. It differs from static LOD selection by adapting to viewport position to prioritize splats that contribute most to the current user view, ensuring the highest visual fidelity for nearby tiles first [S1, unofficial].

## How it works
The manager operates as an event-driven state machine that initializes upon receiving a download request, parses hierarchical metadata, and executes a frame-by-frame download loop that prioritizes tiles based on their distance to the camera [S1, unofficial].

### Inputs and Outputs
*   **Inputs**:
    *   `TodoDownloadLod` event: Triggers initialization with a splat file identifier [S1, unofficial].
    *   `LodDownloadManagerAddLodMeta` event: Provides the URL to fetch LOD metadata [S1, unofficial].
    *   Camera position: Used to calculate `currentDistance` for priority sorting [S1, unofficial].
    *   Device type (mobile/desktop): Determines concurrency limits [S1, unofficial].
*   **Outputs**:
    *   `SplatUpdateBoundBox` event: Fired with the bounding box coordinates extracted from metadata [S1, unofficial].
    *   Parsed metadata and download state: Stored in the `splatTiles` structure [S1, unofficial].

### Data Structures
The core data structure is `splatTiles`, which holds the parsed metadata and download state:

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```typescript
interface SplatTiles {
    version: number;          // Metadata version
    magicNumber: number;      // File format identifier
    totalCount: number;       // Total point count
    lodLevels: number;        // Number of LOD levels
    lodTargets: number[];     // LOD selection targets (filtered by device)
    lodDistances: number[];   // LOD selection distances (filtered by device)
    files: Map<string, SplatFileMeta>; // Map of fileKey to metadata
    boundMin: [number, number, number]; // Bounding box min
    boundMax: [number, number, number]; // Bounding box max
    topLodReady: boolean;     // Flag indicating if top LOD is sufficiently downloaded
}

interface SplatFileMeta {
    fileKey: string;          // Unique identifier for the file
    offset: number;           // Offset in the file (if applicable)
    count: number;            // Number of points in this tile
    lodLevel: number;         // LOD level index (0 is highest detail)
    currentDistance: number;  // Distance from camera to tile center
    downloaded: boolean;      // Whether data has been received
    data: ArrayBuffer | null; // Downloaded binary data
}
```

### Parameters
*   `MaxDownloadCount`: Maximum concurrent downloads.
    *   Value: `3` if `isMobile` is true.
    *   Value: `7` if `isMobile` is false [S1, unofficial].

### Steps

1.  **Initialization**:
    *   Listen for the `TodoDownloadLod` event [S1, unofficial].
    *   When triggered, check if the `splatFile` exists and has no status. If so, add it to the `splatFileSet` [S1, unofficial].
    *   Register a frame-by-frame loop to execute the `checkDownload` function. Ensure the loop terminates if the manager is disposed [S1, unofficial].

2.  **Metadata Fetching**:
    *   Upon receiving `LodDownloadManagerAddLodMeta`, calculate the metadata URL [S1, unofficial].
    *   Fetch the JSON from the URL. If the URL ends in `lod-meta.json`, parse it as LOD metadata; otherwise, parse it as standard LOD JSON [S1, unofficial].

3.  **Bounding Box Extraction**:
    *   Extract `min` and `max` coordinates from the metadata tree [S1, unofficial].
    *   Fire the `SplatUpdateBoundBox` event with these coordinates [S1, unofficial].

4.  **LOD Tree Traversal and Parsing**:
    *   Traverse the LOD tree nodes [S1, unofficial].
    *   For each node, calculate its center and radius from its `bound min/max`. Store these values and remove the raw bound object from the node to save memory [S1, unofficial].
    *   If the node contains LODs, parse them into a structured array containing `fileKey`, `offset`, `count`, and `lodLevel` [S1, unofficial].

5.  **Tile Population**:
    *   Populate the `splatTiles` object with metadata derived from `sceneMeta`:
        *   `version`, `magicNumber`, `totalCount` [S1, unofficial].
        *   `lodTargets` and `lodDistances` for both PC and mobile modes [S1, unofficial].
    *   Compute active `lodTargets` and `lodDistances` using helper functions `getLodTargets` and `getLodDistances`. These functions filter and sort targets/distances based on device type (mobile/PC) and ensure the first distance is `0` [S1, unofficial].
    *   Resolve all relative URLs in `splatTiles.files` using the base URL of the fetched metadata [S1, unofficial].

6.  **Download Scheduling (`checkDownload`)**:
    *   **Top LOD Check**: Count files at the highest LOD level (`splatTiles.lodLevels - 1`) that have downloaded data. If more than 4 such files are ready, set `topLodReady = true` [S1, unofficial].
    *   **Early Exit Conditions**:
        *   If no todos remain, return [S1, unofficial].
        *   If the count of currently fetching files exceeds `MaxDownloadCount`, return [S1, unofficial].
        *   If top-level files (highest LOD) were queued but not yet started, return early to allow them to download first [S1, unofficial].
    *   **Priority Sorting**:
        *   Sort remaining todo files by `currentDistance` from the camera in ascending order [S1, unofficial].
        *   Slice the sorted list to fit within the remaining download capacity: `MaxDownloadCount - fetchingCnt` [S1, unofficial].
    *   **Scheduling**: Return the sliced list to the underlying network layer for actual transmission [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import urllib.parse

class LODDownloadManager:
    def __init__(self, is_mobile: bool):
        self.is_mobile = is_mobile
        self.max_download_count = 3 if is_mobile else 7
        self.splat_tiles = None
        self.fetching_count = 0
        self.top_lod_ready = False
        self.is_disposed = False
        self.frame_loop_active = False
        self.splat_file_set = set()

    def initialize(self, splat_file_id: str):
        # [S1, unofficial] Initialize by listening for 'TodoDownloadLod'.
        # [S1, unofficial] If splatFile exists and has no status, add to splatFileSet.
        if splat_file_id not in self.splat_file_set:
            self.splat_file_set.add(splat_file_id)
        self.start_frame_loop()

    def start_frame_loop(self):
        # [G] Standard frame loop registration; stops if disposed.
        self.frame_loop_active = True

    def on_add_lod_meta(self, url: str):
        # [S1, unofficial] Fetch LOD metadata JSON from calculated URL.
        metadata = self.fetch_json(url)
        self.parse_metadata(metadata, url)

    def parse_metadata(self, metadata: dict, base_url: str):
        # [S1, unofficial] Extract bounding box min/max and fire 'SplatUpdateBoundBox'.
        min_bound = metadata.get('bound_min', [0, 0, 0])
        max_bound = metadata.get('bound_max', [0, 0, 0])
        self.fire_event('SplatUpdateBoundBox', min_bound, max_bound)

        self.splat_tiles = {
            'version': metadata.get('version'),
            'magicNumber': metadata.get('magicNumber'),
            'totalCount': metadata.get('totalCount'),
            'lodLevels': metadata.get('lodLevels'),
            'files': {},
            'boundMin': min_bound,
            'boundMax': max_bound,
            'topLodReady': False
        }

        # [S1, unofficial] Traverse LOD tree, calculate center/radius, remove bound object.
        self.traverse_lod_tree(metadata.get('tree', {}), self.splat_tiles['files'], base_url)

        # [S1, unofficial] Populate splatTiles with metadata from sceneMeta.
        device_type = 'mobile' if self.is_mobile else 'pc'
        self.splat_tiles['lodTargets'] = self.get_lod_targets(metadata.get('sceneMeta', {}), device_type)
        self.splat_tiles['lodDistances'] = self.get_lod_distances(metadata.get('sceneMeta', {}), device_type)

        # [S1, unofficial] Pitfall: If distances count != targets count, reset to linear progression.
        if len(self.splat_tiles['lodDistances']) != len(self.splat_tiles['lodTargets']):
            self.splat_tiles['lodDistances'] = [i * 20 for i in range(len(self.splat_tiles['lodTargets']))]

        # [S1, unofficial] Ensure first distance is 0.
        if self.splat_tiles['lodDistances']:
            self.splat_tiles['lodDistances'][0] = 0

        # [S1, unofficial] Resolve relative URLs for all files.
        for file_key in self.splat_tiles['files']:
            file_meta = self.splat_tiles['files'][file_key]
            if 'url' in file_meta:
                file_meta['url'] = urllib.parse.urljoin(base_url, file_meta['url'])

    def traverse_lod_tree(self, node: dict, file_map: dict, base_url: str):
        # [S1, unofficial] Calculate center and radius from bound min/max.
        min_b = node.get('bound_min', [0, 0, 0])
        max_b = node.get('bound_max', [0, 0, 0])
        center = [(a + b) / 2.0 for a, b in zip(min_b, max_b)]
        radius = math.sqrt(sum((b - a) ** 2 for a, b in zip(min_b, max_b))) / 2.0
        node['center'] = center
        node['radius'] = radius
        # [S1, unofficial] Remove bound object.
        node.pop('bound_min', None)
        node.pop('bound_max', None)

        # [S1, unofficial] If node has LODs, parse into structured array.
        for lod in node.get('lods', []):
            file_key = lod.get('fileKey')
            file_map[file_key] = {
                'fileKey': file_key,
                'offset': lod.get('offset', 0),
                'count': lod.get('count', 0),
                'lodLevel': lod.get('lodLevel', 0),
                'url': lod.get('url', ''),
                'downloaded': False,
                'data': None,
                'currentDistance': 0.0
            }

        for child in node.get('children', []):
            self.traverse_lod_tree(child, file_map, base_url)

    def check_download(self):
        # [S1, unofficial] Loop stops if manager is disposed.
        if self.is_disposed:
            self.frame_loop_active = False
            return

        if not self.splat_tiles:
            return

        # [S1, unofficial] Check top LOD ready: count files at highest level with data.
        highest_lod = self.splat_tiles['lodLevels'] - 1
        top_lod_ready_count = sum(
            1 for f in self.splat_tiles['files'].values()
            if f['lodLevel'] == highest_lod and f['downloaded']
        )
        if top_lod_ready_count > 4:
            self.splat_tiles['topLodReady'] = True

        # [S1, unofficial] Count fetching and todo files.
        todo_files = [f for f in self.splat_tiles['files'].values() if not f['downloaded'] and f['data'] is None]
        fetching_count = self.fetching_count # [G] Tracked externally or via active requests

        # [S1, unofficial] Early exit if no todos or fetching exceeds limit.
        if not todo_files or fetching_count > self.max_download_count:
            return

        # [S1, unofficial] If top-level files were queued, return early.
        top_lod_todos = [f for f in todo_files if f['lodLevel'] == highest_lod]
        if top_lod_todos:
            return

        # [S1, unofficial] Sort by currentDistance ascending.
        camera_pos = self.get_camera_position()
        for f in todo_files:
            f['currentDistance'] = math.sqrt(sum((c - p) ** 2 for c, p in zip(f['center'], camera_pos)))
        todo_files.sort(key=lambda x: x['currentDistance'])

        # [S1, unofficial] Slice to fit remaining capacity.
        remaining_capacity = self.max_download_count - fetching_count
        files_to_download = todo_files[:remaining_capacity]

        for f in files_to_download:
            self.start_download(f['url'], f)

    def destroy(self):
        self.is_disposed = True
        self.frame_loop_active = False

    # [G] Standard helper implementations for self-containment.
    def fetch_json(self, url: str) -> dict:
        return {}
    def fire_event(self, name: str, *args):
        pass
    def get_lod_targets(self, meta: dict, device: str) -> list:
        return sorted(meta.get('targets', []))
    def get_lod_distances(self, meta: dict, device: str) -> list:
        return sorted(meta.get('distances', []))
    def get_camera_position(self) -> list:
        return [0.0, 0.0, 0.0]
    def start_download(self, url: str, meta: dict):
        pass
```

### Edge Cases and Pitfalls
*   **LOD Distance Mismatch**: If the number of provided LOD distances does not match the number of LOD targets, the system resets the distances to a default linear progression `i * 20` to ensure valid configuration [S1, unofficial].
*   **Precision**: Bounding box calculations use floating-point arithmetic. Center and radius are derived from min/max bounds [S1, unofficial].
*   **Boundaries**: The manager checks for disposal to prevent memory leaks or crashes after the viewer is closed [S1, unofficial].

## Subtopics

### [Splat Download Scheduler](15798-splat-download-scheduler.md)
Determines which splats to download and in what order to maximize visual utility under bandwidth constraints. It formulates selection as an optimization problem (knapsack/progressive loading) and dynamically adapts to bandwidth and viewport position. Choose this when fine-grained, utility-based scheduling is required beyond simple distance sorting.

### [Splat Cloud Loading](13758-splat-cloud-loading.md)
General mechanism for loading splat clouds. Use this for the broader context of cloud-based splat ingestion.

## Operating characteristics
*   **Time Complexity**: Not given in the sources [S1, unofficial].
*   **Memory Complexity**: Not given in the sources [S1, unofficial].
*   **Performance**: Concurrency is limited to 3 (mobile) or 7 (desktop) to prevent network saturation [S1, unofficial].
*   **Strengths**: Not given in the sources [S1, unofficial].
*   **Limitations**: Not given in the sources [S1, unofficial].
*   **When to use**: Not given in the sources [S1, unofficial].

## Background
The LOD Download Manager is part of the Reall3D Viewer project, an open-source 3D Gaussian splatting viewer developed by Reall3D [S1, unofficial]. It was designed to handle the specific challenges of loading large-scale, multi-resolution splat data in web browsers, leveraging the `ISplatSource` interface for asynchronous loading [S1, unofficial].

## Sources
[S1] reall3d-com/Reall3dViewer, https://github.com/reall3d-com/Reall3dViewer, fetched 2026-10-27 (unofficial)

# img2cube

Match a Blender camera to a single photo. Mark real edges and known dimensions **in the image**, reconstruct linked surfaces, and place 3D objects on them. No existing 3D model is needed to set scale.

Free, GPL-3.0-or-later. Made by [Long Live The Cube](https://www.youtube.com/@longlivethecube) · [Support on Ko-fi](https://ko-fi.com/longlivethecube).

## Install 1.1.0

1. Download the **platform ZIP** from [GitHub Releases](https://github.com/lylongfts/img2cube/releases/tag/v1.1.0), not GitHub's source archive. Choose Windows x64, Linux x64, macOS arm64 or macOS x64 (macOS 13+). Blender 4.2 or newer is required.
2. If you have another copy installed, disable it first. In **Edit → Preferences → Get Extensions**, use the drop-down menu → **Install from Disk**. Select the ZIP without unpacking it.
3. Open the sidebar with **N** in the Image Editor or 3D Viewport. Select **img2cube**.

The [Blender Extensions listing](https://extensions.blender.org/add-ons/img2cube/) has its own approval and release schedule. For files from 1.0, back up the file, select the original photo at its original resolution, click **Use this image** and solve again. Old Empties without a binding are not relocated.

## What's new in 1.1.0

- Local photo analysis, assisted lines, click-to-pick edges, draggable endpoints, magnifier, dual photo/camera workspace.
- Robust calibration with outlier feedback, separate construction lines, manual lens and centre constraints, measured-ratio optimization and lockable scale.
- Corrected portrait camera shifts and perspective depth, including T-junctions, closed loops and guide intersections. Snap points with valid bindings follow reference changes.
- Furniture references from four photo marks, independent validation dimensions, linked planes, surface measurement and object placement.
- Editable meshes, wire grids, perspective-correct camera texture, Cycles shadow catcher and holdout output.

## Match a room or facade

### 1. Start from the photo

Open the photo in the Image Editor or choose the image in the 3D sidebar. **Use this image** creates a matched camera, sets it as scene camera and sets render resolution and square pixel aspect. **Image**, **Camera** and **Dual** share one reference per scene. Orbit freely to inspect geometry; drawing on a photo requires the matched Camera View or the Image Editor.

**Analyze Image** finds straight edges, corners, likely vanishing directions and closed four-sided outlines. **Edges** toggles the suggestions. Their colours group similar directions, not world axes. This is local image processing, not semantic recognition or a depth map. Reanalyze after changing sensitivity or editing the source pixels.

### 2. Draw and calibrate

Use long, well-separated **Calibration** lines: at least two parallel-in-reality edges on each of two orthogonal axes. Use **Z** for verticals. Aim for three or more lines per direction so a wrong pick is detectable. Avoid curved lens-distorted edges, reflections, and furniture angled away from the room axes.

- **Manual**: click exact endpoints. **Assisted**: snap to photo evidence and drawn geometry; Magnetic line fits the stroke to nearby contrast. **Auto Pick**: click a highlighted straight edge.
- **X / Y / Z** switches the axis while drawing. **Tab** cycles nearby candidates, **Alt** magnifies, **Shift** bypasses magnets. **Esc** or right-click finishes the tool. Use **Edit** to drag a line endpoint.
- **Solve camera** fits rotation and perspective. Two finite vanishing points assume a centred image. For a known lens, enter its equivalent on a **36 mm wide sensor**, not the physical focal length of a phone. **Live solve** recalculates on calibration edits. Check orange outliers and the mean endpoint error in pixels.
- **Set origin** where two lines meet physically, preferably on the floor. A crossing in the photo alone is not proof of a 3D junction. **Lock camera** holds orientation, lens and shift. New lines then become **Construction** lines, used for depth and dimensions only.

### 3. Supply scale and check it independently

A single photo does not determine absolute size. Until a dimension is known, the origin network has a relative preview only. Measurements use the scene's units. Choose one or more methods:

- **Line:** select a drawn segment and enter its real length. Zero removes it. **Master** makes one length exact in its connected group. Detached groups need a measurement of their own; an apparent overlap is not enough.
- **Furniture reference:** enter width, depth, height and the base elevation relative to the origin floor. Click the common bottom corner **O**, then the three adjacent corners **W**, **D**, **H**, each one edge from O, not a loop. The item can have its own horizontal rotation. Inspect the projected box and errors before creating a mesh or wireframe.
- **Surface:** mark the floor, an anchored wall or a linked perpendicular extension. Enter a known AB or AD length, or measure a span between two photo points on the plane and enter its length.

With two or more connected line dimensions, **Optimize** also uses their ratios to refine an unlocked camera. Reserve another known dimension as **Check only**: it reports disagreement without influencing the fit. **Lock scale** holds the origin's optical depth. Check the fit from the side and above, not just in camera view. Even a tiny pixel error can hide a large depth error near the horizon.

### 4. Construct, measure and place

Under **Surfaces & placement**, choose XY (floor), XZ or YZ (wall) and whether the plane passes through the origin or a resolved snap. **4 corners** uses a convex loop in perimeter order. **Confirm detected** lets you hover over a suggested outline, cycle with Tab, then click. **Infer axes from corners** assumes an axis-aligned rectangle; use a specific axis for ambiguous outlines. Neither mode can infer an unanchored wall's depth.

- **Extend 90°** shares the selected edge. Click on the new plane to set its reach. A nonzero fixed reach overrides the photo. **Add parallel** uses a signed separation in scene units. Child surfaces follow parent changes.
- **Line snaps** and **Snap on full plane** create bound Empties. The latter intersects the full infinite supporting plane. Rays at the horizon or behind the camera are rejected. Removing a support leaves its detached Empty in place.
- With metric scale, select an editable object in Object Mode. In **Place active object**, choose contact, normal alignment, rotation and lift. Click the intended contact location. Placement changes the transform, not the model's size.
- **Generate mesh** creates an independent snapshot, not a live modifier. Use an editable face, a non-rendering wire grid, photo projection, shadow catcher (Cycles), or occluder (holdout with transparent film). Recreate snapshots after changing calibration; existing mesh edits are not overwritten.

## Build and test

Blender supplies NumPy. Each ZIP contains a single unmodified OpenCV Headless wheel. The extension makes no network requests and does not run pip. The maintainer-only download script needs Python 3.11+ and checks the pinned SHA-256 of each wheel. See [third-party notices](THIRD_PARTY_LICENSES.txt) and [LICENSE](LICENSE).

```sh
python tools/fetch_wheels.py
mkdir -p dist
blender --factory-startup -c extension build --source-dir . --output-dir dist --split-platforms
for zip in dist/*.zip; do blender --factory-startup -c extension validate "$zip"; done
```

Install the local platform package in an isolated Blender user profile. With that package enabled in `user_default`, run:

```sh
blender -b --factory-startup -Y --addons bl_ext.user_default.img2cube --python-exit-code 1 -P tests/test_blender.py
```

The tests use independently projected geometry and synthetic image edges with known ground truth. Real-world accuracy also depends on the lens, measurements, visible edges and whether the chosen constraints hold.

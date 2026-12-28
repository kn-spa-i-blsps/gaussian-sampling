# Gaussian Splat & Water-Splatting Viewer

View Gaussian splats and record images from a free camera.
The water viewer adds a learned underwater medium.

## Install

Run from the project directory:

```bash
uv venv
uv pip install -e .
```

For the water viewer, also install [tiny-cuda-nn](https://github.com/NVlabs/tiny-cuda-nn):

```bash
uv pip install 'setuptools>=72,<=73' wheel ninja
uv pip install --no-build-isolation -e '.[water]'
```

This needs Git, an NVIDIA GPU and driver, a CUDA toolkit with `nvcc` matching
PyTorch's CUDA version, and a C++ compiler. Rebuild tiny-cuda-nn after changing
PyTorch or CUDA.

The commands below use `uv run --no-sync` to preserve the environment installed
with `uv pip`, including a locally built tiny-cuda-nn.

## Use

Open a splat and record images with a free camera:

```bash
uv run --no-sync gs-record /path/to/splat.ply
```

Open the water viewer:

```bash
uv run --no-sync gs-record-water /path/to/scene/splat.ply
```

Put the medium's `.ckpt` file next to the `.ply`. The viewer loads the first
checkpoint it finds. Use **Mode** to switch between the splat, water, and combined
render. Optional camera markers come from `colmap/sparse/0/` next to the splat.

Open the water recorder with Gaussian tracking:

```bash
uv run --no-sync gs-water-box /path/to/scene/splat.ply
```

Enter a number in the **Box** field at the top right to choose the active
brush. Right-click a visible Gaussian to toggle it in the active box, or hold
**F** and move the cursor to paint Gaussians into it. Painting a Gaussian
assigned to another box moves it to the active box. Press **G** to remove the
Gaussian in the active box closest to the cursor, even through terrain.

The recorder saves labeled selections in `splat.ply.selections.json` beside
the PLY. Existing selections load into box 1. Each box has its own color in
the preview, and **L** toggles the glow while keeping the box outlines.

Recorded PNGs and single-frame captures use the scene's original colors and
contain no glow or box. Each `XXX.png` gets an `XXX_box.json` beside it. The JSON
contains a `boxes` array with an `index` and inclusive `x_min`, `y_min`,
`x_max`, and `y_max` pixel coordinates for each projected box. Coordinates
are measured from the PNG's top-left corner and clipped to the image. The
legacy `box` field contains coordinates when exactly one box is projected
and is `null` otherwise.
The **Water medium** mode shows the medium alone.

To set defaults for the recorders, copy [recorder.example.conf](recorder.example.conf)
to `recorder.conf` in the directory you run the command from. Edit it to set camera
controls, resolution, recording FPS, and output settings. Command-line options
override these defaults.

The recorder saves one PNG per capture directly in `RECORD_DIR`. Existing
configs can still contain the retired `MARK_COLOR` and `ENABLE_MARKED` settings.

Run any command with `--help` for options.

## Remote renderer

On the GPU host, run the service in the foreground, for example inside a tmux
session. The scene root contains one folder per scene, such as
`splats/bramka/`, with its `splat.ply`, water checkpoint (`.ckpt`), and
box selections (`splat.ply.selections.json`). The PLY is required.

```bash
uv run --no-sync gs-serve ./splats
```

By default the service listens on `127.0.0.1:8765`. From your client, open an SSH
tunnel to the host's VPN address using your usual SSH key.

```bash
ssh -N -L 8765:127.0.0.1:8765 user@gpu-vpn-host
```

For direct access from trusted VPN peers, pass `--host VPN_IP` on the GPU host.
Direct requests use plain HTTP and have no per-user authentication.

Use a scene folder name in place of the local PLY path when starting any
recorder with `--remote`. The client needs no local scene files or CUDA GPU.

```bash
uv run --no-sync gs-record 4987 --remote http://127.0.0.1:8765
uv run --no-sync gs-record-water 4987 --remote http://127.0.0.1:8765
uv run --no-sync gs-water-box 4987 --remote http://127.0.0.1:8765
```

In remote box mode, the preview shows outlines for the saved selections
and captures write the clean PNG and its JSON sidecar locally. Use the local
box recorder to edit Gaussian selections interactively. The GPU host shares
one active scene and renderer across clients. If another recorder switches
it, restart your recorder to request your scene again.

Remote preview sizes its in-flight window from the current preview FPS and a
smoothed estimate of frame response time, including transfer and rendering.
It allows extra room for jitter and displays the newest frame received. The
recorder uses JPEG for previews and PNG for saved frames. If the GPU worker
is busy, the server can drop a preview with HTTP 429. The client slows down
when drops are sustained and gradually returns to the configured render FPS.
Recording and single-frame captures wait for the GPU worker and save locally.
The top-right FPS readout counts frames displayed in the last two seconds.

Download a saved selection file independently of the active scene:

```bash
uv run --no-sync gs-pull-selections 4987 --remote http://127.0.0.1:8765
```

This writes `splats/4987/splat.ply.selections.json` only if the remote file
exists. Use `-o FILE` to choose another destination. Existing local files are
protected from overwrite.

Load a scene explicitly, check which scene is loaded, and render a PNG.

```bash
curl -fsS http://127.0.0.1:8765/load \
  -H 'Content-Type: application/json' -d '{"scene":"bramka"}'
curl -fsS http://127.0.0.1:8765/status
curl -fsS http://127.0.0.1:8765/render \
  -H 'Content-Type: application/json' \
  -d '{
    "scene": "bramka",
    "width": 800,
    "height": 600,
    "c2w": [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]],
    "K": [[600,0,400],[0,600,300],[0,0,1]]
  }' -o frame.png
```

Use the recorder's camera-to-world matrix (`c2w`) and pixel intrinsics (`K`)
for the view you want. Requests run one at a time and share a single loaded
scene. Loading another scene or changing its renderer frees the current one
before trying the new one. A render returns HTTP 409 if its requested scene is
no longer loaded.

The scene unloads after 20 minutes without rendering, measured from the
last completed render or the initial load. Status checks and repeated loads
of the same scene leave that timer alone. Use `--idle-seconds` to change it.

### Water rendering and box captures

Pass `"renderer":"water"` or `"renderer":"box"` to `POST /load`. When a
checkpoint is present these renderers use the same water setup as the desktop
recorder. Set `"mode":"splat"`, `"mode":"water"` (medium only), or
`"mode":"underwater"` (combined) in the frame request. The default is
combined if a medium is loaded, and splat-only otherwise.

With the box renderer loaded, send the same frame request to `POST /capture`
to get a ZIP containing a clean `frame.png` and its matching `frame_box.json`.
The box coordinates and JSON fields match the desktop recorder. Medium-only
captures return an empty box list.

The box renderer reads `splat.ply.selections.json` from the scene folder for
each capture. You can copy that file from the desktop recorder or read and
replace it over HTTP using the same format:

```bash
curl -fsS http://127.0.0.1:8765/load \
  -H 'Content-Type: application/json' -d '{"scene":"4987","renderer":"box"}'
curl -fsS 'http://127.0.0.1:8765/boxes?scene=4987' -o splat.ply.selections.json
curl -fsS -X PUT 'http://127.0.0.1:8765/boxes?scene=4987' \
  -H 'Content-Type: application/json' --data-binary @splat.ply.selections.json
```

The selection file identifies its PLY by SHA-256 and stores the Gaussian IDs
for each numbered box. A successful PUT atomically replaces the whole
selection file. Colleagues share one copy per scene, so the last successful
write wins. Keep the PLY and checkpoint fixed while the scene is loaded.

See [THIRD_PARTY_NOTICE.md](THIRD_PARTY_NOTICE.md) for attribution and research citations.

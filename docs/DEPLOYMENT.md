# Download, install, and deploy WaveForge

This guide targets branch **waveforge_v1** of
[khanh-232425/waveforge](https://github.com/khanh-232425/waveforge/tree/waveforge_v1).
The application is designed for a local workstation or private single-user server.
The recorded acceptance environment is macOS arm64/Python 3.12; Windows and Linux
instructions are setup guidance, not a claim of completed platform acceptance.

## 1. Download the source

### Git (recommended for future updates)

Install Git if needed, then run in Terminal or PowerShell:

```sh
git clone --branch waveforge_v1 --single-branch https://github.com/khanh-232425/waveforge.git
cd waveforge
git branch --show-current
```

The last command should print `waveforge_v1`. This creates a fresh checkout and
does not require the original developer's worktree or files.

### ZIP (no Git required)

Open the branch page above, select **Code → Download ZIP**, extract it, and open a
terminal in the extracted directory containing `app.py`, `pyproject.toml`, and
`uv.lock`. The folder is normally named `waveforge-waveforge_v1`.

You can also use the [branch ZIP download](https://github.com/khanh-232425/waveforge/archive/refs/heads/waveforge_v1.zip).
Keep the hidden `.streamlit` directory. Do not copy another person's `.venv`;
environments contain platform-specific binaries and absolute interpreter paths.

## 2. Install prerequisites

You need uv, Python 3.12, FFmpeg and ffprobe, a modern browser, internet access for
the initial dependency download, and writable disk space for your datasets.
PyTorch is a substantial optional download; no GPU is needed for exports.

### macOS

With Homebrew installed:

```sh
brew install uv ffmpeg
```

Alternatively install uv using its [official installation guide](https://docs.astral.sh/uv/getting-started/installation/).

### Ubuntu / Debian

```sh
sudo apt-get update
sudo apt-get install -y git curl ffmpeg libsndfile1
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Open a new terminal after installing uv so its executable is on PATH.

### Windows (PowerShell)

Install uv following its [official Windows instructions](https://docs.astral.sh/uv/getting-started/installation/):

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Install an FFmpeg build linked from [FFmpeg's download page](https://ffmpeg.org/download.html).
Extract it to a stable location and add the directory containing both `ffmpeg.exe`
and `ffprobe.exe` to your user PATH. Open a new PowerShell window afterward.
Do not use Unix `.venv/bin/python` paths on Windows.

### Check prerequisites and provision Python

From the project root, on all three platforms:

```sh
uv --version
ffmpeg -version
ffprobe -version
uv python install 3.12
```

uv can provision Python without replacing your system Python. See its
[Python installation documentation](https://docs.astral.sh/uv/guides/install-python/).

## 3. Create this computer's environment

For all three export formats, including PyTorch:

```sh
uv sync --locked --python 3.12 --no-dev --extra torch
```

This creates `.venv` locally from `pyproject.toml` and `uv.lock`. `--locked` prevents
silent dependency resolution changes; `--no-dev` omits development tools. See
[uv synchronization semantics](https://docs.astral.sh/uv/concepts/projects/sync/).

For NumPy-only exports, use this instead:

```sh
uv sync --locked --python 3.12 --no-dev
```

Use the matching launch command below. Do not update dependencies merely to fix a
setup problem; first check the interpreter, platform, network, and missing binaries.

## 4. Launch locally

All export formats:

```sh
uv run --locked --no-dev --extra torch streamlit run app.py
```

NumPy only:

```sh
uv run --locked --no-dev streamlit run app.py
```

Open [http://localhost:8551](http://localhost:8551). Run from the project root so
project settings and the default data location are consistent. Leave the terminal
open. Ctrl+C stops the UI server. Cancel or finish active jobs before shutting down:
workers are separate processes and stopping the UI is not a cancellation request.

If an environment is already prepared, launching without uv is also possible:

```sh
# macOS / Linux
.venv/bin/python -m streamlit run app.py
```

```powershell
# Windows
.\.venv\Scripts\python.exe -m streamlit run app.py
```

For a port conflict, open the existing app first, or choose another port:

```sh
uv run --locked --no-dev --extra torch streamlit run app.py --server.port 8552
```

Then use `http://localhost:8552`. Streamlit command-line flags override file
settings; server port changes require restarting the server.
[Streamlit configuration reference](https://docs.streamlit.io/develop/concepts/configuration/options)

## 5. First processing run

1. Select files, a local folder, or a CSV/JSONL manifest in Data selection.
2. Review errors and select eligible sources. Revalidate after changing audio tracks.
3. Create a pipeline. Select and enable techniques separately. Save augmentation
   edits to the draft, then save the pipeline through its confirmation dialog.
4. Configure output. For one source use split fractions **1 / 0 / 0**; the default
   **0.8 / 0.1 / 0.1** needs at least three independent groups. Apply the settings.
5. Preview the source, then review and explicitly confirm the run. Choose a new
   output directory; existing directories are not overwritten.
6. Inspect Results, errors, tensors, and metadata. Cancellation stops between items.

To create three synthetic recordings for a trial, run once:

```sh
uv run --locked --no-dev --extra torch python scripts/generate_demo.py
```

Select `.cache/demo-inputs/` using its absolute path. The generator deliberately
refuses to overwrite existing demo files.

## 6. Persistent data, annotations, and backups

By default `.cache/waveforge/` contains `pipelines/`, `uploads/`, and `runs/`.
Despite its name, this directory contains user data; do not treat it as disposable
when you have saved work. For long-term use choose a persistent location outside
the checkout and set it every time you launch:

```sh
# macOS / Linux: example directory under your own home
export WAVEFORGE_DATA="$HOME/waveforge-data"
uv run --locked --no-dev --extra torch streamlit run app.py
```

```powershell
# Windows
$env:WAVEFORGE_DATA = Join-Path $HOME "waveforge-data"
uv run --locked --no-dev --extra torch streamlit run app.py
```

Changing this variable does not migrate existing data. Stop/finish jobs and back up
or copy the old data directory before switching. Back up external source/RIR files
and custom output destinations separately. Pipeline RIR paths may need updating
when moving between computers.

CSV/JSONL manifests require `path`; optional fields are `source_id`, `group_id`,
`label`, `transcript`, `split`, and `track`. Paths resolve against the manifest's
folder. CSV labels are strings; JSONL supports structured labels. Example JSONL:

```json
{"path":"audio/one.wav","source_id":"one","group_id":"speaker-1","label":"speech","transcript":"hello","track":0}
```

Untimed labels/transcripts are preserved. Timestamped annotations and unsupported
transcript cropping/segmentation are rejected. Group IDs and exact duplicates
constrain splits before augmentation.

A run directory contains configuration/environment snapshots, status/report JSON,
successful `manifest.jsonl` entries, optional errors, and split directories of
tensors. Relative artifact paths allow the whole run directory to move. Inspection
of saved tensors needs no source recording; recomputing intermediates does.

```python
import numpy as np
import torch  # only needed for .pt

waveform = np.load("train/example.npy", allow_pickle=False)
with np.load("train/example.npz", allow_pickle=False) as archive:
    features = archive["tensor"]
tensor = torch.load("train/example.pt", map_location="cpu", weights_only=True)
```

Use actual artifact filenames from your manifest. Waveforms keep `[C,T]`, features
keep `[C,F,K]`; valid lengths and provenance are in metadata. Full-tail RIR and slow
rates can increase sizes. Resource limits are documented in [ARCHITECTURE.md](ARCHITECTURE.md).

## 7. Deploy to a private remote machine

Provision a trusted machine with persistent storage and the prerequisites above.
Clone `waveforge_v1`, synchronize the locked environment, and set `WAVEFORGE_DATA`
to an absolute persistent path writable by the account running WaveForge.
Start the same command on that machine:

```sh
uv run --locked --no-dev --extra torch streamlit run app.py --server.address 127.0.0.1 --server.port 8551 --server.headless true
```

From your own computer, open an SSH tunnel in another terminal (replace the user
and host with your own):

```sh
ssh -N -L 8551:127.0.0.1:8551 user@your-server
```

Visit `http://localhost:8551` on your computer. If that local port is occupied, use
`-L 8552:127.0.0.1:8551` and visit port 8552. Keep both the remote process and SSH
tunnel running; a private terminal multiplexer or your existing process supervisor
can keep the remote UI alive. Configure its working directory to the project root
and pass the same `WAVEFORGE_DATA` and PATH (including FFmpeg).

Local folder and RIR paths now refer to the **server's filesystem**, not the browser
computer. Use uploads to transfer recordings, or place datasets on the server first.

This application has no built-in authentication or multi-user isolation and allows
local filesystem access. Do not expose port 8551 directly to the public internet.
The private SSH-tunnel approach retains the default loopback binding. A public
service would require a separately designed authentication/storage isolation layer;
this guide does not claim public SaaS or ephemeral hosting support. Remote deployment
instructions were reviewed, but no remote server deployment was performed.

## 8. Update or share the project

For a Git installation, finish/cancel jobs, stop the UI, back up data, and check
for local source changes before updating:

```sh
git status --short
git switch waveforge_v1
git pull --ff-only origin waveforge_v1
uv sync --locked --python 3.12 --no-dev --extra torch
```

Preserve local edits if Git reports them; do not reset or clean them away. Restart
with the same launch command and data location. ZIP installations should extract
new code into a fresh folder and create a fresh environment; use external persistent
data to keep saved work across replacements.

To share source, send the GitHub branch link or its Download ZIP. The recipient
installs prerequisites and creates their own environment. Never distribute `.venv`,
`.git`, tool caches, private recordings, or generated datasets as part of the source
package. Export reusable pipeline JSON separately and include only RIR/audio assets
you have permission to share. Source ZIPs do not include local ignored files.

## 9. Troubleshooting

| Symptom | Action |
| --- | --- |
| `uv` not found | Restart the terminal and follow the installer's PATH instructions |
| Wrong Python version | Run `uv python install 3.12`, then synchronize with `--python 3.12` |
| Missing FFmpeg/ffprobe | Verify both `-version` commands in the same terminal used to launch |
| `.venv/bin/python` missing after ZIP download | Create the environment first; on Windows prefer `uv run` |
| Missing `.pt` support | Synchronize and launch with `--extra torch` |
| Port already occupied | Open the existing app or choose another `--server.port` |
| Continue disabled | Select at least one eligible file and revalidate changed track selections |
| Split error for a small dataset | Use zero for unused splits, e.g. `1/0/0`; never split a source group |
| Save/run blocked | Apply or explicitly discard pending stage and preprocessing/output edits |
| Output directory exists | Choose a fresh directory, preserving the previous run |
| Permission/storage error | Use a writable local filesystem with sufficient free space and hard-link support |
| Missing RIR or source changed | Relink/re-import the unchanged intended asset and review before rerunning |
| Oversized input or empty Mel filters | Review documented resource limits, FFT/Mel settings, and source rate |
| Worker interrupted | Inspect report/log/manifest; preserve completed outputs and start a fresh run (no resume) |
| Dependency download fails | Check connectivity/proxy/disk space; retry the locked command without changing versions |

## 10. Developer setup and verification status

Install the development group when contributing:

```sh
uv sync --locked --python 3.12 --extra torch
uv run --locked --extra torch ruff check src tests scripts app.py
uv run --locked --extra torch ruff format --check src tests scripts app.py
uv run --locked --extra torch mypy src/waveforge
uv run --locked --extra torch pytest -q
uv run --locked --extra torch python scripts/benchmark.py
```

Read [AGENTS.md](../AGENTS.md), [SPEC.md](../SPEC.md), [PLAN.md](../PLAN.md), and
[TASKS.md](../TASKS.md) before changing behavior. Do not install ad hoc versions
outside the manifest/lockfile. Required-codec tests expect FFmpeg/ffprobe and do not
silently count a skipped decoder test as format support.

[VERIFICATION.md](VERIFICATION.md) records the earlier 53-test result and remaining
acceptance gaps. The publication cleanup checked structure and documentation only;
it did not rerun numerical tests, benchmarks, or deployment acceptance.

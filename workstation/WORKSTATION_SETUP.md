# Setting up a Windows GPU workstation for the AT2 → AT1 pipeline

Step-by-step setup, written for an HP Z2 Tower G1i (Windows 11 Pro, Core Ultra 7 265, 64 GB RAM,
RTX 5070 Ti 16 GB, 512 GB system SSD). It runs the same segmentation as `cluster/run_plate.slurm`
does on a SLURM cluster
(whole cells with the fine-tuned model, then nuclei), followed by the nucleus join, from a GUI or
one command. Everything runs natively on Windows; WSL is not needed. The workstation pieces (the
`at2at1` command, the GUI, these instructions) live in the `workstation` folder of this repo;
the pipeline itself is the rest of the repo, the same code the cluster runs.

**Before you start:** the machine is probably university-managed. Check with department IT that you
can get admin rights (for the driver, long paths and Defender exclusions) and whether remote access
(step 10) is allowed.

---

## 1. NVIDIA driver (driver 570 or newer)

The RTX 5070 Ti is a Blackwell-generation card. PyTorch only supports it in builds for CUDA 12.8 or
newer, and those need driver 570+.

1. Install the latest **Studio** or **Game Ready** driver from https://www.nvidia.com/Download/index.aspx
   (GeForce RTX 50 Series → RTX 5070 Ti → Windows 11).
2. Open **Command Prompt** and run `nvidia-smi`. You should see the RTX 5070 Ti, a driver version of
   570 or higher, and "CUDA Version: 12.8" or higher.

## 2. Windows settings for long runs

Open **PowerShell as Administrator** (Start → type "PowerShell" → right-click → Run as administrator):

```powershell
# Allow file paths over 260 characters (MetaXpress names include a 36-character ID)
New-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" -Name "LongPathsEnabled" -Value 1 -PropertyType DWORD -Force

# Never sleep while plugged in
powercfg /change standby-timeout-ac 0
powercfg /change hibernate-timeout-ac 0

# Stop Defender scanning every TIFF as it is read (use your data folders; create them first)
Add-MpPreference -ExclusionPath "D:\data"
Add-MpPreference -ExclusionPath "D:\results"
```

Then in **Settings → Windows Update → Advanced options → Active hours**, set a window covering your
working day, so Windows won't restart for updates in the middle of a run.

## 3. Storage

The 512 GB system drive is too small to hold plates. A 45-field plate with 5 channels is about 2 GB
raw (each plane is a 2048 × 2048 16-bit TIFF); bigger plates scale with the number of fields.

- **Best:** add a 2–4 TB NVMe SSD if there's a free M.2 slot (check the Z2 G1i service manual or
  open the side panel), or a SATA SSD otherwise. Format it NTFS and give it a letter, e.g. `D:`.
- Suggested layout: `D:\data\<plate>\...\TimePoint_1` for raw images, `D:\results\<plate>` for outputs.
- **A portable SSD from a Mac:** Windows can read it only if it's formatted **exFAT**. If it's APFS
  (the Mac default), Windows can't see it. Check on the Mac with
  `diskutil info /Volumes/<drive> | grep Personality`. Reading plates straight off it over USB works,
  but it's slower than an internal drive.

## 4. Install Git, GitHub CLI and Miniforge

In a normal **Command Prompt**:

```
winget install --id Git.Git -e
winget install --id GitHub.cli -e
winget install --id CondaForge.Miniforge3 -e
```

If `winget` isn't available, use the installers instead: https://git-scm.com/download/win ,
https://cli.github.com , https://conda-forge.org/download/ (Miniforge3 for Windows x86_64).
In the Miniforge installer, keep "Just Me" and the defaults.

Close and reopen the terminal afterwards so the new commands are found. Then:

```
git config --global core.longpaths true
git config --global user.name "Your Name"
git config --global user.email "you@example.com"
gh auth login
```

For `gh auth login`, answer: GitHub.com → HTTPS → Yes (authenticate Git) → Login with a web browser.

## 5. Get the code

```
mkdir C:\code
cd C:\code
gh repo clone <owner>/<this-repo> pipeline
```

## 6. Create the Python environment

From now on use the **Miniforge Prompt** (Start → "Miniforge Prompt"), not the plain Command Prompt:
it's the terminal where `conda` works.

```
cd C:\code\pipeline\workstation
conda env create -f environment.yml
install_windows.bat
```

The first command creates an environment called `at2at1` with just Python 3.11. `install_windows.bat`
then installs PyTorch's CUDA 12.8 build **first, from PyTorch's own site**, followed by the segmentation
pipeline with Cellpose (the folder above), then this folder's `at2at1` command and napari GUI. The order matters: PyPI (pip's default source) only has a CPU build of
PyTorch for Windows, and if pip is allowed to choose, it picks that one. The script ends by printing
whether the GPU is visible. The first install takes 5–15 minutes (PyTorch alone is about 3 GB).

Afterwards, activate the environment in each new Miniforge Prompt with `conda activate at2at1`.

## 7. Check the GPU is really being used

```
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))"
```

Expected: a version ending in `+cu128` (or newer), then `True`, `NVIDIA GeForce RTX 5070 Ti`, `(12, 0)`.

- `AssertionError: Torch not compiled with CUDA enabled`, `False`, or a version with no `+cu…` suffix:
  the CPU build of PyTorch got installed. Replace it (with `(at2at1)` active):
  ```
  pip uninstall -y torch torchvision
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
  ```
- Later, if Cellpose fails with "no kernel image is available for execution on the device": same
  cause (a PyTorch build too old for this GPU) and the same fix.

Then check the code installed correctly by running its built-in software tests: `pytest` in
`C:\code\pipeline\workstation`, then again in `C:\code\pipeline` for the pipeline's own. These test the
code, not the model or your images: they make a tiny fake plate on the fly and use a stand-in for
Cellpose, so they need no GPU, model or data, and each takes under a minute. Checking the model's
accuracy on real images is step 9.

## 8. Copy the model and the labeled validation images

Neither is in git. Copy them from wherever they are kept (a portable or shared drive). The validation
images are the 5 fields with hand-drawn cell labels that the model was scored on (the model's held-out
test set); step 9 uses them.

| what | to the workstation | size |
|---|---|---|
| `models/cpsam_at2at1_tdt_dapi_20260902` | `C:\code\pipeline\models\` | 1.2 GB |
| the labeled test frames (the `*.tif` and `*_seg.npy` files; the `*_flows.tif` aren't needed) | `C:\code\pipeline\validation\test\` | 125 MB |

Then check the model arrived intact:

```
conda activate at2at1
cd C:\code\pipeline
at2at1 check-model
```

It should print `OK: ... is the production model`. Anything else means the copy is damaged or
incomplete: copy it again. This copy also serves as the backup of the production model that
`models/CHECKPOINTS.md` asks for, since cluster scratch space gets purged.

The nuclear step uses Cellpose's base `cpsam` model, which Cellpose downloads (about 1.2 GB) into
`C:\Users\<you>\.cellpose\models` on the first run, so the machine needs internet the first time.

## 9. Validate against the cluster before trusting it

```
at2at1 validate
```

This segments the 5 labeled validation images (step 8) with the production model and scores them
against the hand labels, exactly as recorded in `models/CHECKPOINTS.md`. The cluster and a laptop both gave AP@0.5 0.784
(recall 0.835, precision 0.93). The command prints **PASS** if this machine is within 0.02 of that.
A **FAIL** means something differs: the model file (`at2at1 check-model`), the validation images, or the
PyTorch build (step 7). Don't run plates until it passes.

## 10. Running plates

### With the GUI

For lab members running plates, [GUI_GUIDE.md](GUI_GUIDE.md) is a step-by-step guide that needs no
programming. In short:

Double-click `C:\code\pipeline\workstation\at2at1_gui.bat`. For a desktop shortcut, right-click it and choose
Send to → Desktop (create shortcut). It finds Miniforge and activates the environment itself, so no
Miniforge Prompt is needed. A console window opens next to napari. Leave it open: closing it closes
the GUI.

On the **Run** tab:

- **Raw images:** the plate's `TimePoint_1` folder, as MetaXpress exported it: one `.tif` per channel
  per field, named like `<plate>_C04_s1_w1<ID>.tif` (picking the plate folder above it also works).
  Not the validation images from step 8: those are only for `at2at1 validate`. The GUI says straight
  away how many fields and wells it found and which filters, e.g. "540 image files: 108 fields in 10
  wells. Filters: TRITC, FITC, Cy5, Cy7, DAPI", or that the folder isn't a raw plate.
- **Antibodies:** what's on the variable filters for this plate, e.g. `FITC=Ki67, Cy5=YAP, Cy7=phalloidin`.
  TRITC is always tdTomato and DAPI always DAPI. This is `FILTER_MARKERS` from `run_plate.slurm`, and
  it names the intensity columns (`Ki67_median` rather than `FITC_median`).
- **Output folder:** e.g. `D:\results\plate01`. Picking a folder that already holds a run fills
  in that run's settings, and **Run** then resumes it.
- **Plate map** (optional): a CSV with a `well` column; its other columns (e.g. `condition`) are
  added to `well_summary.csv`.
- **tdTomato gate** (optional, see below).
- **Quick test** (optional): segments only the first 2 fields, so you can check that everything works
  and look at the outputs within a few minutes. Untick it and click **Run** again, with the same
  output folder, to do the rest of the plate: the 2 finished fields are kept.

Click **Run**. It shows the step, a progress bar, the time left and the log, which is also appended
to `OUT\at2at1-gui.log`. **Stop** ends the run, and **Run** again with the same folders picks up
where it stopped. When it finishes, the **Results** tab shows the plate: wells colored by cells per
site, nuclei per site, median cell area, nuclei with no cell mask, or (with a gate) the tdTomato+
fraction. Click a well, or use the arrow keys, to load that field: the raw channels, the cell and
nuclear masks, and any grown bodies. It also opens results made on the cluster (`run1` with its
`run1_nuclei` next to it).

### From the command line

In the Miniforge Prompt, with `(at2at1)` active:

```
at2at1 run D:\data\plate01\2026-11-04\600\TimePoint_1 D:\results\plate01 --filter-markers "FITC=Ki67,Cy5=YAP,Cy7=phalloidin"
```

Add `--plate-map D:\maps\plate01.csv` for conditions. Re-running the same command after an
interruption resumes. `at2at1 run ... --max-sites 2` is a quick test on two fields (the GUI's
**Quick test**); running again without it continues with the rest of the plate.

### What it writes

- `cells\`: whole cells (fine-tuned model on tdTomato + DAPI). `cell_metrics.csv` has one row per
  cell (columns in `docs/OUTPUT_METRICS.md`), `well_summary.csv` one row per well, and `masks\` the label
  images.
- `nuclei\`: the same for nuclei (base `cpsam` on DAPI).
- `joined\`: `nuclei.csv` (one row per nucleus, with its cell and `tdTomato_disk`),
  `cell_metrics_joined.csv` (one row per cell, with its nuclei), `site_summary.csv`, and
  `overlays\`.
- `run.json`: the raw folder, antibodies, gate, the model's checksum and the software versions.

### Choosing the tdTomato gate and re-joining

The gate is a per-plate decision, so a first run joins nuclei to cells without one. Pick it from
`joined\nuclei.csv`, e.g. the 97th percentile of `tdTomato_disk` in the tdTomato-KO well (788 on one
plate, for example), then re-run only the join. It takes minutes and needs no GPU:

```
at2at1 join D:\results\plate01 --gate 834
```

In the GUI: enter the gate, choose **Re-join only**, and click **Run**. With a gate, nuclei above it
are called tdTomato+ (`tdT_pos` in `cell_metrics_joined.csv`), and every tdTomato+ nucleus the cell
model missed gets a body grown over the tdTomato signal (radius 150 px, `cell_source = grown`).

### Starting runs remotely (optional; ask IT first)

- **Remote Desktop** is the simplest: Settings → System → Remote Desktop → On. Connect from a Mac
  with Microsoft's "Windows App", over the VPN if you're off-site.
- **SSH**, for launching and walking away: Settings → System → Optional features → add
  **OpenSSH Server**, then in admin PowerShell: `Start-Service sshd; Set-Service sshd -StartupType Automatic`.
  An SSH session doesn't have `conda activate`, so run through `conda run`:
  ```
  ssh <user>@<workstation> "conda run -n at2at1 --no-capture-output python -m at2at1 run D:\data\...\TimePoint_1 D:\results\..."
  ```

## 11. Keeping it up to date

```
cd C:\code\pipeline
git pull
```

Both the pipeline and the workstation folder are installed in editable mode, so pulled code changes
take effect immediately. Re-run `install_windows.bat` (in the workstation folder) only if a
`pyproject.toml` changed: it skips whatever is already installed.

## Troubleshooting

| symptom | cause / fix |
|---|---|
| `PyTorch sees no GPU` / GUI says "NO GPU" / `Torch not compiled with CUDA enabled` | The CPU build of PyTorch is installed: see the fix in step 7. |
| `no kernel image is available` | PyTorch too old for the 5070 Ti: reinstall the cu128 build (step 7). |
| `model not found` / "The AT2->AT1 model is missing" | Copy the model into `C:\code\pipeline\models\` (step 8). |
| `SHA256 differs` | The model copy is damaged or incomplete: copy it again and run `at2at1 check-model`. |
| `'conda' is not recognized` / `conda activate` fails | You're in the plain Command Prompt; use the Miniforge Prompt, or run `conda init cmd.exe` once. |
| `'at2at1' is not recognized` | The environment isn't active: `conda activate at2at1`. |
| `no .tif files` | Wrong folder: point at the `TimePoint_1` folder that holds the `.tif` files. |
| `none is named like a raw MetaXpress image` | The folder isn't a raw plate (for example the validation images from step 8, which are only for `at2at1 validate`). Pick the plate's `TimePoint_1` folder. |
| `none has both TRITC (tdTomato) and DAPI` | The cell model needs both channels. Check that the plate was imaged with them and that the folder holds every channel's files. |
| Intensity columns named `FITC_median` instead of the antibody | The antibodies weren't given. Re-run into a new output folder with them; resuming with different names would mix column names. |
| GPU out of memory | Close other programs using the GPU (Fiji with GPU plugins, a browser with many tabs) and run again: it resumes. |
| Very slow reading from `D:` | Defender is scanning each file: check the exclusions in step 2. |
| `the GUI needs napari` | Re-run `install_windows.bat` in the workstation folder. |
| `at2at1 needs the segmentation pipeline installed` | With `(at2at1)` active, in `C:\code\pipeline`: `pip install -e .` |
| `at2at1_gui.bat`: "Could not find the at2at1 conda environment" | Miniforge is installed somewhere unusual, or step 6 wasn't done. Open the Miniforge Prompt and run `conda activate at2at1` then `python -m at2at1 gui`. |
| Windows: "...at2at1.exe was blocked by your organization's Device Guard policy", or a Smart App Control notice | Windows blocks the `.exe` launchers pip builds at install time (`at2at1.exe`, `pytest.exe`, `pip.exe`): they're unsigned and new to Windows. `at2at1_gui.bat` and `install_windows.bat` don't use them. On the command line, type `python -m at2at1`, `python -m pytest` and `python -m pip` in place of `at2at1`, `pytest` and `pip`. To see which feature blocked it, check Windows Security → App & browser control → Smart App Control: it can switch itself on after its evaluation period. If it's Off, the block is IT's policy, so tell IT what's being run. |

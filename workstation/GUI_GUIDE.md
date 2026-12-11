# Running a plate on the lab workstation: the AT2 → AT1 program

A guide for anyone in the lab analyzing an AT2 → AT1 plate. No programming is needed. Give the
program a plate imaged on the MetaXpress, and it outlines every cell (with the lab's model, trained
on tdTomato + DAPI) and every nucleus (DAPI). It then matches each nucleus to its cell and calls it
tdTomato+ or −. It writes tables for Excel or Prism, plus pictures for checking the outlines. It's the
same analysis the SLURM cluster runs.

If something goes wrong, the file `at2at1-gui.log` in your output folder records everything the
program did. Include it when asking for help.

## Before you start

- **The images:** the plate's `TimePoint_1` folder as exported by MetaXpress, with one `.tif` per
  channel per field (each imaged position in a well). Copy it to the workstation's drive
  (e.g. `D:\data\`) for speed, or run it straight off an external drive.
- **Plain folder names:** letters, numbers, `-` and `_` only. If Windows shows a box character `□` in
  a name made on the Mac, rename the folder.
- **Know which antibody is on which filter**, e.g. Ki67 on FITC, YAP on Cy5.
- **One plate at a time.** If the program is already open with someone's run going, leave it: closing
  it stops their run.

## 1. Open the program

Double-click the **AT2 → AT1** shortcut on the desktop (or `C:\code\pipeline\workstation\at2at1_gui.bat`).

If Windows says the program **was blocked** (by Smart App Control or a Device Guard policy), open it
this way instead. From the Start menu, open **Miniforge Prompt**, then type these two lines, pressing
Enter after each:

```
conda activate at2at1
python -m at2at1 gui
```

Either way, a **black window** with text stays open: **leave it open**, since closing it closes the
program. Then the viewer opens, with the program's panel on the right (tabs **Run** and **Results**).

Under the **Run** button, a line should say **GPU: NVIDIA GeForce RTX 5070 Ti**. If it says
**NO GPU**, don't run: the install needs fixing (WORKSTATION_SETUP.md, step 7).

## 2. Fill in the Run tab

| box | what to put |
|---|---|
| **Raw images** | **Browse...** to the `TimePoint_1` folder. A line underneath confirms what it found, e.g. *"108 fields in 10 wells. Filters: TRITC, FITC, Cy5, Cy7, DAPI"*. |
| **Antibodies** | `filter=antibody` for each filter except TRITC (always tdTomato) and DAPI, separated by commas: `FITC=Ki67, Cy5=YAP, Cy7=phalloidin`. This names the table columns. Spell the names the same way on every plate. |
| **Output folder** | A **new folder for each plate**, e.g. `D:\results\plate01`. Choosing a folder that holds an earlier run fills in its settings and continues it. |
| **Plate map** (optional) | A CSV saying what's in each well (below). |
| **tdTomato gate** | Leave empty on the first run (step 5). |

**Plate map:** in Excel, put `well` in A1 and `condition` in B1. Then add one row per well, e.g. `C04`
and `tdT-KO` (wells as a letter plus two digits: `C04`, not `C4`). Save it with **File → Save As →
CSV UTF-8**.

**What to run:** keep **Segment cells and nuclei** selected. On a new plate, also tick **Quick
test**: it does just 2 fields in a few minutes, so you can check the outlines (step 4) first. If they
look right, untick it and click **Run** again with the same output folder to do the rest of the plate.

## 3. Run it

Click **Run**. If anything is missing, a message says what to fix. The panel shows the step (1 whole
cells, the slow one; 2 nuclei; 3 matching), a progress bar and the time left.

- You can walk away; overnight runs are fine. Over Remote Desktop, closing the window is fine, but
  don't **Sign out**, which stops the run.
- **Stop** keeps the fields already done. To continue after a Stop, a restart or an accidental
  close: open the program, choose the **same output folder**, and click **Run**.
- **"Finished, but N field(s) failed"**: click **Run** again to retry just those fields.

## 4. Look at the results (Results tab)

It opens by itself when a run ends. For an earlier run, use **Open results folder...**.

- **The plate:** each square is a well, colored by the measure chosen in **Color wells by** (cells per
  field, nuclei per field, median cell area, nuclei with no cell outline, or, after a gate, the
  tdTomato+ fraction). Hover a well for its numbers.
- **Click a well** (or use the arrow keys) to show it in the viewer; **Site** switches fields.
- **Layers** (bottom left; the eye icon shows or hides each): the raw images (tdTomato red, DAPI blue,
  your antibodies hidden at first), **Cells** (outlines), **Nuclei**, and after a gate **Grown
  bodies**.
- **Scroll** to zoom and drag to move. To change brightness, click a raw layer and drag **contrast
  limits** (top left). Nothing you do in the viewer changes the saved results.

**Check:** do the outlines follow the tdTomato cells? Look for big flat cells cut into pieces,
neighbors merged into one, or cells left without an outline. Step 5 recovers most missed tdTomato+
cells through their nuclei.

## 5. Calling tdTomato+ cells: the gate

The first run doesn't call tdTomato+ yet, because the brightness cutoff (the gate) is set for each
plate. **The lab's rule:** the gate is the 97th percentile of `tdTomato_disk` in the tdTomato-KO
well, the brightness only 3% of negative-control nuclei exceed. On one plate, for example, this came to 788.

1. Open `joined\nuclei.csv` in Excel. Each row is a nucleus; column A is its `well`.
2. In an empty cell type `=PERCENTILE.INC(FILTER(K:K, A:A="C04"), 0.97)`. Use your KO well instead of
   `C04`, and the letter of the `tdTomato_disk` column instead of `K`. Round the result.
3. On the Run tab, choose the same output folder, type the number in **tdTomato gate**, choose
   **Re-join only**, and click **Run**. It takes minutes.

Nuclei above the gate are then tdTomato+. tdTomato+ cells the model missed get a **grown body**,
traced along the tdTomato signal from the nucleus, so they're counted and measured too. You can
re-join with another gate at any time. The gate used is saved in `run.json`.

## 6. The output folder

Copy the **whole folder** when moving results. The main files:

| file | what's in it |
|---|---|
| `cells\well_summary.csv` | One row per well: cell count, cells per field, median area, antibody brightness, plate-map columns. |
| `joined\cell_metrics_joined.csv` | One row per cell: size, shape, each antibody's brightness, its nuclei, and after a gate **`tdT_pos`** (TRUE/FALSE). The main table for lineage questions. |
| `joined\nuclei.csv` | One row per nucleus: its tdTomato (`tdTomato_disk`), and the cell it's in (`cell_id` 0 = none). |
| `joined\overlays\` | A picture per field. White = cell outline; green / grey = tdTomato+ / − nucleus; cyan = grown body. |

When using the numbers:

- For tdTomato+ / −, use **`tdT_pos`**, not `tdTomato_median`: a whole-cell average makes big flat
  cells look dimmer.
- `tdT_pos` is FALSE for a cell with no nucleus (`n_nuclei` = 0): that means "can't tell", not
  negative.
- The field is the replicate: summarize each field, then the well.
- Sizes are in pixels. Convert with your objective's µm-per-pixel. Every column is defined in
  `docs/OUTPUT_METRICS.md`.

## Troubleshooting

| what you see | what to do |
|---|---|
| A Windows notice that something was **blocked** by Smart App Control or a Device Guard policy | Open the program from the Miniforge Prompt instead (step 1). |
| Black window: *"Could not find the at2at1 conda environment"* | The program isn't installed for this Windows account. Log in with the account it was set up on. |
| *"No .tif files here"* or *"none is named like a raw MetaXpress image"* | Choose the plate's `TimePoint_1` folder, as exported by MetaXpress (not images re-saved from Fiji). |
| A box saying the output folder holds **a different raw folder** | It's another plate's output: click **No** and choose a new folder. Click **Yes** only if it's the same plate on a new drive letter (an external drive's letter can change). |
| *"GPU out of memory"* in the log | Close other programs (Fiji, browsers) and click **Run** again. |
| *"Raw images not found"* on the Results tab | Plug in the drive with the raw images, set **Raw images** on the Run tab, and reopen the results. |
| *"Stopped with an error"* | The end of the log says why. The troubleshooting table in [WORKSTATION_SETUP.md](WORKSTATION_SETUP.md) covers common causes. |

// fiji_check_cell.ijm — reproduce one row of cell_metrics.csv in Fiji.
//
// Edit the four paths/ids below, then Plugins > Macros > Run (or drag the file onto Fiji).
// It prints: area, raw median in the cell, background (median of all non-cell pixels),
// corrected median (= raw median - background, floored at 0) and integrated density,
// for the chosen cell and channel. Compare with the CSV columns
//   area, <marker>_median_raw, <marker>_median, <marker>_integrated.
//
// Which raw file is which marker: open the file, Image > Show Info, look for
// _IllumSetting_  (TRITC = tdTomato, DAPI-PS = DAPI, FITC/Cy5/Cy7 = whatever the plate's
// staining sheet says — e.g. FITC -> Ager, Cy5 -> Aqp5).

instances = "/PATH/TO/results/run1/masks/C04_s5_instances.png";
rawfile   = "/PATH/TO/TimePoint_1/<plate>_C04_s5_w1<UUID>.tif";
cellId    = 40;
marker    = "tdTomato";

run("Set Measurements...", "area median integrated redirect=None decimal=3");
run("Clear Results");

// --- label image: ROI of the one cell, and ROI of everything outside all cells
open(instances); rename("labels");
run("Set Scale...", "distance=0 known=0 unit=pixel");     // measure in pixels, like the CSV
setThreshold(cellId, cellId);
run("Create Selection");
roiManager("reset"); roiManager("Add");                     // ROI 0 = the cell
resetThreshold();
setThreshold(0, 0);
run("Create Selection");
roiManager("Add");                                          // ROI 1 = background (all non-cell pixels)
resetThreshold();

// --- raw channel: measure both ROIs
open(rawfile); rename("raw");
run("Set Scale...", "distance=0 known=0 unit=pixel");
roiManager("Select", 0); run("Measure");
roiManager("Select", 1); run("Measure");

area   = getResult("Area", 0);
medRaw = getResult("Median", 0);
intDen = getResult("IntDen", 0);
bg     = getResult("Median", 1);
med    = maxOf(medRaw - bg, 0);
integ  = intDen - area * bg;    // equals the CSV when no pixel in the cell is below background

print("cell " + cellId + "  channel " + marker);
print("  area              = " + area      + "   (CSV: area)");
print("  median_raw        = " + medRaw    + "   (CSV: " + marker + "_median_raw)");
print("  background        = " + bg        + "   (median of all non-cell pixels)");
print("  median (corrected)= " + med       + "   (CSV: " + marker + "_median)");
print("  integrated        = " + integ     + "   (CSV: " + marker + "_integrated; exact unless some pixels < background)");

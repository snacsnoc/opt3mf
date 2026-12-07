## Interior feedrates versus Studio settings

I compared the feedrate rewrite with changing only `sparse_infill_speed` and `internal_solid_infill_speed` in Studio 02.09.02.62, starting each trial from the original project with inner-wall replay disabled. I tested the native settings separately so their effect was clear. The 500 mm/s setting left Studio to apply its flow and motion limits, with the interior roads averaging 45–116 mm/s across these three plates.

| Plate | Interior moves sped up / eligible | Rewrite saving in replay | Native saving at 126 mm/s | Native saving at 500 mm/s |
| --- | ---: | ---: | ---: | ---: |
| Splash Guard Rev A, left | 355 / 8,840 | 1.8 s | 3m 15s | 4m 21s |
| WideMat V3, two pieces | 1,885 / 41,381 | 17.9 s | 4m 03s | 5m 27s |
| Pocket Machine V6 green, seven pieces | 867 / 5,033 | 4.7 s | Already above 126 | 5.2 s |

I dropped the interior-feed rewrite after this comparison because all three savings were within the timing tolerance, so YOLO kept the original toolpath. Splash Guard and WideMat also failed the rewrite's thermal comparison. Changing the native settings passed verification at the same estimated filament use, and on both 80 mm/s profiles, a target of 126 mm/s recovered most of the available saving.

On a 150 × 150 × 2 mm test tile, the rewrite cut 47m 18s in replay but failed the thermal comparison, while the native settings saved 55m 10s and passed the export checks. I haven't measured bonding on the faster prints.

## Routing didn't get much time back

I tested route reordering on the original G-code from Studio 02.09.01.70, keeping the printed roads fixed and replaying the alternatives without extra slices.

| Fixture | Native replay | Saving from routing |
| --- | ---: | ---: |
| WideMat | 26,436.59 s | 6.30 s |
| Open Cup | 1,317.49 s | 0.40 s |
| Grille | 3,676.50 s | 0.60 s |
| L-bracket | 1,622.81 s | 0.36 s |

The reorder trials recovered very little time on these files, and none of the tested planar connectors met the support, clearance and extrusion checks. The cup looked promising for a helical path, but its layer changes included conditional timelapse and head-detection commands that I couldn't safely move extrusion across.

Park, Nam and Yegizbayev combined contour reordering, helical ramps and branch transitions, with physical prints in their dataset, including on a P1S. Their results give us other approaches to investigate, though the table above only measures replay on A1 mini toolpaths. [Helical toolpath paper](https://doi.org/10.1093/jcde/qwag098) · [Dataset](https://zenodo.org/records/23081984) · [Eulerian sparse infill](https://doi.org/10.1016/j.cad.2020.102880)

## WideMat travel experiments

WideMat V3 Measured spent 4,215 s in travel, with about 3,354 s outside machine service. I replayed the exact saved toolpath at 26,362.87 s. Rebuilding it with no edits produced identical bytes and replay time.

| Trial on the same WideMat toolpath | Replay | Time saved |
| --- | ---: | ---: |
| Native | 26,362.87 s | — |
| Rebuilt, native object order | 26,279.05 s | 83.82 s |
| Rebuilt, cooling-constrained object order | 26,259.52 s | 103.35 s |
| Native path with faster XY transfers | 26,201.02 s | 161.85 s |

The rebuild changed how the nozzle entered each object, with reordering saving another 19.53 s. It also changed 533 joins after machine service when replayed with object cancellation, so I kept it as an experiment.

The previous reorder was 2.94 s slower on this same file. Raising its limits from 400 to 1,200 moves and 32 to 64 road runs made no difference because protected commands and unresolved motion had already split the paths into smaller windows. That search also tried path reversal and alternate entry points on eligible interior paths.

WideMat's normal travel was set to 150 mm/s, so I tried increasing feedrates on 4,423 resolved XY moves within the planner and machine limits. This kept the original XYZ path, acceleration, retraction, wipe, lift, prime and deposition commands, including the protected object entries.

All 554 service joins and deposited paths matched across five replay scenarios, including cancellation at the start and midway through the job. Including diagonal lift moves made no further difference. The edited path passed the modeled layer-cooling and thermal checks, and the verified package used 146.34 g with the same deposited roads and modeled capacity as the control.

The comparison plates already requested travel at or above the machine ceiling. Each no-edit rebuild matched the input replay, and the travel feedrate trial found no eligible increase.

| Comparison toolpath | Input and rebuilt replay | Modeled travel |
| --- | ---: | ---: |
| Helio plate, native | 7,452.28 s | 1,386.80 s |
| Square pair, saved winner | 2,500.13 s | 170.34 s |
| Pocket Machine green, saved winner | 1,784.15 s | 187.07 s |
| Coffee Cart Deck, saved winner | 4,771.12 s | 508.57 s |

I dropped the feedrate strategy from YOLO because it saved 0.61% on WideMat and found no eligible change on the four comparison plates. Printed time, ringing, fit and bonding remain unmeasured.

## Studio's intermediate slice data

I also tried Studio's `--export-slicedata`, whose fill surfaces improved raster prediction on the test part and picked the same winning angle. The bridge contours looked promising, with predicted chord length falling 87%, but the sliced result took 4.7% longer to extrude bridges and increased unsupported-start path length by 19.7%.

The extra geometry was useful for ranking raster angles, but shorter predicted bridge chords led to a worse toolpath. I'd use more of Studio's intermediate data where it improves candidate selection, then keep checking the result against the emitted G-code.

## Wave overhangs

I tried the OrcaSlicer WaveOverhangs v0.4.0 fork on a hollow cube, a flange bracket and the wave demonstrator. I sliced the cube twice in the same project, with tree supports enabled both times. Adding waves capped at six passes saved 1m 36s in replay and 2.05 g, mostly in support material, but left a 20 mm stretch of extrusion hanging in midair on the first solid layer over the roof.

The fork removes normal fill across the whole overhang once it generates a wave, even where the wave stops short. It also clears the automatic tree-support locations for that layer. The next solid layer still prints across those gaps. I saw the same problem on the flange and the demonstrator. [Fill removal](https://github.com/dennisklappe/OrcaSlicer-WaveOverhangs/blob/f6a901d/src/libslic3r/PerimeterGenerator.cpp#L1399-L1457) · [Tree support](https://github.com/dennisklappe/OrcaSlicer-WaveOverhangs/blob/f6a901d/src/libslic3r/Support/TreeSupport.cpp#L1070-L1099)

I forced supports under the gap, but the slicer still skipped the bridge layer that would have given the solid fill something to land on. That slice took 2m 38s longer than trees alone and saved just 0.13 g. Letting the waves finish brought the unsupported run down to 0.30 mm, at 31m 47s in replay versus 26m 10s with trees. I left the fork out of opt3mf. I haven't printed these slices.

## YOLO bridge checks

YOLO checks the fresh slice for longer unsupported solid runs and additional
unsupported bridge starts. With a 0.4 mm nozzle, bridges backed at the start may
span up to 20 mm, or the original span plus 0.5 mm if longer. Results using this
allowance are marked `experimental_with_deviations`.

When an eligible bridge fails, YOLO can try a localized overlap or bottom-shell
repair and verify a fresh slice of the repaired project.

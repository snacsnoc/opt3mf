# Pulling apart a Helio Additive export

Bambu Studio had a Helio Additive trial, so I ran it on an A1 mini plate with a nozzle, a grommet and a tray. I wanted to see what changed in the G-code and whether I could get the same time back with Studio settings.

I resolved modal feedrates, measured arc lengths, and matched extrusion moves by layer, endpoints, extrusion amount and arc geometry. About 105,000 moves matched exactly. The files differed slightly in the lower layers. Above Z = 25.16 mm, all 16,095 extrusion moves matched.

Most of the speedup came from the walls. The matched wall moves kept their commanded acceleration. In the upper nozzle, median outer-wall flow went from 2.84 to 10.24 mm³/s, still below the 22 mm³/s profile limit. The stock walls had room to go faster.

The export also had 109,682 Helio thermal annotations. At Z = 60 mm, four inner-wall moves all had `ti.mean=1.00` and sped up from 40 to 170 mm/s. I don't know which simulation pass those annotations came from. The sign alone didn't explain which walls Helio sped up.

## What Studio settings could do

I sliced the cooling changes independently, these are whole-plate motion replay times.

| Recipe | Replay |
| --- | ---: |
| Control, 6 s cooling target | 2h 04m 12s |
| 3 s cooling target | 1h 43m 07s |
| 2 s cooling target | 1h 40m 34s |
| Helio export | 1h 37m 12s |
| 2 s cooling, nozzle outer wall at 200 mm/s | 1h 36m 24s |

The 2 s setting recovered about 88% of Helio's replay savings. Disabling cooling slowdown entirely gained less than a second over 2 s. In a separate check, I capped Helio's G-code at the stock grommet outer and inner wall speeds and the stock nozzle outer-wall speed. Together those caps erased Helio's lower-section advantage over the native 2 s slice.

For the native validation I reduced an imported nozzle inner-wall override from 1,250 to 500 mm/s to clear the commanded-axis check. The corrected control retained the original replay time and deposition. The 2 s / 200 mm/s trial kept the same deposited geometry and 33.29 g of estimated filament as that control. It passed the production checks for the existing geometry deviations and ran 48 seconds faster than Helio in replay.

## What went into opt3mf

The cooling and wall-speed trials above were selected by hand. I added those settings to YOLO so it could try them automatically, including wall-speed changes on individual parts. In a separate search with 65 slices, YOLO still didn't reach the useful combinations early enough on the corrected Helio plate.

Adding those candidates helped on a separate 100 mm cup, where the selected replay fell from 55m 17s to 43m 40s compared with the earlier search. The Hook and A1 mini stabiliser results stayed the same.

The original Helio project and exports aren't bundled. These are observations from that plate and the separate search comparison. I haven't measured finish or layer bonding on the faster slices.

# Infill direction and material placement

These trials compare changing infill direction with moving material toward the bend of the [bundled L-bracket](../examples/cases/l_bracket.3mf). All used three walls and aligned rectilinear infill, sliced in Studio 02.09.02.62 with the 0.4 mm A1 mini profile. The control used 15% infill at 45°.

The assumed load was bending along X with depth along Z. Fixture planes were at X = 67.5 and 112.5 mm in the original part frame.

| Recipe | Motion replay | Estimated filament | Bending section modulus vs. control |
| --- | ---: | ---: | ---: |
| Uniform 45°, 15% | 1708.53 s | 12.273 g | 100.00% |
| Local infill increase to 27% | 1722.73 s | 12.269 g | 99.21% |
| Move material from a donor region into the stressed region | 1740.36 s | 12.368 g | 93.88% |
| Whole-part raster at 0°, 15% | 1597.07 s | 11.226 g | 99.84% |
| Whole-part raster at 0°, 18% | 1649.11 s | 13.007 g | 121.45% |

Increasing local density to 27% left less sparse infill inside the modifier box than stock, so the density setting alone couldn't tell us whether the reinforcement worked.

The redistribution trial put material in the intended region, but reduced the weakest bending section. Checking only the reinforced region would miss the cost of removing material elsewhere.

Changing the whole-part raster to 0° at stock density saved 111 seconds in replay while keeping almost the same section modulus. At 18% density, the same direction improved the section estimate while using more filament. The existing raster search already included the stock-density recipe.

The mesh stress field guides candidate generation. The section values above come from the deposited geometry and describe how material is arranged around the bending axis at the weakest comparable section. Stiffness, bond strength and failure load were not physically measured.

## Ranking raster directions

The geometry used for ranking needs to match the surface being filled. On a stepped part, an exposed top can be a narrow shelf within a much larger mesh cross-section. Using that full cross-section can favor a direction that does little for the shelf.

On a fixture with 3 mm steps, replay took 581.5 s at 0°, 604.0 s at 45°, and 609.1 s at 90°. Ranking from Studio's deposited surface roads nominated 0°, the fastest of those slices.

The angle search also checks intermediate headings because a part's long axis can fall between 0°, 45° and 90°. Studio still slices the proposed angle to establish whether it produces a faster path.

## Capacity and stiffness

The weakest section alone doesn't describe how much the bracket bends. The section scorer also calculates the second moment of area. Combining that with the bending load along the fixture span gives a compliance estimate, including the regions that lost material.

| Same slices | Weakest section modulus | Section-based stiffness | Density-weighted voxel stiffness |
| --- | ---: | ---: | ---: |
| Uniform control | 100.0% | 100.0% | 100.0% |
| Move material out of the donor box | 93.9% | 108.2% | 106.0–111.3% |
| Whole-part 0° raster, 15% | 99.8% | 88.4% | 76.0–87.1% |
| Near-mass-matched 90° raster | 100.2% | 96.1% | 100.9–101.9% |

The 0° raster retained nearly all of the weakest section modulus while its section-based stiffness fell to 88.4%. The redistribution trial had a weaker minimum section and higher estimated stiffness across the span, so a candidate can improve one measure while making the other worse.

The voxel range comes from changing how deposited density maps to stiffness on a 6 mm grid. For the 90° raster, even the direction of the predicted stiffness change depends on which model we use.

After parsing, the section estimate took about 20–30 ms per slice. The voxel calculation took about half a second, mostly mapping deposition onto the grid. Balanced can use the section-based bending estimate for declared loads while retaining its deposited-capacity floor.

A matched load-deflection test of the control and 0° raster would check the predicted stiffness difference. These results alone don't establish physical strength or functional equivalence.

## Related work

- SISCO maps finite-element stress to local infill densities and measures stiffness in physical bending tests. It provides a comparison for the material redistribution trials. [Ebrahimi et al., SISCO](https://doi.org/10.1016/j.rineng.2026.111584)
- The KIT work follows local principal stress trajectories. A straight Studio raster can test an overall heading with much less control over individual paths. [Biomechanical optimization of printing paths in Fused Filament Fabrication](https://publikationen.bibliothek.kit.edu/1000189409)

# Global data

## `gem_active_faults.npz`: GEM Global Active Faults Database (adapted)

Licence: [Creative Commons Attribution-ShareAlike 4.0 International
(CC BY-SA 4.0)](https://creativecommons.org/licenses/by-sa/4.0/). This file
is an adaptation of the GEM GAF-DB and is shared under the same licence. The
licence of this file does not extend to the code of `source_modelling`.

Source: Styron, Richard, and Marco Pagani. "The GEM Global Active Faults
Database." *Earthquake Spectra*, vol. 36, no. 1_suppl, Oct. 2020,
pp. 160–180, doi:10.1177/8755293020944182.
<https://github.com/GEMScienceTools/gem-global-active-faults>, file
`geojson/gem_active_faults_harmonized.geojson` at commit
`56816508ad92fd6846dad1163b1c8c01376a2cd1`. © GEM Foundation and the
contributors of the regional compilations listed in the GAF-DB README.

Changes: the traces and a subset of the attributes were converted to NumPy
arrays. Missing dips and rakes were filled in from the slip type, recorded
rakes far from the rake of the slip type were replaced, and traces with a
recorded dip direction were reversed where needed to dip to the right. See
`scripts/build_gem_active_faults.py` for the exact rules.

## `slab2.npz`: Slab2

Public domain (USGS). Hayes, G. P., Moore, G. L., Portner, D. E., Hearne,
M., Flamme, H., Furtney, M., and Smoczyk, G. M. (2018). Slab2, a
comprehensive subduction zone geometry model. *Science* 362, 58–61,
doi:10.1126/science.aat4723. Taken from the grids shipped with CatSep
(<https://github.com/DOI-USGS/neic-catalog-separation>, public domain) and
quantised by `scripts/build_slab2_moho.py`.

## `crust1_moho.npz`: CRUST1.0 depth to Moho

Laske, G., Masters, G., Ma, Z., and Pasyanos, M. (2013). Update on
CRUST1.0, a 1-degree global model of Earth's crust. *Geophysical Research
Abstracts* 15, EGU2013-2658. Taken from the grid shipped with CatSep and
converted by `scripts/build_slab2_moho.py`.

## `nodal_plane_model.json`: global nodal plane model

The weights and depth temperature of the `global` region, fitted by
`scripts/evaluate_fault_model_transfer.py` to New Zealand (GeoNet) and
worldwide (SRCMOD) events scored against the GAF-DB.

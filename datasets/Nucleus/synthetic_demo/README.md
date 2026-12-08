# Four-class severity demo images

Parents (real DAPI micrographs) were HELD OUT of the exported AI severity model: the model never saw these micrographs or any synthetic variant of them.

* `real/` untouched originals (expected call: Control, no measurable damage)
* `Control/ Mild/ Moderate/ Severe/` synthetic damage at the named grade (mechanism-based generator); parameters in `demo_manifest.csv`

Synthetic images are for demonstration and benchmarking only; they are not real damaged tissue.

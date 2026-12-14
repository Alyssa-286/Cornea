Demo images for the Cornea AI "Analyze images" page (drag & drop onto the upload zone).

All images come from 5 real micrographs that were HELD OUT of the exported model's training,
so the model has never seen them.

  BEST_4_for_live_demo/  one micrograph at each grade (Control, Mild, Moderate, Severe) - clearest set
  0_Real_untouched/      the 5 original real micrographs (expected: Control)
  1_Control/ 2_Mild/ 3_Moderate/ 4_Severe/   synthetic damage at each grade, 5 images each

The folder name is the expected grade. Mild/Moderate/Severe are synthetic damage generated
from the real micrograph (src/cornea_ml/nucleus/synth.py); they are not real damaged tissue.
Source copy: datasets/Nucleus/synthetic_demo (with demo_manifest.csv).

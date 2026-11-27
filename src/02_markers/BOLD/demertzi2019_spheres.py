"""Register the Demertzi et al. (2019) seed coordinates in junifer.

Demertzi, A., Tagliazucchi, E., Dehaene, S., et al. (2019). Human
consciousness is supported by dynamic complex patterns of brain signal
coordination. Science Advances, 5(2), eaat7603.

Coordinates (MNI, mm) from Table S2 of the Supplementary Materials: 42
spheres of 10 mm diameter (radius 5 mm) around peak coordinates from the
literature. Two pairs are closer than 10 mm and overlap at radius 5 mm
(left/right salience SMA: 8 mm; left auditory STG / PCG: 9.5 mm), so the
marker needs allow_overlap: true.

The VOI names follow the Schaefer style {hemisphere}_{Network}_{region}
(hemisphere: LH, RH, or M for midline), so 02_join_BOLD_events.py's
add_network_prefix gives columns like DEFAULT_M_Default_PCC.

Used by 01_compute_BOLD_spheres.yaml through `with:`.
"""

import numpy as np
from junifer.data import register_data

DEMERTZI2019 = [
    # Default mode network
    ("M_Default_PCC", (0, -52, 27)),  # posterior cingulate / precuneus, BA31
    ("M_Default_MPFC", (-1, 54, 27)),  # medial prefrontal, BA9
    ("LH_Default_LPC", (-46, -66, 30)),  # lateral parietal, BA39
    ("RH_Default_LPC", (49, -63, 33)),
    ("LH_Default_ITC", (-61, -24, -9)),  # inferior temporal, BA21
    ("RH_Default_ITC", (58, -24, -9)),
    # Frontoparietal network
    ("LH_FrontoParietal_DLPFC", (-43, 22, 34)),  # BA9
    ("RH_FrontoParietal_DLPFC", (43, 22, 34)),
    ("LH_FrontoParietal_IPL", (-51, -51, 36)),  # inferior parietal, BA40
    ("RH_FrontoParietal_IPL", (51, -47, 42)),
    ("LH_FrontoParietal_PMC", (-41, 3, 36)),  # premotor, BA6
    ("RH_FrontoParietal_PMC", (41, 3, 36)),
    ("M_FrontoParietal_MCC", (0, -29, 30)),  # midcingulate, BA23
    ("LH_FrontoParietal_AG", (-31, -59, 42)),  # angular gyrus, BA39
    ("RH_FrontoParietal_AG", (30, -61, 39)),
    # Salience network
    ("LH_Salience_FI", (-40, 18, -12)),  # orbital frontoinsula, BA12
    ("RH_Salience_FI", (42, 10, -12)),
    ("LH_Salience_TempPol", (-52, 16, -14)),  # temporal pole, BA38
    ("RH_Salience_TempPol", (52, 20, -18)),
    ("M_Salience_ParCing", (0, 44, 28)),  # paracingulate, BA32
    ("M_Salience_dACC", (-6, 18, 30)),  # dorsal anterior cingulate, BA24
    ("LH_Salience_SMA", (-4, 14, 48)),  # supplementary motor area, BA6
    ("RH_Salience_SMA", (4, 14, 48)),
    ("LH_Salience_Oper", (-60, -40, 40)),  # parietal operculum, BA40
    ("RH_Salience_Oper", (58, -40, 30)),
    ("RH_Salience_VLPFC", (42, 46, 0)),  # ventrolateral prefrontal, BA47
    ("LH_Salience_DLPFC", (-38, 52, 10)),  # BA46
    ("RH_Salience_DLPFC", (30, 48, 22)),
    # Auditory network
    ("LH_Auditory_STG", (-44, -6, 11)),  # sup. transverse temporal, BA41/42
    ("RH_Auditory_STG", (44, -6, 11)),
    ("LH_Auditory_PCG", (-53, -6, 8)),  # precentral gyrus, BA6
    ("RH_Auditory_PCG", (58, -6, 11)),
    ("M_Auditory_ACC", (6, -7, 43)),  # anterior cingulate, BA24
    # Sensorimotor network
    ("LH_Sensorimotor_M1", (-39, -26, 51)),  # primary motor, BA3
    ("RH_Sensorimotor_M1", (38, -26, 48)),
    ("M_Sensorimotor_SMA", (0, -21, 48)),
    # Visual network
    ("LH_Visual_PrimVis", (-13, -85, 6)),  # BA17
    ("RH_Visual_PrimVis", (8, -82, 6)),
    ("LH_Visual_SecVis", (-6, -78, -3)),  # BA18
    ("RH_Visual_SecVis", (6, -78, -3)),
    ("LH_Visual_AssocVis", (-30, -89, 20)),  # BA19
    ("RH_Visual_AssocVis", (30, -89, 20)),
]

register_data(
    kind="coordinates",
    name="Demertzi2019",
    coordinates=np.array([xyz for _, xyz in DEMERTZI2019], dtype=float),
    voi_names=[name for name, _ in DEMERTZI2019],
    space="MNI",
    overwrite=True,
)

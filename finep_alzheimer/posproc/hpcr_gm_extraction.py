import logging

import numpy as np

from finep_alzheimer.posproc.rois import RoiStructure


def hpcr_gm_extractor(rois: dict) -> list:
    """
    Build the GM mask for each hemisphere by joining the cortical ROIs.

    Result = binary union of entorhinal + Hippocampus + parahippocampal ROIs.
    No morphological post-processing is applied: each ROI already represents
    cortical GM voxels as parcellated by FastSurfer (DKT atlas), so the union
    is the correct GM mask.
    """
    output = []
    for hemi, values in rois.items():
        if len(values) > 0 and len(values) < 3:
            logging.warning(
                "To extract gray matter from Hippocampus Regions (hpcr) is "
                "needed Hippocampus, entorhinal and parahippocampal cortical "
                f"extractions, only {len(values)} were given"
            )
            continue
        if not values:
            continue

        gm_mask = (sum(values) > 0).astype(np.uint8)
        output.append(
            RoiStructure(structure="hpcr_gm", hemisphere=hemi, data=gm_mask)
        )

    return output


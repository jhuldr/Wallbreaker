#!/usr/bin/env python

"""
Wallbreaker wrapper around the local ROI pipeline.
"""

from pathlib import Path
import sys


WALLBREAKER_ROOT = Path(__file__).resolve().parent
LOCAL_SRC = WALLBREAKER_ROOT / "src"
sys.path.insert(0, str(LOCAL_SRC))

import pipeline_hierarchy as base


_ORIG_BUILD_ROI_TAG = base.build_roi_tag


def build_clean_roi_tag(args):
    tag = _ORIG_BUILD_ROI_TAG(args)
    tag = tag.replace("biased_hierarchical", "hierarchy_degradation")
    tag = tag.replace("subspaceaug", "subspace_perturbation")
    tag = tag.replace("bottleneck", "subspace_compression")
    return tag


base.build_roi_tag = build_clean_roi_tag


if __name__ == "__main__":
    base.main()

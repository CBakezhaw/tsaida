"""Gini / Pearson dependence measures (one-shot, structural, paradigm).
feature_maps.py has the wrappers for ts_aida_score."""

from . import asymmetry, gini, one_shot, paradigm, pearson, structural
from .feature_maps import (
    gini_asymmetry_feature_map,
    gini_asymmetry_scorer,
    gini_dependence_feature_map,
    gini_one_shot_scorer,
    pearson_dependence_feature_map,
    pearson_one_shot_scorer,
)
from .gini import gini_corr
from .paradigm import mmd2, paradigm_score
from .pearson import pearson_corr
from .structural import long_run_covariance, structural_score, structural_scores


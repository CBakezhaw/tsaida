"""TS-AIDA: AIDA isolation scores on Fourier-thresholded subsequences.

Extra stuff in tsaida.transforms (other feature maps), tsaida.measures
(Gini / Pearson) and tsaida.explain (TIX).
"""

from .aida import AIDA, aida_score, distance_profile, isolation_moments
from .detector import TSAIDA
from .dft import dft_denoise, dft_feature_map, dft_reference_distance
from .metrics import (
    average_precision,
    compute_alarms,
    evaluate,
    normalized_average_precision,
    roc_auc,
)
from .stream import StreamTSAIDA, causal_threshold, dft_batch_feature_map, dft_reference_stream
from .thresholds import cusum_alarms, cusum_calibrate, empirical_threshold, pot_threshold, rolling_alarms
from .ts_aida import ts_aida_score

__version__ = "0.1.0"

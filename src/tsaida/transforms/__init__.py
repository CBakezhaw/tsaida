"""Other window transforms to try with ts_aida_score(feature_map=...).

Wavelets need PyWavelets and the DCT needs scipy (pip install tsaida[transforms]).
"""

from .chebyshev import chebyshev_denoise, chebyshev_feature_map
from .composition import compose
from .dct import dct_denoise, dct_feature_map
from .dft_cross_channel import dft_cross_only_feature_map, dft_plus_cross_feature_map
from .dft_cross_phase import cross_spectrum, dft_cross_phase_feature_map, dft_plus_cross_phase_feature_map
from .eigenvalue import eigenvalue_random_signature_feature_map, eigenvalue_spectrum_feature_map
from .fourier_summary_random_signature import fourier_summary_random_signature_feature_map
from .random_signature import random_signature_feature_map, random_signature_from_path
from .random_signature_rolling_stats import random_signature_rolling_stats_feature_map
from .rolling_asymmetry import asymmetry_random_signature_feature_map, rolling_asymmetry_path
from .rolling_correlation import correlation_random_signature_feature_map, rolling_correlation_path
from .summary_stats import summary_stats_feature_map
from .wavelet import wavelet_feature_map
from .wavelet_cross_channel import wavelet_cross_only_feature_map, wavelet_plus_cross_feature_map
from .wavelet_spectral import wavelet_cdf_feature_map, wavelet_log_magnitude_feature_map, wavelet_sqrt_feature_map
from .wavelet_swt import wavelet_swt_feature_map

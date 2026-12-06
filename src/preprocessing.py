from src.feature_extraction import N_FEATURES, extract_features


N_MFCC = N_FEATURES


def get_mfcc(file_path, n_mfcc=N_MFCC):
    """Compatibility wrapper returning chronological 39-dimensional MFCC features."""
    if n_mfcc != N_FEATURES:
        raise ValueError(f"This pipeline returns exactly {N_FEATURES} features")
    return extract_features(file_path)

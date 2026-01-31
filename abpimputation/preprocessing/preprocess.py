import sys
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.signal import find_peaks, filtfilt, firwin
from sklearn.preprocessing import StandardScaler, RobustScaler

sys.path.append("../")
from abpimputation import project_configs


def proximity(series: pd.Series):
    """Distance in samples since the most recent valid (non-NaN) measurement."""
    groupby_idx = series.notnull().cumsum()
    groupby = series.groupby(groupby_idx)
    return groupby.apply(lambda x: pd.Series(range(len(x)))).values


def create_additional_features(input_merged: pd.DataFrame, plot=False):
    """
    Simplified version for when no NIBP columns are available.
    Just forward-fills missing values and renames signals.
    """
    # Forward-fill and then fill remaining NaNs with 0
    waveform_df = input_merged.fillna(method='ffill')
    waveform_df = waveform_df.fillna(0)

    # Rename to ekg/ppg/art according to project_configs
    waveform_df.rename(columns=project_configs.signal_column_names, inplace=True)
    print("merged shape:", waveform_df.shape)
    print(waveform_df.head())

    # Keep only core signals
    waveform_df = waveform_df[["ekg", "ppg", "art"]]
    return waveform_df


def filter_wave(data, cutoff, taps, btype, fs=100):
    """Apply filtering to the waveforms."""
    if btype == 'lowpass':
        b = firwin(taps, cutoff, window='hamming', fs=fs)
    elif btype == 'bandpass':
        b = firwin(taps, cutoff, window='hamming', pass_zero=False)
    elif btype == 'highpass':
        b = firwin(taps, cutoff, window='hamming', pass_zero=False)
    wav_filter = filtfilt(b, 1, data)
    return wav_filter


def filter_df(wave_df: pd.DataFrame, taps=31, sample_rate=100):
    """Filters the waveform dataframe using low-pass filter to remove noise."""
    fmax = sample_rate / 2.
    filtertypes = {
        'exp1': {'btype': 'lowpass', 'cutoff': 45 / fmax,
                 'median_window': 100, 'median_thresh': 3}
    }

    wave_df_filtered = pd.DataFrame(index=wave_df.index)

    # cutoff frequency for each waveform
    feature_freq = {"ekg": 16.,
                    "ppg": 16.,
                    "art": 16.}

    for feature in feature_freq.keys():
        wave_df_filtered[feature] = filter_wave(
            wave_df[feature],
            feature_freq[feature],
            taps,
            filtertypes['exp1']['btype'],
            fs=sample_rate
        )

    return wave_df_filtered


def preprocess(wave_df: pd.DataFrame):
    """Rename columns, filter, and add simple features."""
    # Map original column names to ekg/ppg/art as defined in project_configs
    wave_df.rename(columns=project_configs.signal_column_names, inplace=True)

    # low-pass filter signal to remove artifacts
    wave_df[["ekg", "ppg", "art"]] = filter_df(
        wave_df[["ekg", "ppg", "art"]],
        sample_rate=project_configs.sample_freq
    )

    # create additional features from signal
    wave_df = create_additional_features(wave_df)
    return wave_df


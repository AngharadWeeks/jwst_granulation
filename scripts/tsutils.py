import pandas as pd
import astropy 
import matplotlib.pyplot as plt
import numpy as np


def calculate_Lomb_Scargle(time, flux):
    time = time - time[0]

    oversample_factor = 5.
    nyquist = 0.5 * (1.0 / (np.median(np.diff(time))))
    fs = (1.0 / (time[-1] - time[0])) / oversample_factor
    print('fs', fs)
    fs = max(0.005, fs)
    frequency = np.arange(fs, nyquist, fs)

    # ----- Calculate the amplitude spectrum ----------------------------------
    N = float(len(time))
    LS = LombScargle(time, flux)
    PLS = LS.power(frequency, method='fast', normalization="psd")
    amplitude = np.sqrt(4*PLS/N)
    amplitude = np.sqrt(PLS) * np.sqrt(4/N)


    # ----- Calculate the power spectral density ------------------------------
    fmin = np.min(frequency)
    fmax = np.max(frequency)
    nu = 0.5 * (fmin + fmax)
    N = float(len(time))

    power_window_sin = (
        LombScargle(time, np.sin(2 * np.pi * nu * time)).power(
            frequency, normalization="psd")/ N * 4.0)
    
    power_window_cos = (
        LombScargle(time, np.cos(2 * np.pi * nu * time)).power(
            frequency, normalization="psd")/ N * 4.0)
    
    power_window = (power_window_sin + power_window_cos)/2.
    
    Tobs = 1.0 / np.sum(np.median(frequency[1:] - frequency[:-1]) * power_window)

    p = (LombScargle(time, flux).power(frequency, normalization="psd") / N * 4.0) * Tobs
    #p = (PLS / N * 4.0) * Tobs

    cycles_per_day_to_microhertz = 10**6./86400.
    freq_muHz = frequency * cycles_per_day_to_microhertz

    psd = p 
    #somtimes have to do p/cycles_per_day_to_microhertz
    return frequency, amplitude, freq_muHz, psd






def plot_psd(freqinmuhz,powerspecdens,minfreq,maxfreq,ylim):

    '''
    diagnostic psd plots

    inputs:

    freqinmuhz: np array, frequency in muHz
    powerspecdens : np array, Power Spectral Density
    minfreq : lower x lim for plot 2 (should be lower bit of envelope)
    maxfreq : upper x lim for plot 2 (should be upper bit of envelope)
    ylim : ylim for panel 2

    '''
    fig, axs=plt.subplots(1,2,figsize=(10,5))

    ax1,ax2=axs
    ax1.plot(freqinmuhz,powerspecdens,c='green',alpha=0.6,lw=1,label="kepler")
    ax1.set_xlabel("Frequency [μHz]")
    ax1.set_ylabel(r"PSD [ppm$^2$ / μHz ]")
    ax1.set_yscale('log')
    ax1.set_xscale('log')
    ax1.set_xlim(10,10000)


    ax2.plot(freqinmuhz,powerspecdens,c='green',alpha=0.6,lw=1,label="kepler")
    ax2.set_xlabel("Frequency [μHz]")
    ax2.set_ylabel(r"PSD [ppm$^2$ / μHz ]")
    ax2.set_yscale('linear')
    ax2.set_xscale('linear')
    ax2.set_xlim(minfreq,maxfreq)
    ax2.set_ylim(0,ylim)

    plt.tight_layout()
    plt.show()

def plot_amps(freqinmuhz,amps,minfreq,maxfreq,ylim):
    fig, axs=plt.subplots(1,2,figsize=(10,5))

    ax1,ax2=axs
    ax1.plot(freqinmuhz,amps,c='green',alpha=0.6,lw=1,label="kepler")
    ax1.set_xlabel("Frequency [μHz]")
    ax1.set_ylabel(r"Amplitude")
    ax1.set_yscale('log')
    ax1.set_xscale('log')


    ax2.plot(freqinmuhz,amps,c='green',alpha=0.6,lw=1,label="kepler")
    ax2.set_xlabel("Frequency [μHz]")
    ax2.set_ylabel(r"Amplitude")
    ax2.set_yscale('linear')
    ax2.set_xscale('linear')
    ax2.set_xlim(minfreq,maxfreq)
    ax2.set_ylim(0,ylim)

    plt.tight_layout()
    plt.show()


def cadence(time,unit='days'):
    '''
    calculate the cadence of data. input is in days
    time: np array
    '''
    if unit == 'days':
        conversion=86400
    else:
        conversion=1
    return (time[2]-time[1])*conversion


def bin(time,flux,bin_width):
    '''
    binyadata
    
    time: np array
    flux: np array
    bin_width: float 

    '''
    bin_width=bin_width/86400
    bins = np.arange(time.min(), time.max() + bin_width, bin_width)
    indices = np.digitize(time, bins)

    num_bins = len(bins) - 1
    binned_time = []
    binned_flux = []


    for i in range(1, len(bins)):
        mask = indices == i
        if np.any(mask):
            binned_time.append(np.mean(time[mask]))
            binned_flux.append(np.mean(flux[mask]))

    return [binned_time, binned_flux]



def remove_outliers(time, flux, sigma=5):
    """
    Removes outliers from a light curve using sigma-clipping.

    Parameters:
    - time: array-like, time values
    - flux: array-like, flux values
    - sigma: float, number of standard deviations to use for clipping

    Returns:
    - time_clean: array, time values with outliers removed
    - flux_clean: array, flux values with outliers removed
    """
    flux = np.array(flux)
    time = np.array(time)

    # Compute median and standard deviation
    median_flux = np.median(flux)
    std_flux = np.std(flux)

    # Identify good points within sigma threshold
    mask = np.abs(flux - median_flux) < sigma * std_flux

    return time[mask], flux[mask]


def normalize_flux_to_ppm(time, flux, baseline_time_threshold=4 + 6.009e4):
    """
    Normalizes flux to parts per million (ppm) using a baseline from pre-transit data.

    Parameters:
    - time: array-like, time values
    - flux: array-like, flux values
    - baseline_time_threshold: float, time threshold to define pre-transit baseline

    Returns:
    - flux_ppm: array, normalized flux in ppm
    """
    time = np.array(time)
    flux = np.array(flux)

    baseline_mask = time < baseline_time_threshold
    baseline = np.median(flux[baseline_mask])

    flux_ppm = 1e6 * (flux / baseline)

    return flux_ppm

def estimate_t0(time, flux):
    """
    Estimate the time of minimum flux (mid-transit) from a light curve.

    Parameters:
    - time: array-like, time values
    - flux: array-like, flux values

    Returns:
    - t0_estimate: float, time corresponding to minimum flux
    """
    time = np.array(time)
    flux = np.array(flux)

    min_index = np.argmin(flux)
    t0_estimate = time[min_index]

    return t0_estimate


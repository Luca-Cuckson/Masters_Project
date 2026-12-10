#%%

import matplotlib.pyplot as plt
import numpy as np
import scraps as scr
import pprint as pp
import h5py as h5
import os
import re
import pandas as pd

import os
import sys

import functions.looping_funcs as lf
import functions.fitting as fg
import functions.hanger_resonator_ccw as hrc

from scipy.optimize import curve_fit
from glob import glob

#%% ======================================================================================================= 
# LOAD IN DATA
# ======================================================================================================= 

sweepcsv_init = pd.read_csv("D:/LucaC_L4_Project/11-11-26_Data/Initial_Powers/LT402#4_2026_09_12.csv")
sweeph5_init = "D:/LucaC_L4_Project/11-11-26_Data/Initial_Powers/sweep_20261111_094457.h5"
sweepcsv_plus3 = pd.read_csv(r"D:\LucaC_L4_Project\11-11-26_Data\Plus3db\LT402#4_2026_09_12.csv")
sweeph5_plus3 = "D:/LucaC_L4_Project/11-11-26_Data/Plus3db/sweep_20261111_150929.h5"
sweepcsv_minus3 = pd.read_csv(r"D:\LucaC_L4_Project\11-11-26_Data\Minus3dB\LT402#4_2026_09_12.csv")
sweeph5_minus3 = r"D:\LucaC_L4_Project\11-11-26_Data\Minus3dB\sweep_20261111_162737.h5"

resTemp = 0.02  #-- Resonator operating temperature in K

def load_resonators_from_sweep(h5_path: str) -> list:
    """Legacy - Loads resonators from a widesweep H5 file and loads each into a scraps
    resonator object.

    Parameters
    ----------
    h5_path : str
        Filepath of the widesweep h5 file.

    Returns
    -------
    list of scr.Resonator
        List of loaded Resonator objects.

    Raises
    ------
    FileNotFoundError
        Raised when the HDF5 file does not exist at the given filepath.
    KeyError
        Raised when the expected keys within the HDF5 file do not exist, suggesting incorrect data format.
    """
    if not os.path.exists(h5_path):
        raise FileNotFoundError(f"HDF5 file not found: {h5_path}")

    with h5.File(h5_path, 'r') as f:
        if 'Resonators' not in f:
            raise KeyError("HDF5 file does not contain required 'Resonators' dataset")
        
        data = f['Resonators']
        resonators = []
        
        for (resname, r) in data.items():
            if not 'IQ Data' in r:
                print("Skipped resonator due to missing IQ Data")
                continue

            if not 'Frequencies sampled' in r:
                print("Skipped resonator due to missing Frequencies sampled")
                continue

            IQ = r['IQ Data'][:]
            freq = r['Frequencies sampled'][:]

            #print(IQ) # was checking shape of IQ (it is ...+...j complex number)
            #print(resname) # Was looking at initial order - Done by first digit of res..., then ordered at end of this function

            resonators.append(
                scr.makeResFromData({
                'name': resname,
                'temp': 0,
                'pwr': 0,
                'freq': freq,
                'I': np.real(IQ),
                'Q': np.imag(IQ)}))
            
    # Sort resonators by name using natural sort (so 'Res10' comes after 'Res2')
    resonators.sort(key=lambda s: [int(text) if text.isdigit() else text.lower() for text in re.split(r'(\d+)', s.name)])

    return resonators

def addPower(Resonator_list, sweep):  #-- Create new resonator objectd with correct power and temperature
    #-- Done this way due to difficulty of correctly matching powers to resIDs 
    #-- given resonator ordering in sweep h5 file
    #-- Checks later indicate precisely zero shift in resonator IQ positions

    powers = sweep['Powers (dB)']

    resonators = []

    for i in range(len(Resonator_list)):

        #print(Resonator_list[i].freq[0])
        resname = Resonator_list[i].name
        freq = Resonator_list[i].freq

        resonators.append(
            scr.makeResFromData({
            'name': resname,
            'temp': resTemp,
            'pwr': powers[i],
            'freq': freq,
            'I': Resonator_list[i].I,
            'Q': Resonator_list[i].Q}))

    return resonators



ResObjs_i = load_resonators_from_sweep(sweeph5_init)
resObjs_i = addPower(ResObjs_i, sweepcsv_init)
ResObjs_p3 = load_resonators_from_sweep(sweeph5_plus3)
resObjs_p3 = addPower(ResObjs_p3, sweepcsv_plus3)
ResObjs_m3 = load_resonators_from_sweep(sweeph5_minus3)
resObjs_m3 = addPower(ResObjs_m3, sweepcsv_minus3)


#%% =======================================================================================================
# FIT RESONATORS
# ======================================================================================================= 

res_offset = 15  # Offset to pick 1st resonator read off
res_count = 10  # Number of resonators to check

# Obtain fits for resonator objects
fitresObjs_i = []
fitresObjs_p3 = []
fitresObjs_m3 = []


for j in range(res_count):  # Using group github code counter-clockwise versions of fitting parameters (since our loops are opposite sweep direction)
    i = j + res_offset
    resObjs_i[i].load_params(hrc.hanger_ccw_params)
    resObjs_i[i].do_lmfit(hrc.hanger_ccw_fit)

    resObjs_p3[i].load_params(hrc.hanger_ccw_params)
    resObjs_p3[i].do_lmfit(hrc.hanger_ccw_fit)

    resObjs_m3[i].load_params(hrc.hanger_ccw_params)
    resObjs_m3[i].do_lmfit(hrc.hanger_ccw_fit)

    fitresObjs_i.append(resObjs_i[i])
    fitresObjs_p3.append(resObjs_p3[i])
    fitresObjs_m3.append(resObjs_m3[i])

# Combine resonator lists into one master list for plotting
resList = fitresObjs_i + fitresObjs_p3 + fitresObjs_m3  # Note to self: do not append, end up with None types

#%% ======================================================================================================= 
# VISUAL CHECKING
# ======================================================================================================= 

# Create a little list of resonator objects for same resonator at different powers
res_choice = 8
sameRes_diffPwr = [fitresObjs_i[res_choice], fitresObjs_p3[res_choice], fitresObjs_m3[res_choice]]
print(sameRes_diffPwr[0].name, sameRes_diffPwr[1].name, sameRes_diffPwr[2].name)

fig = scr.plotResListData(
    [fitresObjs_i[res_choice]],
    plot_types=['Phase'],
    plot_fits = [False]
)

figA = scr.plotResListData(sameRes_diffPwr,
                            plot_types=['IQ', #Real vs Imaginary part of S21
                                        'rIQ', #residual of fits in IQ plane
                                        'LogMag', #Magnitude of S21 vs frequency
                                        'uPhase'], #Phase of S21 vs frequency
                            color_by = 'pwrs',
                            fig_size=4,
                            num_cols = 2,
                            force_square = True,
                            plot_fits = [True]*4) #<-- need to specify a boolean for each plot type

plt.show()

""" Can't do this until after made a resonator sweep! They don't call this function until later
scr.plotResSweepParamsVsPwr(sameRes_diffPwr)

plt.show()
"""
#%% ======================================================================================================= 
# USE RESONATOR SWEEP OBJECTS
# =========================================================================================================

# create resonator sweep object to allow for comparison of powers
resSweep = scr.ResonatorSweep(sameRes_diffPwr, index='block')
print(resSweep.keys())

print('\nf0\n',resSweep['f0'].head())   # See table of resonant frequency against power
print('\nredchi\n',resSweep['redchi'].head())  # See table of reduced chi-squared against power


# Get a plot of different parameters against power
figS = scr.plotResSweepParamsVsX(resSweep,
                                   plot_keys=['gain0', 'f0', 'qi', 'qc', 'df', 'redchi'],
                                   num_cols = 3,
                                   xvals='power')





#%% ********************************************************************************************************
# NOW LOOK AT S_21 GRADIENT
# **********************************************************************************************************

#%% ======================================================================================================= 
# SEND RESONATORS TO ORIGIN
# =========================================================================================================

"""I might need to look back and double check quality of movement to origin.
   Errors in new positions/rotations likely due to poor fitting to bifurcated
   or non-circular IQ loops when overdriving"""
def sendToOrigin(Resonator_list, sweep): #-- Use fit centres & rotations from csv file to send to origin

    thetas = sweep['Rotation (degrees)'] * np.pi / 180 
    I_centres = sweep['I Centre']
    Q_centres = sweep['Q Centre']

    resonators = []

    for i in range(len(Resonator_list)):

        #-- Keep these resonator object parameters unchanged 
        resname = Resonator_list[i].name
        freq = Resonator_list[i].freq
        power = Resonator_list[i].pwr

        #-- Shift centres!
        I_centred = Resonator_list[i].I - I_centres[i]
        Q_centred = Resonator_list[i].Q - Q_centres[i]

        #-- Use rotation matrix to send IQ points home
        #-- -theta used as want to set rotation to zero point (i.e. -Q axis)
        I_new = I_centred*np.cos(-thetas[i]) - Q_centred*np.sin(-thetas[i])
        Q_new = I_centred*np.sin(-thetas[i]) + Q_centred*np.cos(-thetas[i])

        resonators.append(
            scr.makeResFromData({
            'name': resname,
            'temp': resTemp,
            'pwr': power,
            'freq': freq,
            'I': I_new,
            'Q': Q_new}))

    return resonators

originResObjs_i = sendToOrigin(resObjs_i, sweepcsv_init)
originResObjs_p3 = sendToOrigin(resObjs_p3, sweepcsv_plus3)
originResObjs_m3 = sendToOrigin(resObjs_m3, sweepcsv_minus3)

#%% ======================================================================================================= 
# CHECK RESONATORS AT ORIGIN AND ROTATED
# =========================================================================================================

checkRange = 10  #-- How many plots checking before satisfied something's going right
checkOffset = 15 #-- Ignore first cluster of switched-off resonators (Power = -200dB)
"""
for i in range(checkOffset, checkOffset + checkRange):
    I, Q = originResObjs[i].I, originResObjs[i].Q
    plt.figure()
    plt.plot(I, Q)
    plt.axvline(0, color='k')
    plt.axhline(0, color='k')

plt.show()
"""

#%% ======================================================================================================= 
# S_21 GRADIENT
# =========================================================================================================

grad_checkRange = 9
grad_checkOffset = 20

def getS21Vals(originResObjs): 
    #-- Obtain |S_21| for each resonator myself 
    #-- (since scraps won't fit around origin)
    S21_Mags = [] 
    for res in originResObjs: #-- Output nested list of S_21 magnitudes across resonators
        Is, Qs = res.I, res.Q
        MagS_21 = np.sqrt(Is ** 2 + Qs ** 2)
        S21_Mags.append(MagS_21)

    #-- Now obtain gradient of |S_21| for each resonator
    S21_grads = [] 
    midFreqs = []   #-- Want nested list of frequency sample midpoints
    for i in range(0, len(originResObjs)):
        #-- Get frequency between original |S_21| points
        frequency = originResObjs[i].freq
        mid_freq = .5 * (frequency[1:] + frequency[:-1])
        midFreqs.append(mid_freq)

        #-- Get difference between neighbouring |S_21| values
        S21s = S21_Mags[i]
        grads = S21s[1:] - S21s[:-1]
        S21_grads.append(grads)

    return S21_Mags, S21_grads, midFreqs

S21Mag_i, S21Grad_i, midFreq_i = getS21Vals(originResObjs_i)
S21Mag_p3, S21Grad_p3, midFreq_p3 = getS21Vals(originResObjs_p3)
S21Mag_m3, S21Grad_m3, midFreq_m3 = getS21Vals(originResObjs_m3)



#-- Visual checks of all 3 bits together
for i in range(grad_checkOffset, grad_checkOffset + grad_checkRange):
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3)

    ax1.set_box_aspect(1)
    ax1.plot(originResObjs_i[i].I, originResObjs_i[i].Q, label='+0dB')
    ax1.plot(originResObjs_p3[i].I, originResObjs_p3[i].Q, label='+3dB')
    ax1.plot(originResObjs_m3[i].I, originResObjs_m3[i].Q, label='-3dB')
    ax1.axvline(0, color='k')
    ax1.axhline(0, color='k')
    #ax1.legend()

    ax2.set_box_aspect(1)
    ax2.plot(originResObjs_i[i].freq, S21Mag_i[i], label='+0dB')
    ax2.plot(originResObjs_p3[i].freq, S21Mag_p3[i], label='+3dB')
    ax2.plot(originResObjs_m3[i].freq, S21Mag_m3[i], label='-3dB')
    #ax2.legend()

    ax3.set_box_aspect(1)
    ax3.plot(midFreq_i[i], S21Grad_i[i], label='+0dB', alpha=0.4)
    ax3.plot(midFreq_p3[i], S21Grad_p3[i], label='+3dB', alpha=0.4)
    ax3.plot(midFreq_m3[i], S21Grad_m3[i], label='-3dB', alpha=0.4)
    #ax3.legend()

    plt.show()
    print('Above plot for', originResObjs_i[i].name, '(Check:', originResObjs_p3[i].name, originResObjs_m3[i].name, ')')

#%% ======================================================================================================= 
# BINNED S_21 GRADIENT
# =========================================================================================================

def binmean(array, width):  #-- For now - function created for Advanced Lab data analysis
    floor = len(array) // width
    multiple = floor * width
    binned = array[:multiple].reshape(-1, width).mean(axis=1)
    if multiple < len(array):
        binned = np.append(binned, np.mean(array[multiple:]))
    return binned

binwidth = 10  #-- Set how many neighbouring data points to bin

def binS21(originResObjs, S21_Mags):
    binned_S21mags = []
    binned_freqs = []
    for i in range(len(originResObjs)):
        binned_S21mags.append(binmean(S21_Mags[i], binwidth))
        binned_freqs.append(binmean(originResObjs[i].freq, binwidth))

    binned_S21grads = []
    mid_binFreqs = []
    for i in range(0, len(originResObjs)):
        #-- Get binned frequencies
        frequency = binned_freqs[i]
        mid_binFreq = .5 * (frequency[1:] + frequency[:-1])
        mid_binFreqs.append(mid_binFreq)

        #-- Get difference between neighbouring binned |S_21| values
        binned_S21s = binned_S21mags[i]
        binned_grads = binned_S21s[1:] - binned_S21s[:-1]
        binned_S21grads.append(binned_grads)

    return binned_S21mags, binned_freqs, binned_S21grads, mid_binFreqs

binned_S21mags_i, binned_freqs_i, binned_S21grads_i, mid_binFreqs_i = binS21(originResObjs_i, S21Mag_i)
binned_S21mags_p3, binned_freqs_p3, binned_S21grads_p3, mid_binFreqs_p3 = binS21(originResObjs_p3, S21Mag_p3)
binned_S21mags_m3, binned_freqs_m3, binned_S21grads_m3, mid_binFreqs_m3 = binS21(originResObjs_m3, S21Mag_m3)

for i in range(grad_checkOffset, grad_checkOffset + grad_checkRange):
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3)

    ax1.set_box_aspect(1)
    ax1.plot(originResObjs_i[i].I, originResObjs_i[i].Q, label='+0dB')
    ax1.plot(originResObjs_p3[i].I, originResObjs_p3[i].Q, label='+3dB')
    ax1.plot(originResObjs_m3[i].I, originResObjs_m3[i].Q, label='-3dB')
    ax1.axvline(0, color='k')
    ax1.axhline(0, color='k')
    #ax1.legend()

    ax2.set_box_aspect(1)
    ax2.plot(binned_freqs_i[i], binned_S21mags_i[i], label='+0dB')
    ax2.plot(binned_freqs_p3[i], binned_S21mags_p3[i], label='+3dB')
    ax2.plot(binned_freqs_m3[i], binned_S21mags_m3[i], label='-3dB')
    #ax2.legend()

    ax3.set_box_aspect(1)
    ax3.plot(mid_binFreqs_i[i], np.abs(binned_S21grads_i[i]), label='+0dB', alpha=0.4)
    ax3.plot(mid_binFreqs_p3[i], np.abs(binned_S21grads_p3[i]), label='+3dB', alpha=0.4)
    ax3.plot(mid_binFreqs_m3[i], np.abs(binned_S21grads_m3[i]), label='-3dB', alpha=0.4)
    #ax3.legend()

    plt.show()
    print('Above plot for', originResObjs_i[i].name, '(Check:', originResObjs_p3[i].name, originResObjs_m3[i].name, ')')


#%% ********************************************************************************************************
# NOW LOOK AT ENERGY RESOLUTION
# **********************************************************************************************************

def load_photon_h5(fileglob: str) -> tuple[np.ndarray, np.ndarray]:
    '''
    Load photon counts from a set of HDF5 files matching the given glob pattern.

    Parameters
    ----------
    fileglob : str
        A glob pattern to match HDF5 files containing photon count data.

    Returns
    -------
    resonator_ids : np.ndarray
        An array of resonator IDs corresponding to the photon counts.
    arrival_samples : np.ndarray
        An array of arrival sample times corresponding to the photon counts.
    '''
    files = sorted(glob(fileglob))  # Assume lexicographical order (000, 001, 002, ...)
    rids = []
    arrivals = []
    baselines = []
    peaks = []

    for filename in files:
        with h5.File(filename, "r") as f:
            print(f"Loading {filename}...")

            spf = f["metadata"].attrs["samples_per_frame"]
            data = f["plist"][:]

            # Casting to int16 and intt32 to minimise memory usage
            # 16-bit ID 0-> 65535
            # 32-bit arrival time 0-> 4,294,967,295 (> 1 hour)
            res_ids = data["res_id"].astype(np.int16)
            arrival_sample = ((spf * data["frame_id"]) + data["peak_offset"]).astype(np.int32)
            
            rids.append(res_ids)
            arrivals.append(arrival_sample)
            baselines.append(data["base_val"])
            peaks.append(data["peak_val"])

    return np.concatenate(rids), np.concatenate(arrivals), np.concatenate(baselines), np.concatenate(peaks)

def gaussian(x, amplitude, mean, stddev):
    return amplitude * np.exp(-0.5 * ((x - mean) / stddev) ** 2)

data_dir_i = r"D:\LucaC_L4_Project\11-11-26_Data\Initial_Powers"
resonator_ids_i, arrival_times_i, baselines_i, peaks_i = load_photon_h5(f"{data_dir_i}/520nm/*_520nm_*.h5")

data_dir_p3 = r"D:\LucaC_L4_Project\11-11-26_Data\Plus3db"
resonator_ids_p3, arrival_times_p3, baselines_p3, peaks_p3 = load_photon_h5(f"{data_dir_p3}/520nm/*_520_*.h5")

#%% ======================================================================================================= 
# FIND PHOTON PEAKS
# =========================================================================================================

photon_checkRange = 10
photon_checkOffset = 20

def getEnergyRes(peaks, resonator_ids):
    for resonator_id in range(photon_checkOffset, photon_checkOffset + photon_checkRange):
#    for resonator_id in [1023]:  # Example: only process resonator ID 100

        ps = peaks[resonator_ids == resonator_id]
        ps = np.abs(np.rad2deg(ps))

        print(f"Resonator ID: {resonator_id}, Number of peaks: {len(ps)}")

        if len(ps) < 10:  # Not enough data to fit a Gaussian
            print(f"Resonator ID: {resonator_id}, Not enough data for fitting.")
            mean, stddev, fwhm, energy_res = np.nan, np.nan, np.nan, np.nan
        else:
            counts, bin_edges = np.histogram(ps, bins=200)
            bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

            try:
                popt, _ = curve_fit(
                    gaussian,
                    bin_centers,
                    counts,
                    p0=[counts.max(), bin_centers[np.argmax(counts)], np.std(ps)],
                )
                amplitude, mean, stddev = popt
                fwhm = 2.355 * stddev
                #print(
                #    f"Gaussian mean: {mean:.3f}, stddev: {stddev:.3f}, "     # COmmented out to save time
                #    f"FWHM: {fwhm:.3f}, "
                #)
                energy_res = mean / fwhm
                #print(
                #    f"Energy resolution: {energy_res:.3f}"    # Commented out to save time 
                #)
                plt.plot(bin_centers, gaussian(bin_centers, *popt), color="red", linewidth=2, label="Gaussian fit")
                plt.legend()
            except (RuntimeError, ValueError) as exc:
                print(f"Resonator ID: {resonator_id}, Gaussian fit failed: {exc}")
                mean, stddev, fwhm, energy_res, amplitude = np.nan, np.nan, np.nan, np.nan, np.nan

        print(f'Energy resolution = {energy_res}')

        plot = 'N'
        # skip plot?
        if plot == 'Y':
            #xs = np.linspace(0, 140, 400)
            #ys = gaussian(xs, amplitude, mean, stddev)
            #plt.plot(xs, ys)
            plt.hist(ps, bins=200)
            plt.xlim((10, 80))
            plt.xlabel("Peak value (degrees)")
            plt.ylabel("Counts")
            plt.title(f"Histogram of Peak Values for Resonator ID {resonator_id}")
            plt.show()

print('Initial powers')
getEnergyRes(peaks_i, resonator_ids_i)
print('Plus 3dB')
getEnergyRes(peaks_p3, resonator_ids_p3)
# %%

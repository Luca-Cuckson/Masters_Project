#%%
import h5py as h5 
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import scraps as scr
import os
import re


#%% ======================================================================================================= 
# LOAD IN DATA
# =========================================================================================================

#sweep_csv = pd.read_csv(r"D:\LucaC_L4_Project\11-11-26_Data\Plus3db\LT402#4_2026_09_12.csv")
#sweep_h5 = r"D:\LucaC_L4_Project\11-11-26_Data\Plus3db\sweep_20261111_150929.h5"
sweepcsv_init = pd.read_csv("D:/LucaC_L4_Project/11-11-26_Data/Initial_Powers/LT402#4_2026_09_12.csv")
sweeph5_init = "D:/LucaC_L4_Project/11-11-26_Data/Initial_Powers/sweep_20261111_094457.h5"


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

resObjs = load_resonators_from_sweep(sweeph5_init)

#%% ======================================================================================================= 
# S_21 GRADIENT
# =========================================================================================================

grad_checkRange = 8
grad_checkOffset = 15

#-- Obtain |S_21| for each resonator myself (since scraps won't fit around origin)
S21_Mags = [] 
for res in resObjs: #-- Output nested list of S_21 magnitudes across resonators
    Is, Qs = res.I, res.Q
    MagS_21 = np.sqrt(Is ** 2 + Qs ** 2)
    S21_Mags.append(MagS_21)

"""
#-- Visual checks
for i in range(grad_checkOffset, grad_checkOffset + grad_checkRange):
    freq, mag = originResObjs[i].freq, S21_Mags[i]
    plt.figure()
    plt.plot(freq, mag)
"""


#-- Obtain gradient of |S_21| for each resonator
S21_grads = []
midFreqs = []   #-- Want nested list of frequency sample midpoints
for i in range(0, len(resObjs)):
    #-- Get frequency between original |S_21| points
    frequency = resObjs[i].freq
    mid_freq = .5 * (frequency[1:] + frequency[:-1])
    midFreqs.append(mid_freq)

    #-- Get difference between neighbouring |S_21| values
    S21s = S21_Mags[i]
    grads = S21s[1:] - S21s[:-1]
    S21_grads.append(grads)

    """ Good news! Was getting 0 for my difference, so calculated correctly.
    #-- Run for now as check to see that quick grad calculation is correct
    check_gradding = []
    for i in range(1, len(S21s)):
        gradi = S21s[i] - S21s[i-1]
        check = gradi - grads[i-1]
        check_gradding.append(check)

    if np.max(check_gradding) > 0:
        print(np.max(check_gradding))
    """
    
"""
#-- Visual checks
for i in range(grad_checkOffset, grad_checkOffset + grad_checkRange):
    freq, grad = midFreqs[i], S21_grads[i]
    plt.figure()
    plt.plot(freq, grad)
"""



#-- Visual checks of all 3 bits together
for i in range(grad_checkOffset, grad_checkOffset + grad_checkRange):
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3)

    ax1.set_box_aspect(1)
    ax1.plot(resObjs[i].I, resObjs[i].Q)
    ax1.axvline(0, color='k')
    ax1.axhline(0, color='k')

    ax2.set_box_aspect(1)
    ax2.plot(resObjs[i].freq, S21_Mags[i])

    ax3.set_box_aspect(1)
    ax3.plot(midFreqs[i], S21_grads[i])

    plt.show()
    print('Above resonator is', resObjs[i].name)

 #%% ======================================================================================================= 
# BINNED S_21 GRADIENT
# =========================================================================================================
#-- Obtaining noise-dominated S_21 gradients from which can't get much info
#-- Instead try binning initial S_21 to see if smoother gradient obtained,
#-- but am cautious of suppressing any relevant structure

def binmean(array, width):  #-- For now - function created for Advanced Lab data analysis
    floor = len(array) // width
    multiple = floor * width
    binned = array[:multiple].reshape(-1, width).mean(axis=1)
    if multiple < len(array):
        binned = np.append(binned, np.mean(array[multiple:]))
    return binned

binwidth = 10  #-- Set how many neighbouring data points to bin

binned_S21mags = []
binned_freqs = []
for i in range(len(resObjs)):
    binned_S21mags.append(binmean(S21_Mags[i], binwidth))
    binned_freqs.append(binmean(resObjs[i].freq, binwidth))

binned_S21grads = []
mid_binFreqs = []
for i in range(0, len(resObjs)):
    #-- Get binned frequencies
    frequency = binned_freqs[i]
    mid_binFreq = .5 * (frequency[1:] + frequency[:-1])
    mid_binFreqs.append(mid_binFreq)

    #-- Get difference between neighbouring binned |S_21| values
    binned_S21s = binned_S21mags[i]
    binned_grads = binned_S21s[1:] - binned_S21s[:-1]
    binned_S21grads.append(binned_grads)


#-- Visual checks of all 3 bits together
for i in range(grad_checkOffset, grad_checkOffset + grad_checkRange):
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3)

    ax1.set_box_aspect(1)
    ax1.plot(resObjs[i].I, resObjs[i].Q)
    ax1.axvline(0, color='k')
    ax1.axhline(0, color='k')

    ax2.set_box_aspect(1)
    ax2.plot(binned_freqs[i], binned_S21mags[i])

    ax3.set_box_aspect(1)
    ax3.plot(mid_binFreqs[i], np.abs(binned_S21grads[i]))

    plt.show()
    print('Above resonator is', resObjs[i].name)
# %%

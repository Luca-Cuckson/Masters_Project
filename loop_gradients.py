#%%
import h5py as h5 
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import scraps as scr
import os
import re

import functions.hanger_resonator_ccw as hrc

#%% ======================================================================================================= 
# LOAD IN DATA
# =========================================================================================================

#sweep_csv = pd.read_csv(r"D:\LucaC_L4_Project\11-11-26_Data\Plus3db\LT402#4_2026_09_12.csv")
#sweep_h5 = r"D:\LucaC_L4_Project\11-11-26_Data\Plus3db\sweep_20261111_150929.h5"
sweepcsv_init = pd.read_csv("D:/LucaC_L4_Project/11-11-26_Data/Initial_Powers/LT402#4_2026_09_12.csv")
sweeph5_init = "D:/LucaC_L4_Project/11-11-26_Data/Initial_Powers/sweep_20261111_094457.h5"
sweepcsv_plus3 = pd.read_csv(r"D:\LucaC_L4_Project\11-11-26_Data\Plus3db\LT402#4_2026_09_12.csv")
sweeph5_plus3 = "D:/LucaC_L4_Project/11-11-26_Data/Plus3db/sweep_20261111_150929.h5"
sweepcsv_minus3 = pd.read_csv(r"D:\LucaC_L4_Project\11-11-26_Data\Minus3dB\LT402#4_2026_09_12.csv")
sweeph5_minus3 = r"D:\LucaC_L4_Project\11-11-26_Data\Minus3dB\sweep_20261111_162737.h5"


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

resObjs_m3 = load_resonators_from_sweep(sweeph5_minus3)
resObjs_i = load_resonators_from_sweep(sweeph5_init)
resObjs_p3 = load_resonators_from_sweep(sweeph5_plus3)

#%% ======================================================================================================= 
# S_21 GRADIENT
# =========================================================================================================

grad_checkRange = 6
grad_checkOffset = 15

#-- Obtain |S_21| for each resonator myself (since scraps won't fit around origin)
S21_Mags_m3 = [] 
for res in resObjs_m3: #-- Output nested list of S_21 magnitudes across resonators
    Is, Qs = res.I, res.Q
    MagS_21 = np.sqrt(Is ** 2 + Qs ** 2)
    S21_Mags_m3.append(MagS_21)

S21_Mags_p3 = [] 
for res in resObjs_p3: #-- Output nested list of S_21 magnitudes across resonators
    Is, Qs = res.I, res.Q
    MagS_21 = np.sqrt(Is ** 2 + Qs ** 2)
    S21_Mags_p3.append(MagS_21)

S21_Mags_i = [] 
for res in resObjs_i: #-- Output nested list of S_21 magnitudes across resonators
    Is, Qs = res.I, res.Q
    MagS_21 = np.sqrt(Is ** 2 + Qs ** 2)
    S21_Mags_i.append(MagS_21)

""" Requires binning to get clear results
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
"""

#%% ======================================================================================================= 
# SATISTICAL PROPERTIES OF NOISE
# =========================================================================================================
#-- Look at the statistical properties of random noise in S21 to see
#-- if binning data is necessary, or causes unecessary information loss

noise_checkRange = 1
noise_checkOffset = 20

leftWidth = 100
rightWidth = leftWidth


for i in range(noise_checkOffset, noise_checkOffset + noise_checkRange):
    S21 = S21_Mags_i[i]
    freqs = resObjs_i[i].freq

    leftBase, leftFreq = S21[0:leftWidth], freqs[0:leftWidth]
    rightBase, rightFreq = S21[-rightWidth:], freqs[-rightWidth:]

    plt.figure()
    plt.plot(freqs, S21)
    plt.plot(leftFreq, leftBase, color='r')
    plt.plot(rightFreq, rightBase, color='r')

    plt.show()

    leftSTD, rightSTD = np.std(leftBase), np.std(rightBase)
    print('Left noise std', leftSTD)
    print('Right noise std', rightSTD)

    fig, (ax1, ax2) = plt.subplots(1, 2, sharey=True)
    ax1.plot(leftFreq, leftBase)
    ax1.axhline(np.mean(leftBase), color='k')
    ax1.axhline(np.mean(leftBase) + leftSTD, color='r')
    ax1.axhline(np.mean(leftBase) - leftSTD, color='r')

    ax2.plot(rightFreq, rightBase)
    ax2.axhline(np.mean(rightBase), color='k')
    ax2.axhline(np.mean(rightBase) + rightSTD, color='r')
    ax2.axhline(np.mean(rightBase) - rightSTD, color='r')



""" Old method trying to use linewidth - realised very inconsistent between resonators
left_oomph, right_oomph = 8, 13
for i in range(noise_checkOffset, noise_checkOffset + noise_checkRange):
    S21 = S21_Mags_i[i]
    freqs = resObjs_i[i].freq

    leftBase, leftFreq = S21[0:leftWidth], freqs[0:leftWidth]
    rightBase, rightFreq = S21[-rightWidth:], freqs[-rightWidth:]

    base = np.concatenate((leftBase, rightBase))
    baseMean = np.average(base)

    belowHalf = np.where(S21 < baseMean / 2)
    FWHM_LFreq, FWHM_RFreq = np.min(belowHalf), np.max(belowHalf)
    FWHM = FWHM_RFreq - FWHM_LFreq
    sigma = FWHM / 2.355
    FWHM_centre = (FWHM_RFreq + FWHM_LFreq) / 2

    print(resObjs_i[i].name)

    plt.figure()
    plt.plot(freqs, S21)
    plt.plot(leftFreq, leftBase, color='g')
    plt.plot(rightFreq, rightBase, color='g')
    plt.axhline(baseMean, color='g')
    plt.axhline(baseMean / 2, color='r')
    plt.axvline(freqs[FWHM_LFreq], color='r')
    plt.axvline(freqs[int(FWHM_centre - left_oomph * sigma)], color='#ffa500')
    plt.axvline(freqs[FWHM_RFreq], color='r')
    plt.axvline(freqs[int(FWHM_centre + right_oomph * sigma)], color='#ffa500')



    plt.figure()
    plt.plot(freqs[FWHM_LFreq - 10 : FWHM_RFreq + 10], S21[FWHM_LFreq - 10 : FWHM_RFreq + 10])
    plt.axhline(baseMean / 2, color='r')
    plt.axvline(freqs[FWHM_LFreq], color='r')
    plt.axvline(freqs[FWHM_RFreq], color='r')

    plt.show()

    leftSTD = np.std(S21[:int(FWHM_centre - left_oomph * sigma)])
    rightSTD = np.std(S21[int(FWHM_centre + right_oomph * sigma):])

    print('Left noise std', leftSTD)
    print('Right noise std', rightSTD)
"""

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

binwidth = 1  #-- Set how many neighbouring data points to bin


#-- Find the binned magnitudes and frequencies
binned_S21mags_m3 = []
binned_freqs_m3 = []
for i in range(len(resObjs_m3)):
    binned_S21mags_m3.append(binmean(S21_Mags_m3[i], binwidth))
    binned_freqs_m3.append(binmean(resObjs_m3[i].freq, binwidth))

binned_S21mags_i = []
binned_freqs_i = []
for i in range(len(resObjs_i)):
    binned_S21mags_i.append(binmean(S21_Mags_i[i], binwidth))
    binned_freqs_i.append(binmean(resObjs_i[i].freq, binwidth))

binned_S21mags_p3 = []
binned_freqs_p3 = []
for i in range(len(resObjs_p3)):
    binned_S21mags_p3.append(binmean(S21_Mags_p3[i], binwidth))
    binned_freqs_p3.append(binmean(resObjs_p3[i].freq, binwidth))


#-- Calculate the gradients (and respective frequency points)
binned_S21grads_m3 = []
mid_binFreqs_m3 = []
for i in range(0, len(resObjs_m3)):
    #-- Get binned frequencies
    frequency = binned_freqs_m3[i]
    mid_binFreq = .5 * (frequency[1:] + frequency[:-1])
    mid_binFreqs_m3.append(mid_binFreq)

    #-- Get difference between neighbouring binned |S_21| values
    binned_S21s = binned_S21mags_m3[i]
    binned_grads = binned_S21s[1:] - binned_S21s[:-1]
    binned_S21grads_m3.append(binned_grads)

binned_S21grads_i = []
mid_binFreqs_i = []
for i in range(0, len(resObjs_i)):
    #-- Get binned frequencies
    frequency = binned_freqs_i[i]
    mid_binFreq = .5 * (frequency[1:] + frequency[:-1])
    mid_binFreqs_i.append(mid_binFreq)

    #-- Get difference between neighbouring binned |S_21| values
    binned_S21s = binned_S21mags_i[i]
    binned_grads = binned_S21s[1:] - binned_S21s[:-1]
    binned_S21grads_i.append(binned_grads)

binned_S21grads_p3 = []
mid_binFreqs_p3 = []
for i in range(0, len(resObjs_p3)):
    #-- Get binned frequencies
    frequency = binned_freqs_p3[i]
    mid_binFreq = .5 * (frequency[1:] + frequency[:-1])
    mid_binFreqs_p3.append(mid_binFreq)

    #-- Get difference between neighbouring binned |S_21| values
    binned_S21s = binned_S21mags_p3[i]
    binned_grads = binned_S21s[1:] - binned_S21s[:-1]
    binned_S21grads_p3.append(binned_grads)


#-- Visual checks of all 3 bits together
for i in range(grad_checkOffset, grad_checkOffset + grad_checkRange):
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3)

    ax1.set_box_aspect(1)
    ax1.plot(resObjs_m3[i].I, resObjs_m3[i].Q)
    ax1.axvline(0, color='k')
    ax1.axhline(0, color='k')

    ax2.set_box_aspect(1)
    ax2.plot(binned_freqs_m3[i], binned_S21mags_m3[i])

    ax3.set_box_aspect(1)
    ax3.plot(mid_binFreqs_m3[i], binned_S21grads_m3[i])

    plt.show()
    print('Above resonator is', resObjs_m3[i].name)

for i in range(grad_checkOffset, grad_checkOffset + grad_checkRange):
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3)

    ax1.set_box_aspect(1)
    ax1.plot(resObjs_i[i].I, resObjs_i[i].Q)
    ax1.axvline(0, color='k')
    ax1.axhline(0, color='k')

    ax2.set_box_aspect(1)
    ax2.plot(binned_freqs_i[i], binned_S21mags_i[i])

    ax3.set_box_aspect(1)
    ax3.plot(mid_binFreqs_i[i], binned_S21grads_i[i])

    plt.show()
    print('Above resonator is', resObjs_i[i].name)


#%% ======================================================================================================= 
# COMPARE GRADIENT PEAK HEIGHTS
# =========================================================================================================

#-- Compare the relative magnitudes of trough & peak to 
#-- try and characterise overdriving
for i in range(grad_checkOffset, grad_checkOffset + grad_checkRange):
    trough_m3, peak_m3 = np.min(binned_S21grads_m3[i]), np.max(binned_S21grads_m3[i])
    ratio_m3 = peak_m3 / np.abs(trough_m3)

    trough_i, peak_i = np.min(binned_S21grads_i[i]), np.max(binned_S21grads_i[i])
    ratio_i = peak_i / np.abs(trough_i)

    trough_p3, peak_p3 = np.min(binned_S21grads_p3[i]), np.max(binned_S21grads_p3[i])
    ratio_p3 = peak_p3 / np.abs(trough_p3)

    #print(resObjs_i[i].name, 'Trough =', trough_i, 'Peak =', peak_i, 'Ratio =', ratio_i)
    print(resObjs_i[i].name)
    print('Minus 3dB ratio:', ratio_m3)
    print('Initial power ratio:', ratio_i)
    print('Plus 3dB ratio:', ratio_p3)

    #-- Plot the IQ loops above gradients to see overdriving
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3)
    ax1.set_box_aspect(1)
    ax1.plot(resObjs_m3[i].I, resObjs_m3[i].Q)
    ax1.set_aspect(1.0/ax1.get_data_ratio(), adjustable='box')
    ax1.set_ylabel('I')
    ax2.set_box_aspect(1)
    ax2.plot(resObjs_i[i].I, resObjs_i[i].Q)
    ax2.set_aspect(1.0/ax2.get_data_ratio(), adjustable='box')
    ax3.set_box_aspect(1)
    ax3.plot(resObjs_p3[i].I, resObjs_p3[i].Q)
    ax3.set_aspect(1.0/ax3.get_data_ratio(), adjustable='box')

    #-- Plot |S21| to visually see if number of bins impacting detail
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3)
    ax1.set_box_aspect(1)
    ax1.plot(binned_freqs_m3[i], binned_S21mags_m3[i])
    ax1.set_aspect(1.0/ax1.get_data_ratio(), adjustable='box')
    ax1.set_ylabel('|S21|')
    ax2.set_box_aspect(1)
    ax2.plot(binned_freqs_i[i], binned_S21mags_i[i])
    ax2.set_aspect(1.0/ax2.get_data_ratio(), adjustable='box')
    ax3.set_box_aspect(1)
    ax3.plot(binned_freqs_p3[i], binned_S21mags_p3[i])
    ax3.set_aspect(1.0/ax3.get_data_ratio(), adjustable='box')

    #-- Visual check to see if obtained results are reasonable
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, sharey=True)

    ax1.plot(mid_binFreqs_m3[i], binned_S21grads_m3[i])
    ax1.axhline(peak_m3, color='r')
    ax1.axhline(trough_m3, color='r')
    ax1.set_ylabel('S21 Gradient')
    ax2.plot(mid_binFreqs_i[i], binned_S21grads_i[i])
    ax2.axhline(peak_i, color='r')
    ax2.axhline(trough_i, color='r')
    ax2.set_xlabel('Frequency')
    ax3.plot(mid_binFreqs_p3[i], binned_S21grads_p3[i])
    ax3.axhline(peak_p3, color='r')
    ax3.axhline(trough_p3, color='r')

    plt.show()


#%% ======================================================================================================= 
# BUILD "IDEAL" RESONATOR
# =========================================================================================================

#-- Fit the loop at given power to obtain quality factors and resonant frequency, see what ratio is then
checkNum = 21
resObjs_i[checkNum].load_params(hrc.hanger_ccw_params)
resObjs_i[checkNum].do_lmfit(hrc.hanger_ccw_fit)

""" Verifying outputs, and checking how to return specific parameters
print(resObjs_i[checkNum].lmfit_result['default']['result'].params['f0'].value)
print(resObjs_i[checkNum].lmfit_result['default']['result'].params['df'].value)
print(resObjs_i[checkNum].lmfit_result['default']['result'].params.keys())
print(resObjs_i[checkNum].__dict__.keys())
"""

#-- Model for "ideal" resonator with df term removed
def simpleS21(f0, freq, Q0, Qc):
    return 1 - (Q0 / Qc) / (1 + 2.0 * 1j * Q0 * (freq - f0)/f0)

#-- Recreation of scraps model with df term included
#-- Compare to fit model returned by scraps to verify model obtained correctly
def scrapsS21(f0, freq, Q0, Qi, df):
    return (1/Qi + 2j * ((freq - f0) / (f0 + df))) / (1/Q0 + 2j * ((freq - f0 - df) / (f0 + df)))

#-- Retrieve individual fit parameters to loop
f0 = resObjs_i[checkNum].lmfit_result['default']['result'].params['f0'].value
qc = resObjs_i[checkNum].lmfit_result['default']['result'].params['qc'].value
qi = resObjs_i[checkNum].lmfit_result['default']['result'].params['qi'].value
q0 = 1 / (1 / qc + 1 / qi)
df = resObjs_i[checkNum].lmfit_result['default']['result'].params['df'].value
gain0 = resObjs_i[checkNum].lmfit_result['default']['result'].params['gain0'].value
gain1 = resObjs_i[checkNum].lmfit_result['default']['result'].params['gain1'].value
gain2 = resObjs_i[checkNum].lmfit_result['default']['result'].params['gain2'].value
pgain0 = resObjs_i[checkNum].lmfit_result['default']['result'].params['pgain0'].value
pgain1 = resObjs_i[checkNum].lmfit_result['default']['result'].params['pgain1'].value
pgain2 = resObjs_i[checkNum].lmfit_result['default']['result'].params['pgain2'].value
Ioffset = resObjs_i[checkNum].lmfit_result['default']['result'].params['Ioffset'].value
Qoffset = resObjs_i[checkNum].lmfit_result['default']['result'].params['Qoffset'].value
freqs = resObjs_i[checkNum].freq

#-- Create necessary gain parameters to correct for loop size (same as in scraps module)
fm = freqs[int(np.round((len(freqs) - 1) / 2.0))]
ffm = (freqs - fm) / fm
gain = gain0 + gain1 * ffm + 0.5 * gain2 * ffm ** 2
pgain = np.exp(1j * (pgain0 + pgain1 * ffm + 0.5 * pgain2 * ffm ** 2))


#-- Build "ideal" resonator
resModel = np.conjugate(simpleS21(f0, resObjs_i[checkNum].freq, q0, qc) * gain * pgain + Ioffset - Qoffset)
#-- Build scraps resonator copy
#-- Checking that I'm correct to take conjugate (due to our data sweeping in the opposite direction
#-- to scraps built-in system)
scrapsModel = np.conjugate(scrapsS21(f0, freqs, q0, qi, df) * gain * pgain + Ioffset - Qoffset)
#scrapsModel = scrapsS21(f0, freqs, q0, qi, df) * gain * pgain + Ioffset + Qoffset

print(resObjs_i[checkNum].name)

#-- Visual comparison of raw IQ loop, fit model, and ideal model
plt.figure()
plt.plot(resObjs_i[checkNum].I, resObjs_i[checkNum].Q, label='Data')
plt.plot(resObjs_i[checkNum].resultI, resObjs_i[checkNum].resultQ, label='Fit')
plt.plot(np.real(resModel), np.imag(resModel), label='Model')
plt.plot(np.real(scrapsModel), np.imag(scrapsModel), label='Scraps copy')
plt.axis('square')
plt.legend()

#-- Compare |S_21| of fit and ideal loops
plt.figure()
plt.plot(freqs, np.sqrt(np.real(resModel)**2 + np.imag(resModel)**2), label='Model')
plt.plot(freqs, np.sqrt(resObjs_i[checkNum].resultI**2 + resObjs_i[checkNum].resultQ**2), label='Fit')
plt.legend()

#-- Calculate gradient of model S21
modelMag = np.sqrt(np.real(resModel)**2 + np.imag(resModel)**2)
modelGrad = modelMag[1:] - modelMag[:-1]
modelMidFreq = .5 * (freqs[1:] + freqs[:-1])

#-- Calculate gradient of fit result
fitI = resObjs_i[checkNum].resultI
fitQ = resObjs_i[checkNum].resultQ
fitFreq = resObjs_i[checkNum].freq

fitS21 = np.sqrt(fitI**2 + fitQ**2)
fitS21_grads = fitS21[1:] - fitS21[:-1]
fitMidFreqs = .5 * (fitFreq[1:] + fitFreq[:-1])

#-- Plot gradients
plt.figure()
plt.plot(modelMidFreq, modelGrad, label='Model')
plt.plot(fitMidFreqs, fitS21_grads, label='Fit')
plt.legend()

plt.show()

#%% ======================================================================================================= 
# LOOK AT "IDEAL" RESONATOR GRADIENT
# =========================================================================================================

modelTrough, modelPeak = np.min(modelGrad), np.max(modelGrad)
modelRatio = modelPeak / np.abs(modelTrough)

scrapsMag = np.sqrt(np.real(scrapsModel)**2 + np.imag(scrapsModel)**2)
scrapsGrad = scrapsMag[1:] - scrapsMag[:-1]

scrapsTrough, scrapsPeak = np.min(scrapsGrad), np.max(scrapsGrad)
scrapsRatio = scrapsPeak / np.abs(scrapsTrough)


print('Model of', resObjs_i[checkNum].name, 'Ratio = ', modelRatio)
print('df Model of', resObjs_i[checkNum].name, 'Ratio = ', scrapsRatio)


fig, (ax1, ax2, ax3) = plt.subplots(1, 3)
ax1.set_box_aspect(1)
ax1.plot(np.real(resModel), np.imag(resModel))
ax1.axvline(0, color='k')
ax1.axhline(0, color='k')

ax2.set_box_aspect(1)
ax2.plot(freqs, modelMag)

ax3.set_box_aspect(1)
ax3.plot(modelMidFreq, modelGrad)


plt.show()
# %%

#%%

import h5py as h5 
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import scraps as scr
import os
import re
from scipy.optimize import curve_fit

import functions.hanger_resonator_ccw as hrc
import functions.useful_funcs as ufn
from functions.useful_funcs import gaussian

#%% ======================================================================================================= 
# LOAD IN DATA
# =========================================================================================================

h5sweep0 = r"D:\LucaC_L4_Project\Dec2026-test\sweep-0db.h5"
h5sweepm1 = r"d:\LucaC_L4_Project\Dec2026-test\sweep-m1db.h5"
h5sweepm2 = r"d:\LucaC_L4_Project\Dec2026-test\sweep-m2db.h5"
h5sweepm3 = r"d:\LucaC_L4_Project\Dec2026-test\sweep-m3db.h5"
h5sweepm4 = r"d:\LucaC_L4_Project\Dec2026-test\sweep-m4db.h5"
h5sweepm5 = r"d:\LucaC_L4_Project\Dec2026-test\sweep-m5db.h5"
h5sweepm6 = r"d:\LucaC_L4_Project\Dec2026-test\sweep-m6db.h5"
h5sweepp1 = r"d:\LucaC_L4_Project\Dec2026-test\sweep-p1db.h5"
h5sweepp2 = r"d:\LucaC_L4_Project\Dec2026-test\sweep-p2db.h5"
h5sweepp3 = r"d:\LucaC_L4_Project\Dec2026-test\sweep-p3db.h5"
h5sweepp6 = r"d:\LucaC_L4_Project\Dec2026-test\sweep-p6db.h5"

sweeps = {
     0: h5sweep0,
    -1: h5sweepm1,
    -2: h5sweepm2,
    -3: h5sweepm3,
    -4: h5sweepm4,
    -5: h5sweepm5,
    -6: h5sweepm6,
     1: h5sweepp1,
     2: h5sweepp2,
     3: h5sweepp3,
     6: h5sweepp6
}

#-- Load resonator objects
resObjs = {
    power: ufn.load_resonators_from_sweep(sweep)
    for power, sweep in sweeps.items()
}


#%% ======================================================================================================= 
# CHECK WHICH RESONATORS TO FIT
# =========================================================================================================
#-- Can comment out once have good list of resonators to check
'''
checkRange = 20  #-- Visually check over this range that no double loops (working on single loop analysis for now)
checkStart = 15  #-- The first 15 resonators have power set to -200dB

visCheckRes = resObjs[0]

for i in range(checkStart, checkStart+checkRange):
    I, Q = visCheckRes[i].I, visCheckRes[i].Q
    resName = visCheckRes[i].name

    plt.figure()
    plt.plot(I, Q, label=resName)
    plt.xlabel('I')
    plt.ylabel('Q')
    plt.legend()

    plt.show()

'''
#-- Non-double resonator IDs: 16, 19, 20, 21, 22 (has tiny jump in it), 23, 24, 25, 26, 27, 28, 29, 34, 35

singleRes = np.array((16, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 34, 35)) - 1

#%% ======================================================================================================= 
# FIT RESONATORS
# =========================================================================================================
#-- Fit to obtain values of df with power

#-- Initialise fitted resonator lists
fitResObjs = {
    power: [] 
    for power in sweeps
}

#-- Fit resonators
for power in sweeps:
    for i in singleRes:
        resObjs[power][i].load_params(hrc.hanger_ccw_params)
        resObjs[power][i].do_lmfit(hrc.hanger_ccw_fit)

        fitResObjs[power].append(resObjs[power][i])

#-- Sort fit resonators by relative driving power (low to high)
fitResObjs = dict(sorted(fitResObjs.items()))

#%% ======================================================================================================= 
# VISUAL CHECKING
# ======================================================================================================= 
#-- Can comment out this cell to save time once confident fitting correctly

#visCheck = 0

checkFitRes = fitResObjs[0]  #-- Check for initial powers

#-- Plot IQ loops and fit results for resonators to check single loops and fit obtained correctly
for i in range(len(singleRes)):
    fitRes = checkFitRes[i]

    print('Below resonator:', fitRes.name)
    fig = scr.plotResListData(
        [fitRes],
        plot_types=['IQ'],
        plot_fits = [True],
        show_colorbar=False
        )

    plt.show()


'''Check that fit obtained
for i in range(len(singleRes)):
    for power, fitResList in fitResObjs.items():
        fitRes = fitResList[i]

        print('Below res power:', power)
        fig = scr.plotResListData(
            [fitRes],
            plot_types=['IQ'],
            plot_fits = [True]
            )

        plt.show()
'''

#%% ======================================================================================================= 
# SEE df ACROSS POWERS
# ======================================================================================================= 

#dfCheckRange = 3

#-- Plot df with relative driving power across resonators
#-- (and see redChi to know whether to take datapoints with a pinch of salt)
for i in range(len(singleRes)):
    powers = []
    dfs = []
    redChis = []
    for power, fitResList in fitResObjs.items():
        fitRes = fitResList[i]
        df = fitRes.lmfit_result['default']['result'].params['df'].value
        redChi = fitRes.lmfit_result['default']['result'].redchi

        powers.append(power)
        dfs.append(df)
        redChis.append(redChi)

    fig, (ax1, ax2) = plt.subplots(2,1, sharex=True)

    ax1.plot(powers, dfs, label=fitRes.name)
    #ax1.set_xlabel('Relative Power (dB)')
    ax1.set_ylabel('df')
    ax1.legend()

    ax2.plot(powers, redChis)
    ax2.set_ylabel(r'$\chi_{\nu}$')
    ax2.set_xlabel('Relative Power (dB)')

    plt.show()
        

#%% ======================================================================================================= 
# S_21 GRADIENT
# =========================================================================================================

resNames = []
resIDCreator = fitResObjs[0] #-- Obtain list of resIDs for S21 dictionary from chosen resonators
for i in range(len(resIDCreator)):
    resNames.append(resIDCreator[i].name)

print(resNames)

#-- Initialise S21 lists (using ordered powers)
S21s = {
    power: {
        resID: {
            'S21': [],
            'Freq': [],
            'S21Grad': [],
            'midFreq': []
        }
        for resID in resNames
    }
    for power in fitResObjs
}

#-- Determine S21, S21-gradient and corresponding frequencies across resonators and powers
for power in fitResObjs:
    for i in range(len(singleRes)):
        res = fitResObjs[power][i]
        resName = fitResObjs[power][i].name
        I, Q = res.I, res.Q

        S21Mag = np.sqrt(I**2 + Q**2)
        freq = res.freq

        S21Grad = S21Mag[1:] - S21Mag[:-1]
        midFreq = .5 * (freq[1:] + freq[:-1])

        S21s[power][resName]['S21'] = S21Mag
        S21s[power][resName]['Freq'] = freq
        S21s[power][resName]['S21Grad'] = S21Grad
        S21s[power][resName]['midFreq'] = midFreq

"""
#-- Visually check IQ loops, S21 and S21Grad for 1 resonator across powers
checkRes = 1  #-- Determine which resonator to check
for power in fitResObjs:
    res = fitResObjs[power][checkRes]
    resName = resNames[checkRes]
    S21 = S21s[power][resName]['S21']
    freq = S21s[power][resName]['Freq']
    S21Grad = S21s[power][resName]['S21Grad']
    midFreq = S21s[power][resName]['midFreq']


    fig, (ax1, ax2, ax3) = plt.subplots(1, 3)
    ax1.set_box_aspect(1)
    ax1.plot(res.I, res.Q, label=resName)
    ax1.legend()

    ax2.set_box_aspect(1)
    ax2.plot(freq, S21, label=power)
    ax2.legend()

    ax3.set_box_aspect(1)
    ax3.plot(midFreq, S21Grad)
    ax3.legend()

    plt.show()
"""

leftWidth = 200 #-- How many points from edge of S21 gradient to include for noise calibration
rightWidth = leftWidth

#-- Plot variation in S21Grad peak ratio with power for each resonator
for resName in resNames:
    powers = []
    peakRatios = []
    peakRatioErrs = []
    for power in fitResObjs:
        #-----------------------------------------------------------------------------
        #-- Determine peak/trough ratios
        #-----------------------------------------------------------------------------
        powers.append(power)

        S21Grad = S21s[power][resName]['S21Grad']

        peak, trough = np.max(S21Grad), np.min(S21Grad)
        ratio = peak / np.abs(trough)

        peakRatios.append(ratio)

        #-----------------------------------------------------------------------------
        #-- Determine ratio error
        #-----------------------------------------------------------------------------
        freq = S21s[power][resName]['midFreq']  #-- Retrieve corresponding frequency
        
        leftBase, leftFreq = S21Grad[0:leftWidth], freq[0:leftWidth]  #-- Retrieve S21 gradient baseline and frequency for left tail
        rightBase, rightFreq = S21Grad[-rightWidth:], freq[-rightWidth:]  #-- Same for right

        #-- Determine statistical properties of S21Grad noise
        leftSTD, rightSTD = np.std(leftBase), np.std(rightBase)  #-- Standard deviation

        #-- Determine peak and trough of S21Grad to compare against noise
        peak, trough = np.max(S21Grad), np.min(S21Grad)

        #-- Find percentage ratio of noise to peak/trough size
        noise = np.max(2 * np.array((leftSTD, rightSTD)))
        noiseTroughRatio = np.abs(noise / trough * 100)
        noisePeakRatio = np.abs(noise / peak * 100)

        #-- Find error on peak/trough ratio obtained
        ratio = peak / np.abs(trough)
        troughRatioErr = peak / (np.abs(trough) + noise) - peak / np.abs(trough)
        peakRatioErr = (peak + noise) / np.abs(trough) - peak / np.abs(trough)
        ratioErr = np.sqrt(peakRatioErr ** 2  +  troughRatioErr ** 2)

        peakRatioErrs.append(ratioErr)


    plt.figure()
    plt.errorbar(powers, peakRatios, peakRatioErrs, label=resName)
    plt.xlabel('Relative power (dB)')
    plt.ylabel('S21 Gradient Peak Ratio')
    plt.legend()

    plt.show()



#%% ======================================================================================================= 
# RELATIVE NOISE IMPACT ON S21 GRADIENTS
# ======================================================================================================= 
#-- Start with one resonator for now to test, then generalise to many at different powers

leftWidth = 200 #-- How many points from edge of S21 gradient to include for noise calibration
rightWidth = leftWidth

S21Grad = S21s[-6]['Res16']['S21Grad']
freq = S21s[-6]['Res16']['midFreq']

#for resName in resNames:  #-- Note: be wary on dependence of this method on correct (same) resonator names across datasets
for resName in ['Res16']:
    for power in S21s:
        S21Grad = S21s[power][resName]['S21Grad']  #-- Retrieve S21 gradient
        freq = S21s[power][resName]['midFreq']  #-- Retrieve corresponding frequency

        leftBase, leftFreq = S21Grad[0:leftWidth], freq[0:leftWidth]  #-- Retrieve S21 gradient baseline and frequency for left tail
        rightBase, rightFreq = S21Grad[-rightWidth:], freq[-rightWidth:]  #-- Same for right

        #-- Determine statistical properties of S21Grad noise
        leftSTD, rightSTD = np.std(leftBase), np.std(rightBase)  #-- Standard deviation

        #-- Determine peak and trough of S21Grad to compare against noise
        peak, trough = np.max(S21Grad), np.min(S21Grad)

        #-- Find percentage ratio of noise to peak/trough size
        noise = np.max(2 * np.array((leftSTD, rightSTD)))
        noiseTroughRatio = np.abs(noise / trough * 100)
        noisePeakRatio = np.abs(noise / peak * 100)

        #-- Find error on peak/trough ratio obtained
        ratio = peak / np.abs(trough)
        troughRatioErr = peak / (np.abs(trough) + noise) - peak / np.abs(trough)
        peakRatioErr = (peak + noise) / np.abs(trough) - peak / np.abs(trough)
        ratioErr = np.sqrt(peakRatioErr ** 2  +  troughRatioErr ** 2)

        #-- Print results
        print(resName, ': Power =', power)
        print('Left noise: std =', leftSTD, ', mean =', np.mean(leftBase))
        print('Right noise: std =', rightSTD, ', mean =', np.mean(rightBase))
        print('Peak =', peak, '; Trough =', trough)
        print('Noise-trough relative siz =:', noiseTroughRatio)
        print('Noise-peak relative size =', noisePeakRatio)
        print('Peak/trough error =', ratioErr)

        #-----------------------------------------------------------------------------
        #-- Plotting section to verify analysing data correctly
        #-----------------------------------------------------------------------------

        #-- Fit gaussian to S21 gradient fluctuations to verify that noise is random
        """Can be commented out if satisfied"""
        binNum = 20;  '''Set number of bins for Gaussian fit and histogram plots of data'''
        countsL, bin_edgesL = np.histogram(leftBase, bins=binNum)  #-- Reformatting data as required
        binCentresL = 0.5 * (bin_edgesL[1:] + bin_edgesL[:-1])
        countsR, bin_edgesR = np.histogram(rightBase, bins=binNum)
        binCentresR = 0.5 * (bin_edgesR[1:] + bin_edgesR[:-1])
        poptL, _L = curve_fit(gaussian, binCentresL, countsL)  #-- Fitting data to gaussian
        poptR, _R = curve_fit(gaussian, binCentresR, countsR)

        GaussL = gaussian(binCentresL, poptL[0], poptL[1], poptL[2])  #-- Fit model for plotting against data histograms
        GaussR = gaussian(binCentresR, poptR[0], poptR[1], poptR[2])

        #-- Cannot currently determine redChi of Gaussian fit to noise as not large enough sample to get error from poisson statistics
        #chiNuL = ufn.chi_squared(poptL, gaussian, binCentresL, countsL)

        #-- Plotting to check only covering flat background region
        plt.figure()
        plt.plot(freq, S21Grad)
        plt.plot(leftFreq, leftBase, color='r')
        plt.plot(rightFreq, rightBase, color='r')
        plt.xlabel('Frequency (Hz)')
        plt.ylabel('S21 Gradient')
        plt.show()

        #-- Plot mean and std of S21Grad noise against data
        fig, axs = plt.subplots(2, 2, sharey='row')
        axs[0, 0].plot(leftFreq, leftBase)
        axs[0, 0].axhline(np.mean(leftBase), color='k')
        axs[0, 0].axhline(np.mean(leftBase) + leftSTD, color='r')
        axs[0, 0].axhline(np.mean(leftBase) - leftSTD, color='r')
        axs[0, 0].set_xlabel('Frequency (Hz)')
        axs[0, 0].set_ylabel('S21 Gradient')

        axs[0, 1].plot(rightFreq, rightBase)
        axs[0, 1].axhline(np.mean(rightBase), color='k')
        axs[0, 1].axhline(np.mean(rightBase) + rightSTD, color='r')
        axs[0, 1].axhline(np.mean(rightBase) - rightSTD, color='r')
        axs[0, 1].set_xlabel('Frequency (Hz)')

        axs[1, 0].hist(leftBase, bins = binNum)
        axs[1, 0].plot(binCentresL, GaussL)
        axs[1, 0].set_xlabel('S21 Gradient')
        axs[1, 0].set_ylabel('Number of data points')

        axs[1, 1].hist(rightBase, bins = binNum)
        axs[1, 1].set_xlabel('S21 Gradient')
        axs[1, 1].plot(binCentresR, GaussR)

        plt.show()

# %%

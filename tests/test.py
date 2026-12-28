#%%

import matplotlib.pyplot as plt

import numpy as np
import scraps as scr
import pprint as pp
import h5py as h5
import os
import re
import pandas as pd

import hanger_resonator_ccw_copy as hrc

from glob import glob

''' Put on hold switching to resonator-based dictionaries until needed later
#%% ======================================================================================================= 
# TESTING PANDAS READING OF CSV FILES
# =========================================================================================================
#-- Pandas testing

sweepcsv_init = pd.read_csv("D:/LucaC_L4_Project/11-11-26_Data/Initial_Powers/LT402#4_2026_09_12.csv", )
sweeph5_init = "D:/LucaC_L4_Project/11-11-26_Data/Initial_Powers/sweep_20261111_094457.h5"



'''

#%% ======================================================================================================= 
# CHECKING WHAT STUFF LOOKS LIKE
# =========================================================================================================

r = 20
xc = 0.2
yc = 22
e = 0.05
t = np.linspace(np.pi / 2 - 0.1, 5 * np.pi / 2 + 0.1, 50)

def param_circle(t, xc, yc, r):
    x = xc + r * np.cos(t)
    y = yc + r * np.sin(t)
    return x, y

xCirc, yCirc = param_circle(t, xc, yc, r)


def param_ellipse(t, xc, yc, r0, e):
    x = xc + r0 * (1-e) * np.cos(t)
    y = yc + r0 * (1+e) * np.sin(t)
    return x, y

xEllip, yEllip = param_ellipse(t, xc, yc, r, e)


plt.figure(1)
plt.plot(xCirc, yCirc)
plt.plot(xEllip, yEllip)
plt.axis('square')
plt.axvline(0, color='k')
plt.axhline(0, color='k')
plt.xlabel('I')
plt.ylabel('Q')


plt.figure(2)
plt.plot(t, np.sqrt(xCirc**2 + yCirc**2))
plt.plot(t, np.sqrt(xEllip**2 + yEllip**2))
plt.xlabel('Radians')
plt.ylabel('Amplitude')



ampCirc = np.sqrt(xCirc**2 + yCirc**2)
ampEllip = np.sqrt(xEllip**2 + yEllip**2)

gradCirc = ampCirc[1:] - ampCirc[:-1]
gradEllip = ampEllip[1:] - ampEllip[:-1]

mid_t = .5 * t[1:] + t[:-1]

plt.figure()
plt.plot(mid_t, gradCirc)
plt.plot(mid_t, gradEllip)
plt.xlabel('Radians')
plt.ylabel('Gradient')


plt.show()

#%% ********************************************************************************************************
# TEST SCRAPS BASELINE FITTING
# **********************************************************************************************************

#%% ======================================================================================================= 
# IMPORT DATA
# =========================================================================================================

resTemp = 0.02   #-- Resonator operating temperature in Kelvin

#sweepcsv = pd.read_csv(r"D:\LucaC_L4_Project\11-11-26_Data\Plus3db\LT402#4_2026_09_12.csv")
#sweeph5 = "D:/LucaC_L4_Project/11-11-26_Data/Plus3db/sweep_20261111_150929.h5"

#sweepcsv = pd.read_csv(r"D:\LucaC_L4_Project\11-11-26_Data\Initial_Powers\LT402#4_2026_09_12.csv")
#sweeph5 = r"D:\LucaC_L4_Project\11-11-26_Data\Initial_Powers\sweep_20261111_094457.h5"

sweepcsv = pd.read_csv(r"D:\LucaC_L4_Project\11-11-26_Data\Minus3dB\LT402#4_2026_09_12.csv")
sweeph5 = r"D:\LucaC_L4_Project\11-11-26_Data\Minus3dB\sweep_20261111_162737.h5"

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

    #powers = sweep['Powers (dB)'] # Extract powers from csv to create resonator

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


ResObjs = load_resonators_from_sweep(sweeph5)
resObjs = addPower(ResObjs, sweepcsv)

#%% =======================================================================================================
# FIT RESONATORS
# =========================================================================================================

#-- Obtain fits for resonator objects
resBases = []
res_offset = 15  #-- Offset to pick 1st resonator read off
res_count = 15  #-- Number of resonators to check

for i in range(res_count):  #-- Using group github code counter-clockwise versions of fitting parameters (since our loops are opposite sweep direction)
    i += res_offset
    paramsVec = hrc.hanger_ccw_params(resObjs[i])
    base = resObjs[i].do_lmfit(hrc.hanger_ccw_fit(paramsVec, resObjs[i], residuals = False, only_baseline = False))

    resBases.append(base)
    #print(len(base))

#%% ======================================================================================================= 
# VISUAL CHECKING
# =========================================================================================================

check = 11  #-- check a single resonator

#-- Check to see if fit baseline for resonators are obtained
checkBase = resBases[check]
checkBaseI, checkBaseQ = checkBase[: checkBase.size // 2], checkBase[checkBase.size // 2 :]
checkI, checkQ = resObjs[res_offset + check].I, resObjs[res_offset + check].Q

#umm = np.linspace(0, len(checkBase), len(checkBase))

#plt.figure()
#plt.plot(checkI, checkQ)
#plt.plot(umm, checkBase)

plt.figure()
plt.plot(checkI, checkQ)
plt.plot(checkBaseI, checkBaseQ)
plt.axvline(0, color='k')
plt.axhline(0, color='k')

plt.show()
# %%

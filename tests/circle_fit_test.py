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

#%% ======================================================================================================= 
# LOAD IN DATA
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
# CIRCLE FIT
# =========================================================================================================


resObj = resObjs[20]


plt.figure()
plt.plot(resObj.I, resObj.Q)


t = np.linspace(0, 2 * np.pi, 100)

xc, yc, r = lf.fit_circle(resObj.I, resObj.Q)
circX, circY = lf.circle(t, xc, yc, r)

plt.figure()
plt.plot(resObj.I, resObj.Q)
plt.plot(circX, circY)


plt.show()
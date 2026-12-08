import numpy as np
from astropy.io import ascii
from astropy import units as u
import os


default_path = os.path.join(os.path.abspath(os.path.dirname(__file__)), 'NRC_ZPs_1126pmap.txt')
def load_jwst_phot_table(file_path=default_path):
    # We use guess=True but specifically suggest the delimiter
    # 'header_start' and 'data_start' help skip potential comment lines
    table = ascii.read(file_path, 
                       format='fixed_width',
                       delimiter='|',
                       header_start=0)
    
    # Strip any extra whitespace from string columns (like 'pupil+filter')
    for col in table.colnames:
        if table[col].dtype.kind in ['U', 'S']:
            table[col] = [val.strip() for val in table[col]]
    
    return table

def make_photometry(Image, cat) :
    print("################")
    print("Figuring out the photometry:")
    print("Assuming instrument HST/ACS")
    print("PHOTFLAM = " + str(Image.header['PHOTFLAM']))
    print("Pivot wavelength = " + str(Image.header['PHOTPLAM']))
    print("################")
    flux_lambda = Image.header['PHOTFLAM'] * cat['FLUX_ISO'] * u.erg/u.cm**2/u.s/u.AA #FLUX_AUTO, FLUX_ISO, FLUX_APER
    magST = -2.5*np.log10(flux_lambda.value) - 21.1
    pivot_wavelength = Image.header['PHOTPLAM'] * u.AA
    flux_nu = flux_lambda.to(u.erg/u.cm**2/u.s/u.Hz, u.spectral_density(pivot_wavelength))
    magAB = -2.5*np.log10(flux_nu.value) - 48.6
    if 'FILTER2' in Image.header.keys() :
        print("filter " + Image.header['FILTER2'] + " found")
        cat.add_column(magAB, name='magAB_' + Image.header['FILTER2'])
        cat.add_column(magST, name='magST_' + Image.header['FILTER2'])
    else :
        cat.add_column(magAB, name='magAB')
        cat.add_column(magST, name='magST')
    return 'Magnitudes calculated'


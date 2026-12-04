#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Filename: massBalance3D.py
Date: 2025-03-27
Version: 1.0
License: GPL-3.0-or-later
Copyright 2025 Alban Gilletta, Cyrille Bonamy, Julien Chauchat
This file is part of ExnerAnalysis.

ExnerAnalysis is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.

ExnerAnalysis is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.

You should have received a copy of the GNU General Public License along with ExnerAnalysis. If not, see <https://www.gnu.org/licenses/>.

Contact: alban.gilletta-de-saint-joseph@univ-grenoble-alpes.fr
"""

#
# Import section
#

import subprocess
import sys
import numpy as np
import fluidfoam
from tqdm import tqdm
import h5py
import os, sys
import mathtools
from mathtools import integrate_slice
from vegTools.functions import get_dz_slice, get_dS_bottom,get_profiles

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Filename: func1.py
Date: 2025-03-27
Version: 1.0
License: GPL-3.0-or-later
Copyright 2025 Alban Gilletta, Cyrille Bonamy, Julien Chauchat
This file is part of ExnerAnalysis.

ExnerAnalysis is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.

ExnerAnalysis is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.

You should have received a copy of the GNU General Public License along with ExnerAnalysis. If not, see <https://www.gnu.org/licenses/>.

Contact: alban.gilletta-de-saint-joseph@univ-grenoble-alpes.fr
"""

def divergence(f,x):
    import numpy as np
    num_dims = len(f)
    return np.ufunc.reduce(np.add, [np.gradient(f[i], x[i], axis=i) for i in range(num_dims)])

def ddt(arg, f, dt):
    import numpy as np
    if arg == 'eulerBack':
        df_dt = np.zeros(len(f))
        for i in range(len(f)-1):
            df_dt[i+1] = (f[i+1]-f[i])/dt
        return df_dt
    if arg == 'eulerFor':
        df_dt = np.zeros(len(f))
        for i in range(len(f)-1):
            df_dt[i] = (f[i+1]-f[i])/dt
        return df_dt
    if arg == 'trapBack':
        df_dt = np.zeros(len(f))
        for i in range(len(f)-1):
            df_dt[i+1] = ((f[i+1]+f[i])/2-f[i])/(dt/2)
        return df_dt
    if arg == 'trapFor':
        df_dt = np.zeros(len(f))
        for i in range(len(f)-1):
            df_dt[i] = ((f[i+1]+f[i])/2-f[i])/(dt/2)
        return df_dt
    if arg == 'gradient':
        return np.gradient(f,dt)

# Problème dans cette fonction 
def create_point_2Dcyl(X, Y, Z,precision = 10):
    """
    Extract positions of the bottom patch of the simulation
    and creates list of vertical extrusions for each of the cells
    from the bottom patch

    Inputs: 
         - X,Y,Z : 1D array of mesh-size corresponding to writeCellCenters of OF

    Outputs:
         - n2d : number of cells on the bottom 2D patch (which should be the same for each vertical z)
         - nz : number of cells in the vertical direction : PROBLÈME DANS CETTE DÉFINITION 
         - pbed : 1D array containing id. of the cells on the bottom patch
         - pointer : array of size (n2d,:) which contains, for each cell of the patch, the id of all
                     the cells located above (in ascending order of Zb) 
    """
    import numpy as np
    from tqdm import tqdm

    Ncell = np.size(X)
    #
    #---create a list of (x,y) positions correpsonding to Zb = min(Zb)
    #
    print("Generate pointer list")
    # BONAMY TU EN LOUPES PEUT ETRE A CAUSE DE LA PRECISION
    pbed = np.where(Z == np.amin(Z))[0]

    n2d = np.size(pbed)
    nz = 0
    profileList = []
    for i in tqdm(range(n2d)):
        #Extract the list of points having the same (Xb, Yb) values
        indices = np.where(np.logical_and(np.round(X,precision) == np.round(X[pbed[i]],precision),
                                          np.round(Y,precision) == np.round(Y[pbed[i]],precision)))[0]
        nz = max(nz, np.size(indices))
        profile = list(indices)
        #Sort the list of points by increasing Zb values (profile)
        profileSorted = [x for _, x in sorted(zip(Z[profile], profile))]
        #Append the list to the profileList
        profileList.append(profileSorted)

    # Convert profileList to numpy.array
    pointer = np.array(profileList)
    return n2d, nz, pbed, pointer

def create_point_1Dcart(X, Y):
    import numpy as np
    from tqdm import tqdm

    Ncell = np.size(X)
    #
    #---create a list of (x) positions correpsonding to Zb = min(Zb)
    #
    print("Generate pointer list")
    # BONAMY TU EN LOUPES PEUT ETRE A CAUSE DE LA PRECISION
    pbed = np.where(Y == np.amin(Y))[0]

    n1d = np.size(pbed)
    ny = 0
    profileList = []
    for i in tqdm(range(n1d)):
        #Extract the list of points having the same (Xb) values
        indices = np.where(X == X[pbed[i]])[0]
        ny = max(ny, np.size(indices))
        profile = list(indices)
        #Sort the list of points by increasing Yb values (profile)
        profileSorted = [x for _, x in sorted(zip(Y[profile], profile))]
        #Append the list to the profileList
        profileList.append(profileSorted)

    # Convert profileList to numpy.array
    pointer = np.array(profileList)
    return n1d, ny, pbed, pointer

def save_1Dpoint(solsav, n1d, ny, pbed, X, Y, pointer):
    import os
    import numpy as np
    from netCDF4 import Dataset

    ###############################################################################
    # save NetCDF files in constant and timeStep folders
    # --------------------------------------
    #
    postProcFile = os.path.join(solsav, 'pointerpostproc.nc')
    print ("save postprocFile in:",postProcFile)

    # NetCDF file creation
    rootgrp = Dataset(postProcFile, 'w')

    # Dimensions creation
    rootgrp.createDimension('X', n1d)
    rootgrp.createDimension('Y', ny)

    # Variables creation
    pb_file = rootgrp.createVariable('pbed', np.int64, 'X')
    # x_file  = rootgrp.createVariable('x', np.float64, 'X')
    # y_file  = rootgrp.createVariable('y', np.float64, ('X','Y'))
    p_file  = rootgrp.createVariable('p', np.int64, ('X','Y'))

    # Writing variables
    pb_file[:]  = pbed
    # x_file[:]   = X[pbed]
    # y_file[:]   = Y[pbed]
    p_file[:,:] = pointer[:,:]

    # File closing
    rootgrp.close()

def read_1Dpoint(solsav):
    import os
    import numpy as np
    from netCDF4 import Dataset

    ###############################################################################
    # read NetCDF files in constant and timeStep folders
    # --------------------------------------
    #
    postProcFile = os.path.join(solsav, 'pointerpostproc.nc')
    print ("Read postprocFile in:",postProcFile)

    # NetCDF file read
    pointer_file = Dataset(postProcFile)
    pbed = pointer_file.variables['pbed'][:]
    pointer = pointer_file.variables['p'][:,:]
    n1d = np.size(pbed)
    ny = np.shape(pointer)[1]
    return n1d, ny, pbed, pointer

def save_point(solsav, n2d, nz, pbed, X, Y, Z, pointer):
    import os
    import numpy as np
    from netCDF4 import Dataset

    ###############################################################################
    # save NetCDF files in constant and timeStep folders
    # --------------------------------------
    #
    postProcFile = os.path.join(solsav, 'pointerpostproc.nc')
    print ("save postprocFile in:",postProcFile)

    # NetCDF file creation
    rootgrp = Dataset(postProcFile, 'w')

    # Dimensions creation
    rootgrp.createDimension('XY', n2d)
    rootgrp.createDimension('Z', nz)

    # Variables creation
    pb_file = rootgrp.createVariable('pbed', np.int64, 'XY')
    # x_file  = rootgrp.createVariable('x', np.float64, 'XY')
    # y_file  = rootgrp.createVariable('y', np.float64, 'XY')
    # z_file  = rootgrp.createVariable('z', np.float64, ('XY','Z'))
    p_file  = rootgrp.createVariable('p', np.int64, ('XY','Z'))

    # Writing variables
    pb_file[:]  = pbed
    # x_file[:]   = X[pbed]
    # y_file[:]   = Y[pbed]
    # z_file[:,:] = Z[pointer[:,:]]
    p_file[:,:] = pointer[:,:]

    # File closing
    rootgrp.close()


def read_point(solsav):
    import os
    import numpy as np
    from netCDF4 import Dataset

    ###############################################################################
    # read NetCDF files in constant and timeStep folders
    # --------------------------------------
    #
    postProcFile = os.path.join(solsav, 'pointerpostproc.nc')
    print ("Read postprocFile in:",postProcFile)

    # NetCDF file read
    pointer_file = Dataset(postProcFile)
    pbed = pointer_file.variables['pbed'][:]
    pointer = pointer_file.variables['p'][:,:]
    n2d = np.size(pbed)
    nz = np.shape(pointer)[1]
    return n2d, nz, pbed, pointer


def uns2cylvec(array, nr, ntheta, nz, indcyl, indcart):
    import numpy as np
    varcyl = np.zeros((3, nr, ntheta, nz))
    for l in range(nr):
        for m in range(ntheta):
            ind=indcyl[l,m]
            #varcyl[:,l,m,:]=array[:,np.where(ind==indcart)[0][0],:]
            varcyl[:,l,m,:]=array[:,ind,:]
    return varcyl

def uns2cyl(array, nr, ntheta, nz, indcyl, indcart):
    import numpy as np
    varcyl = np.zeros((nr, ntheta, nz))
    for l in range(nr):
        for m in range(ntheta):
            ind=indcyl[l,m]
            #varcyl[l,m,:]=array[np.where(ind==indcart)[0][0],:]
            varcyl[l,m,:]=array[ind,:]
    return varcyl

def uns2cart(array, nx, ny, nz, indcart, indorig):
    """
    Reorder the cells id. from 'unstructured' to 'structured' table of data.

    Inputs : 
         - array :  1D array containing fields to reorder (e.g : alpha.a , U.b ...)
         - nx : number of cells in the x-direction (which is not equal to the length of writeCellCentres of OF)
         - ny : number of cells in the y-direction (which is not equal to the length of writeCellCentres of OF)
         - nz : number of cells in the z-direction (which is not equal to the length of writeCellCentres of OF)
         - indcart : 2D array of id. for 'cartesian' ordering of size (nx,ny)
         - indorig : range of id. for the patch bottom : indorig = range(n2d)

    Outputs : 
         - varcart : array 
    """
    
    import numpy as np
    varcart = np.zeros((nx, ny, nz))
    for xi in range(nx):
        for yi in range(ny):
            ind=indcart[xi,yi]
            if ind < 0:
                varcart[xi,yi,:]= np.nan
            else:
                #varcyl[l,m,:]=array[np.where(ind==indcart)[0][0],:]
                varcart[xi,yi,:]=array[ind,:]
    return varcart

def uns2cartvec(array, nx, ny, nz, indcart, indorig):
    import numpy as np
    varcart = np.zeros((3, nx, ny, nz))
    for xi in range(nx):
        for yi in range(ny):
            ind=indcart[xi,yi]
            if ind < 0:
                varcart[:,xi,yi,:]= np.nan
            else:
                #varcyl[:,l,m,:]=array[:,np.where(ind==indcart)[0][0],:]
                varcart[:,xi,yi,:]=array[:,ind,:]
    return varcart


#
# extract the entire domain
#
class sedFoamPostPro(object):
    def __init__(self,path = None ,simu = None,
                 asint = 0.57, asusp = 0.08,
                 rho = 1000, rhos = 2650, 
                 ds = 260e-6, nu = 1.0e-6,  
                 delete_mesh = False,delete_PostProFiles = False, 
                 FolderSaveFiles = 'constant', PostProFilesToDelete = ['sedFoamPostPro.h5']):
        
        # Physical constants (not a parameter of the function)
        self.g = 9.81 #Gravitational acceleration [m/s2]
        
        ## -- 
        self.asint = asint #Volume fraction limit for the bed
        self.asusp = asusp #Volume fraction limit for suspension
        self.FolderSaveFiles = FolderSaveFiles
        self.PostProFilesToDelete = PostProFilesToDelete
        self.rho = rho #Density of water [kg/m3]
        self.rhos = rhos #Density of sediments [kg/m3]
        self.ds = ds #Diameter of sediment grains [m]
        self.nu = nu #Kinematic viscosity of fluid [m2/s]
        ## --

        if path == None and simu == None:
                # If nothing if given, consider the current directory as the 
                # simulation to load
                self.directory = os.getcwd()+'/'
                self.simu = os.getcwd().split('/')[-1]
                path = './'

        elif simu == None:
                # If only path is provided, consider all subfolders as possible
                # simulations to load
                self.directory = self._choose_simulation(path)
                self.simu = self.directory.split("/")[-2]
                path = './'
        
        else:
            # If path and simu are provided, consider the given directory
            # as the simulation to load
            self.simu = simu
            if path.endswith('/') is False:
                path += '/'
            self.directory = path + simu

            if self.directory.endswith('/') is False: 
                self.directory += '/'
        
        if delete_mesh and os.path.exists(self.directory + self.FolderSaveFiles +'/mesh.h5'): 
            #If delete_mesh == True , remove 'read_mesh.h5'
            print('Deleting the mesh file')
            os.system(f'rm -r {self.directory}{self.FolderSaveFiles}/mesh.h5')
        
        if delete_PostProFiles : 
            for f in PostProFilesToDelete :
                #If delete_PostProFiles == True , remove files from PostProFilesToDelete
                if os.path.exists(self.directory + self.FolderSaveFiles + '/' +  f) : 
                    print(f'Delete {f} file')
                    os.system(f'rm -r {self.directory}{self.FolderSaveFiles}/{f}')

            
        
        #Use createmesh function
        self.createmesh()

        #Use postProcess function
        if not os.path.exists(self.directory + self.FolderSaveFiles + '/sedFoamPostPro.h5') : 
            #If sedFoamPostPro.h5 does not exist --> compute fields and write data
            self.postProcess()
            # self.postProcess_macro()
            self.writeFilePostPro()
            self.readFilePostPro()
        else : 
            #If sedFoamPostPro.h5 exists --> read it
            self.readFilePostPro()



    def createmesh(self):
        if not os.path.exists(self.directory + self.FolderSaveFiles + '/pointerpostproc.nc'):
            # If 'pointerpostproc.nc' does not exist --> write and save it
            Xb, Yb, Zb = fluidfoam.readmesh(self.directory, precision = 13)
            hf = h5py.File(self.directory + self.FolderSaveFiles +'/pointerpostproc.nc', 'w')
            hf.create_dataset('Xb',data=Xb)
            hf.create_dataset('Yb',data=Yb)
            hf.create_dataset('Zb',data=Zb)
            hf.close()
            n2d, nz, pbed, pointer = create_point_2Dcyl(Xb, Yb, Zb) #Compute vertical extrusion of each cell on bottom patch
            save_point(self.directory + self.FolderSaveFiles , n2d, nz, pbed, Xb, Yb, Zb, pointer) #save the file 'pointerpostproc.nc'

        if not os.path.exists(self.directory + self.FolderSaveFiles + '/mesh.h5'):
            # If 'mesh.h5' does not exist --> write and save it
            Xb, Yb, Zb = fluidfoam.readmesh(self.directory, precision = 13) #Read center of cells
            V = fluidfoam.readfield(self.directory,time_name = 'latestTime',name = 'V') #Read volume of cells
            ## -- Compute surface of cells on bottom patch
            dS_bottom = get_dS_bottom(Zb,V)
            ## -- Compute dz of each slice
            dz_slice = get_dz_slice(Zb,V)
            ## -- Compute unique_z array
            unique_z = np.unique(np.round(Zb,6))
            
            hf = h5py.File(self.directory + self.FolderSaveFiles +'/mesh.h5', 'w')
            hf.create_dataset('Xb',data=Xb)
            hf.create_dataset('Yb',data=Yb)
            hf.create_dataset('Zb',data=Zb)
            hf.create_dataset('V',data=V)
            hf.create_dataset('dS_bottom',data=dS_bottom)
            hf.create_dataset('dz_slice',data=dz_slice)
            hf.create_dataset('unique_z',data=unique_z)
            hf.close()
        else : 
            # If 'mesh.h5' exists --> read it 
            hf = h5py.File(self.directory + self.FolderSaveFiles +'/mesh.h5', 'r')
            Xb = np.array(hf.get('Xb'))
            Yb = np.array(hf.get('Yb'))
            Zb = np.array(hf.get('Zb'))
            V = np.array(hf.get('V'))
            dS_bottom = np.array(hf.get('dS_bottom'))
            dz_slice = np.array(hf.get('dz_slice'))
            unique_z = np.array(hf.get('unique_z'))
        
        #Read '/pointerpostproc.nc'
        n2d, nz, pbed, pointer = read_point(self.directory + self.FolderSaveFiles)

        ncell = np.size(Xb)

        #Reorder the arrays
        Xb = Xb[pbed]
        Yb = Yb[pbed]
        Zb = Zb[pointer][:,:]
        V = V[pointer][:,:]
        nx = np.unique(np.round(Xb,6)).shape[0]
        ny = np.unique(np.round(Yb,6)).shape[0]
        nz = np.unique(np.round(Zb,6)).shape[0]

        #Attributes 
        self.Xb = Xb
        self.Yb = Yb
        self.Zb = Zb
        self.V = V
        self.dz_slice = dz_slice
        self.dS_bottom = dS_bottom
        self.unique_z = unique_z
        self.ncell = ncell
        self.n2d = n2d
        self.nz = nz
        self.pbed = pbed
        self.pointer = pointer
        self.createtime()#Keep unstructured array (to compute profiles with 'get_profiles.py'
          

    def createtime(self):
        # List entries in the case directory
        try:
            entries = os.listdir(self.directory)
        except FileNotFoundError:
            print(f"Case directory not found: {self.directory}")
            sys.exit(0)

        # Keep only time folders
        tread = []
        time = []
        for entry in entries:
            full_path = os.path.join(self.directory, entry)
            if os.path.isdir(full_path):
                try:
                    t = float(entry)   # '0','1','10' etc...
                except ValueError:
                    continue           # 'constant', 'system', 'postProcessing' etc...
                tread.append(entry)
                time.append(t)
        
        if '0' in tread :
            #Remove '0' from tread
            tread.remove('0')
        if 0 in time : 
            #Remove 0 from time
            time.remove(0)

        if len(tread) == 0:
            raise ValueError('No time folder found, please reconstruct the case or run the simulation')

        # Sort chronologically
        order = np.argsort(time)
        self.time = np.array(time)[order]
        self.tread = [tread[i] for i in order]
        self.Nt = len(self.tread)

        #Compute dt (dt between time folders)
        self.dt = np.zeros(self.Nt - 1)
        for i in range(len(self.dt)) :
            self.dt[i] = self.time[i+1] - self.time[i]
        
        #Compute time of time averaging
        self.id_timeStart_Avg = 0
        while not os.path.exists(self.directory + str(self.time[self.id_timeStart_Avg]) +'/U.bMean') : 
            self.id_timeStart_Avg = self.id_timeStart_Avg + 1
        self.id_timeStart_Avg = self.id_timeStart_Avg - 1 
        self.timeStartAvg = self.time[self.id_timeStart_Avg]

    def postProcess(self):
        """
        Compute and write in .h5 file : 
        #
        # Instantanneous fields
        #
             - zbed : position (in z direction) of the bed at each time step 
               (such that phis < asint) [m] (size : (n2d,Nt))
             - zbedload : position (in z direction) of the bedload layer at each time step
               (such that phis < asusp) [m] (size : (n2d,Nt))
             - phis_bedload : Average fraction of volume fraction in bedload layer 
               (average over depth) [-] (size : (n2d,Nt))
             - phis_susp : Average fraction of volume fraction in suspension layer 
               (average over depth) [-] (size : (n2d,Nt))

            - macro_zbed : macroscopic position of bed, NOT averaged in time [-] (size : Nt)
            - macro_zbedload : macroscipic position of bedload layer [-] (size : Nt)
        #
        # Time averaged fields
        #             
             - transport_rate_simu : Integrated over depth the quantity: phis * (velcoity of particles) / (rhos * omega_0 * ds) [-]
             - self.transport_rate_simu_bed_load : Integrated over depth in bedload layer the quantity: phis * (velcoity of particles) / (rhos * omega_0 * ds) [-]
             -self.transport_rate_simu_suspended : Integrated over depth in suspended layer the quantity: phis * (velcoity of particles) / (rhos * omega_0 * ds) [-]
             - TauBed_simu = Bed friction [kg/(ms²)] (size : (n2d,Nt))
             - kt_star : Dimensionless TKE at first cell above the bed [-] (size : (n2d,Nt))
             - transport_rate_Yang_et_Nepf : Transport rate using Yang et Nepf law (2018) [-] (size : (n2d,Nt))
             - error_transport : Error of transport between simulation and transport_rate_Yang_et_Nepf [%] (size : (n2d,Nt))
             - zbedbar : Position of bed averaged in time  (based on writeTime folder from OF) [m] (size : (n2d,Nt))
             - zbedloadbar : Position (in z direction) of the bedload layer (based on writeTime folder from OF) [m] (size : (n2d,Nt))

             - macro_kt_star : macroscopic dimensionless TKE, averaged in time [-] (size : Nt)
             - macro_transport_rate_simu : macroscopic dimensionless transport rate from simulations, averaged in time [-] (size : Nt)
             - macro_transport_rate_Yang_et_Nepf : macroscopic dimensionless transport rate from Yang et Nepf (2018), averaged in time [-] (size : Nt)
             - macro_tau_star : macroscopic dimensionless bed friction, averaged in time [-] (size : Nt)
             - macro_zbedbar : macroscopic position of bed averaged in time (based on writeTime folder from OF) [m] (size : Nt)
        """
        self.quantities = {} #Dict which stores each data


        k = -1 #Index for the time
        
        #### Create arrays for data of shape (n2d,Nt)
        
        self.zbed = np.zeros((self.n2d, self.Nt)) #Elevation of the bed
        self.zbedload = np.zeros((self.n2d, self.Nt)) #Elevation of bed load layer
        self.phis_bedload = np.zeros((self.n2d, self.Nt)) #Average value of volume fraction in bedload layer
        self.phis_susp = np.zeros((self.n2d, self.Nt)) #Average value of volume fraction in supsension layer
        
        #
        # Time averaged fields
        #
        self.transport_rate_simu = np.zeros((self.n2d, self.Nt)) #Integrated value of transport rate above the bed
        self.transport_rate_simu_bed_load = np.zeros((self.n2d, self.Nt))#In the bedload layer
        self.transport_rate_simu_suspended = np.zeros((self.n2d, self.Nt)) #Integrated value of transport rate in the suspension layer
        self.TauBed_simu = np.zeros((self.n2d, self.Nt)) #Bed friction
        self.kt_star = np.zeros((self.n2d, self.Nt)) #Dimensionless TKE
        self.transport_rate_Yang_et_Nepf = np.zeros((self.n2d, self.Nt)) #Transport rate using Yang et Nepf law (2018)
        self.error_transport = np.zeros((self.n2d, self.Nt)) #Error in transport rate 
        self.zbedbar = np.zeros((self.n2d, self.Nt)) # Position of bed (based on writeTime folder from OF)
        self.zbedloadbar = np.zeros((self.n2d, self.Nt)) #Position of bedloadlayer

        #### Create arrays for data of shape (Nt) (i.e macroscopic data)
        #
        # Instantanneous fields
        #
        self.macro_zbed = np.zeros(self.Nt) #macroscopic position of bed
        self.macro_zbedload = np.zeros(self.Nt) #Macroscopic position of bedload layer

        #
        # Time averaged fields
        #
        self.macro_kt_star = np.zeros(self.Nt) #dimensionless TKE
        self.macro_transport_rate_simu = np.zeros(self.Nt) #dimensionless Transport rate from simulation
        self.macro_transport_rate_Yang_et_Nepf = np.zeros(self.Nt) #dimensionless Transport rate from Yang & Nepf (2018)
        self.macro_tau_star = np.zeros(self.Nt) #dimensionless bed friction
        self.macro_zbedbar = np.zeros(self.Nt) #macroscopic position of bed
        self.macro_zbedloadbar = np.zeros(self.Nt) #macroscopic position of bedload layer



        #Define array of 'ordered' quantities from OF 
        alpha = np.zeros((self.n2d, self.nz, self.Nt))
        alpha_abar = np.zeros((self.n2d, self.nz, self.Nt))
        U_a = np.zeros((self.n2d, self.nz, self.Nt))
        U_aalpha_abar = np.zeros((self.n2d, self.nz, self.Nt))
        TauBed_simu = np.zeros((self.n2d, self.nz, self.Nt))
        kt_star = np.zeros((self.n2d, self.nz, self.Nt))
        transport_rate_Yang_et_Nepf = np.zeros((self.n2d, self.nz, self.Nt))
        error_transport = np.zeros((self.n2d, self.nz, self.Nt))

        #   
        # Read raw data from OF and 'order' in (n2d,nz,Nt) shape arrays
        #
        for t in tqdm(self.tread):
            print("Reading time: %s s" % t)
            k = k + 1

            # - Time
            self.time[k] = float(t)
            self.quantities['time'] = self.time

            #Read 'unstructured' data from OF and 'order' in (n2d,nz,Nt) shape arrays
            
            #
            # Instantanneous fields
            #

            # - Volume fraction of particles
            alphauns = fluidfoam.readscalar(self.directory , t, "alpha.a", verbose=True, precision=13)
            alpha[:, :, k] = alphauns[self.pointer]
            
            
            # - Velocity of particles (streamwise direction)
            U_auns = fluidfoam.readvector(self.directory , t, "U.a", verbose=True, precision=13)
            U_a[:, :, k] = U_auns[0][self.pointer]
            
            
            #
            # Time averaged fields
            #
            # - Volume fraction of particles
            if os.path.exists(self.directory + t +'/alpha.aMean') : 
                alpha_abar_uns = fluidfoam.readscalar(self.directory , t, 'alpha.aMean', verbose=True, precision=13)
            else : 
                alpha_abar_uns = np.zeros(len(alphauns))
            alpha_abar[:, :, k] = alpha_abar_uns[self.pointer]


            # - Velocity x volume fraction of particles (averaged in time) (streamwise direction)
            if os.path.exists(self.directory + t +'/U_aalpha_aMean') : 
                U_aalpha_abar_uns = fluidfoam.readscalar(self.directory , t, "U_aalpha_aMean", verbose=True, precision=13)
            else : 
                U_aalpha_abar_uns = np.zeros(len(alphauns))
            U_aalpha_abar[:, :, k] = U_aalpha_abar_uns[self.pointer]            


            # - Stress (Taub) (streamwise direction)
            if os.path.exists(self.directory + t +'/TaubMean') : 
                Taubbar_uns = fluidfoam.readtensor(self.directory , t, "TaubMean", verbose=True, precision=13)
                Tauabar_uns = fluidfoam.readtensor(self.directory , t, "TauaMean", verbose=True, precision=13)
            else : 
                Taubbar_uns = np.zeros((9,len(alphauns)))
                Tauabar_uns = np.zeros((9,len(alphauns)))
            # TauBed_simu[:,:,k] = Taubbar_uns[0][self.pointer] + Tauabar_uns[0][self.pointer]
            # TauBed_simu[:,:,k] = ((Taubbar_uns[0][self.pointer] + Tauabar_uns[0][self.pointer]) ##(XX component)
            #                     + (Taubbar_uns[4][self.pointer] + Tauabar_uns[4][self.pointer]) ##(YY component)
            #                     + (Taubbar_uns[8][self.pointer] + Tauabar_uns[8][self.pointer]) ##(ZZ component)
            #                     )

            #Autre méthode --> FAUSSE
            # Taux = (Taubbar_uns[0] + Tauabar_uns[0]) + (Taubbar_uns[3] + Tauabar_uns[3]) + (Taubbar_uns[6] + Tauabar_uns[6])
            # Tauy = (Taubbar_uns[1] +  Tauabar_uns[1]) + (Taubbar_uns[4] +  Tauabar_uns[4]) + (Taubbar_uns[7] +  Tauabar_uns[7])
            # Tauz = (Taubbar_uns[2] + Tauabar_uns[2]) + (Taubbar_uns[5] + Tauabar_uns[5]) + (Taubbar_uns[8] + Tauabar_uns[8])
            # TauBed_simu[:,:,k] = np.sqrt((Taux[self.pointer])**2 + (Tauy[self.pointer])**2 + (Tauz[self.pointer])**2)

            # Supposant que le vecreur normal est toujours ez = (0,0,1)
            Tauxz = (Taubbar_uns[6] + Tauabar_uns[6])
            Tauyz = (Taubbar_uns[7] +  Tauabar_uns[7]) 
            Tauzz = (Taubbar_uns[8] + Tauabar_uns[8])
            TauBed_simu[:,:,k] = np.sqrt((Tauxz[self.pointer])**2 + (Tauyz[self.pointer])**2 + (Tauzz[self.pointer])**2)



            # - SGS TKE (averaged in time)
            if os.path.exists(self.directory + t +'/k.bMean') : 
                #If SGS time averaged TKE is computed
                k_SGS = fluidfoam.readscalar(self.directory , t, "k.bMean", verbose=True, precision=13)
            else : 
                #If SGS time averaged TKE is not computed --> set to zero
                k_SGS = np.zeros(len(alphauns))

            # - Resolved TKE (averaged in time)
            if os.path.exists(self.directory + t +'/U.bMean') : 
                #If Fields to compute TKE are computed 
                U_bbar = fluidfoam.readvector(self.directory , t, "U.bMean", verbose=True, precision=13)
                UUbar = fluidfoam.readscalar(self.directory , t, "UUMean", verbose=True, precision=13)
                VVbar = fluidfoam.readscalar(self.directory , t, "VVMean", verbose=True, precision=13)
                WWbar = fluidfoam.readscalar(self.directory , t, "WWMean", verbose=True, precision=13)

            else : 
                #If Fields to compute TKE are not computed --> set to zero 
                U_bbar = np.zeros((3,len(alphauns)))
                UUbar = np.zeros(len(alphauns))
                VVbar = np.zeros(len(alphauns))
                WWbar = np.zeros(len(alphauns))


            k_resol = (1/2.) * (UUbar - U_bbar[0] * U_bbar[0]
                                + VVbar - U_bbar[1] * U_bbar[1]
                                + WWbar - U_bbar[2] * U_bbar[2]
                                )

            # - Total TKE
            k_tot = k_resol + k_SGS


            # - Dimensionless TKE
            kt_star_uns = k_tot / (((self.rhos / self.rho) - 1) * self.g * self.ds)
            kt_star[:,:,k] = kt_star_uns[self.pointer]
        
        #   
        # Compute and get the attributes (for (n2d,Nt) shape arrays)
        #
        for i in range(self.n2d):
            for t in range(self.Nt):
                if np.isnan(alpha[i,:, t]).any():
                    pass
                else:
                    #
                    # Instantanneous fields
                    # 

                    ## -- ##
                    #zbed calculé avec la condition instantannée
                    bedcondi = np.min(np.where(alpha[i, :, t] <= self.asint)[0])
                    self.zbed[i, t] = self.Zb[i,bedcondi]
                    self.quantities['zbed'] = self.zbed

                    ## -- ##
                    bedloadcondi = np.min(np.where(alpha[i, :, t] <= self.asusp)[0])
                    self.zbedload[i,t] = self.Zb[i,bedloadcondi]
                    self.quantities['zbedload'] = self.zbedload

                    ## -- ##                             
                    self.phis_bedload[i,t] = (np.sum(self.V[i, :] * alpha[i, :, t],
                                                    where=np.logical_and(self.Zb[i, :] <= self.zbedload[i,t],
                                                                    self.Zb[i, :] >= self.zbed[i,t]))
                                                    / np.sum(self.V[i, :],
                                                    where=np.logical_and(self.Zb[i, :] <= self.zbedload[i,t],
                                                                    self.Zb[i, :] >= self.zbed[i,t])))
                    self.quantities['phis_bedload'] = self.phis_bedload

                    ## -- ##
                    self.phis_susp[i,t] = (np.sum(self.V[i, :] * alpha[i, :, t],
                                                    where=self.Zb[i, :] > self.zbedload[i,t])
                                                    / np.sum(self.V[i, :],
                                                    where=self.Zb[i, :] > self.zbedload[i,t])
                                            )
                    self.quantities['phis_susp'] = self.phis_susp


                    #
                    # Time averaged fields
                    # 

                    ## -- ## Time averaged global transport rate
                    #Settling velocity of a particle in a fluid at rest
                    s = self.rhos / self.rho
                    omega_0 = np.sqrt((s-1) * self.g* self.ds) * ((np.sqrt((2/3) + (36 * self.nu ** 2)/((s-1) * self.g * self.ds**3)))
                             - np.sqrt((36*self.nu**2)/((s-1) * self.g * self.ds**3)))

                    self.transport_rate_simu[i,t] = (self.rhos *  np.sum(U_aalpha_abar[i,:,t] * self.dz_slice[:])) / (self.rhos * omega_0 * self.ds)
                    self.quantities['transport_rate_simu'] = self.transport_rate_simu

                    ## -- ## Time averaged bedload transport rate
                    self.transport_rate_simu_bed_load[i,t] = ((self.rhos *  
                                                     np.sum(U_aalpha_abar[i,:,t] * self.dz_slice[:],
                                                     where = np.logical_and(self.Zb[i, :] > self.zbed[i,t], self.Zb[i, :] < self.zbedload[i,t]))) 
                                                    / (self.rhos * omega_0 * self.ds))
                    self.quantities['transport_rate_simu_bed_load'] = self.transport_rate_simu_bed_load

                    ## -- ## Time averaged suspended transport rate
                    self.transport_rate_simu_suspended[i,t] = ((self.rhos *  
                                                     np.sum(U_aalpha_abar[i,:,t] * self.dz_slice[:],where = self.Zb[i, :] > self.zbedload[i,t])) 
                                                    / (self.rhos * omega_0 * self.ds))
                    self.quantities['transport_rate_simu_suspended'] = self.transport_rate_simu_suspended



                    ## -- ##
                    id_abovebedload = np.min(np.where(self.Zb[i, :] > self.zbedload[i,t])[0])
                    self.TauBed_simu[i,t] = TauBed_simu[i,id_abovebedload,t] 
                    self.quantities['TauBed_simu'] = self.TauBed_simu

                    ## -- ##                      
                    #kt_star computed at first value above the bed
                    #Défintion problématique (car dépend de la position instantannée du lit)
                    # id_abovebed = np.min(np.where(self.Zb[i, :] > self.zbed[i,t])[0])
                    # self.kt_star[i,t] = kt_star[i,id_abovebed,t]
                    # self.quantities['kt_star'] = self.kt_star


                    #Définition problématique (car pourait se trouver à un instant dans le lit (donc fausse grandement la moyenne))
                    # id_abovebed = np.min(np.where(self.Zb[i, :] > self.zbedbar[i,t])[0])
                    # self.kt_star[i,t] = kt_star[i,id_abovebed,t]
                    # self.quantities['kt_star'] = self.kt_star

                    # Comparaison avec la position moyenne du lit au dernier pas de temps
                    # Pas bon non plus
                    # id_abovebed = np.min(np.where(self.Zb[i, :] > self.zbedbar[i,-1])[0])
                    # self.kt_star[i,t] = kt_star[i,id_abovebed,t]
                    # self.quantities['kt_star'] = self.kt_star

                    #kt* moyenne sur toute la colonne d'eau (au dessus du lit) 
                    self.kt_star[i,t] = np.sum(kt_star[i,:,t] * self.dz_slice[:], where = self.Zb[i,:] > self.zbedbar[i,t]) / np.sum(self.dz_slice[:])
                    self.quantities['kt_star'] = self.kt_star


                    ## -- ##                      
                    #Yang et Nepf law
                    if self.kt_star[i,t] == 0 : 
                        self.transport_rate_Yang_et_Nepf[i,t] = 0

                    elif self.kt_star[i,t] < 0.95  : 
                        self.transport_rate_Yang_et_Nepf[i,t] = 2.15 * np.exp(-2.06 /self.kt_star[i,t] )
                    
                    elif np.logical_and(self.kt_star[i,t] >= 0.95,self.kt_star[i,t] < 2.74 ) : 
                        self.transport_rate_Yang_et_Nepf[i,t] = 0.27 * (self.kt_star[i,t])**3
                    
                    else : 
                        self.transport_rate_Yang_et_Nepf[i,t] = np.nan
                    
                    self.quantities['transport_rate_Yang_et_Nepf'] = self.transport_rate_Yang_et_Nepf


                    ## -- ##
                    if self.transport_rate_Yang_et_Nepf[i,t] == 0 :
                        #If 'transport_rate_Yang_et_Nepf' is set to zero because TKE is not computed : 
                         self.error_transport[i,t] = np.nan
                    else : 
                        self.error_transport[i,t] = (np.abs(self.transport_rate_Yang_et_Nepf[i,t] - self.transport_rate_simu[i,t]) 
                            / np.abs(self.transport_rate_Yang_et_Nepf[i,t])) * 100
                    self.quantities['error_transport'] = self.error_transport

                    ## -- ##
                    #zbed calculé avec les sorties de OF
                    if self.time[t] <= self.timeStartAvg : 
                        #If before averaging fields in OF --> set to instantanneous field 
                        self.zbedbar[i,t] = self.zbed[i, t]
                    else : 
                        self.zbedbar[i,t] = np.sum(self.zbed[i,self.id_timeStart_Avg:t] * self.dt[self.id_timeStart_Avg:t]) / np.sum(self.dt[self.id_timeStart_Avg:t])
                    self.quantities['zbedbar'] = self.zbedbar
                    
                    ## -- ##
                    #zbedload calculé avec les sorties OF 
                    if self.time[t] <= self.timeStartAvg : 
                        #If before averaging fields in OF --> set to instantanneous field 
                        self.zbedloadbar[i,t] = self.zbedload[i, t]
                    else : 
                        self.zbedloadbar[i,t] = np.sum(self.zbedload[i,self.id_timeStart_Avg:t] * self.dt[self.id_timeStart_Avg:t]) / np.sum(self.dt[self.id_timeStart_Avg:t])
                    self.quantities['zbedloadbar'] = self.zbedloadbar

        #
        # Compute and get the attributes (for (Nt) shape arrays)
        #
        for t in range(self.Nt) : 

            #
            # Instantanneous fields
            # 
            ## -- ##
            self.macro_zbed[t] = np.sum(self.zbed[:,t] * self.dS_bottom) / np.sum(self.dS_bottom)
            self.quantities['macro_zbed'] = self.macro_zbed
            
            ## -- ##
            self.macro_zbedload[t] = np.sum(self.zbedload[:,t] * self.dS_bottom) / np.sum(self.dS_bottom)
            self.quantities['macro_zbedload'] = self.macro_zbedload


            #
            # Time averaged fields
            # 
            ## -- ## 
            #kt* computed one cell above the bed at each position i in n2d
            self.macro_kt_star[t] = np.sum(self.kt_star[:,t] * self.dS_bottom) / np.sum(self.dS_bottom)
            self.quantities['macro_kt_star'] = self.macro_kt_star

            ## -- ##
            self.macro_transport_rate_simu[t] = np.sum(self.transport_rate_simu[:,t] * self.dS_bottom) / np.sum(self.dS_bottom)
            self.quantities['macro_transport_rate_simu'] = self.macro_transport_rate_simu

            ## -- ##
            if self.macro_kt_star[t] == 0 :
                self.macro_transport_rate_Yang_et_Nepf[t] = 0
            elif self.macro_kt_star[t] < 0.95  : 
                self.macro_transport_rate_Yang_et_Nepf[t] = 2.15 * np.exp(-2.06 /self.macro_kt_star[t] )
            elif np.logical_and(self.macro_kt_star[t] >= 0.95,self.macro_kt_star[t] < 2.74 ) : 
                self.macro_transport_rate_Yang_et_Nepf[t] = 0.27 * (self.macro_kt_star[t])**3
            else : 
                self.macro_transport_rate_Yang_et_Nepf[i,t] = np.nan
            self.quantities['macro_transport_rate_Yang_et_Nepf'] = self.macro_transport_rate_Yang_et_Nepf

            ## -- ##
            self.macro_tau_star[t] = (np.sum(self.TauBed_simu[:,t] * self.dS_bottom ) / (np.sum(self.dS_bottom))) / ((self.rhos - self.rho) * self.g * self.ds)
            self.quantities['macro_tau_star'] = self.macro_tau_star

            ## -- ##
            self.macro_zbedbar[t] = np.sum(self.zbedbar[:,t] * self.dS_bottom) / np.sum(self.dS_bottom)
            self.quantities['macro_zbedbar'] = self.macro_zbedbar

            ## -- ##
            self.macro_zbedloadbar[t] = np.sum(self.zbedloadbar[:,t] * self.dS_bottom) / np.sum(self.dS_bottom)
            self.quantities['macro_zbedloadbar'] = self.macro_zbedloadbar

              
    def writeFilePostPro(self):
        path = os.path.join(self.directory, self.FolderSaveFiles, 'sedFoamPostPro.h5')
        with h5py.File(path, 'w') as hf:
            for name, data in self.quantities.items():
                hf.create_dataset(name, data=data)
        hf.close() 

        
    def readFilePostPro(self):
        for k, t in enumerate(tqdm(self.tread)):
            print("\n Reading time: %s s" % t)
            self.time[k] = float(t)

        path = os.path.join(self.directory, self.FolderSaveFiles, 'sedFoamPostPro.h5')
        with h5py.File(path, 'r') as hf:
            for key in hf.keys():
                setattr(self, key, np.array(hf[key]))
        hf.close()
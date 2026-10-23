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
from vegTools.functions import get_dz_slice, get_dS_bottom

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





class ThreedimSqrsimu(object):
    def __init__(self, basepath, case, g0X, g2X, N0X, N1X, N2X, g0Y, g2Y, N0Y, N1Y, N2Y, gZ, gZ1, nzb, nz1, read_point_nc, save_point_nc, read_mesh, read_result, asint):
        self.basepath = basepath
        self.case = case
        self.sol = self.basepath + self.case + "/"
        self.solsav = self.basepath + self.case + "/constant"
        self.asint = asint      # Solid volume fraction criteria
        self.D = 0.1        
        self.xmin = -0.2        # upstream limit of the control volume
        self.xmax = -0.05       # downstream limit of the control volume
        self.ymin = -0.05       # right limit of the control volume
        self.ymax = 0.05        # left limit of the control volume
        self.read_point_nc = read_point_nc
        self.save_point_nc = save_point_nc
        
        self.createmesh(g0X, g2X, N0X, N1X, N2X, g0Y, g2Y, N0Y, N1Y, N2Y, gZ, gZ1, nzb, nz1, read_mesh, read_result)
        
    def createmesh(self, g0X, g2X, N0X, N1X, N2X, g0Y, g2Y, N0Y, N1Y, N2Y, gZ, gZ1, nzb, nz1, read_mesh, read_result):
        if not read_mesh:
            Xb, Yb, Zb = fluidfoam.readmesh(self.sol, precision = 13)
            hf = h5py.File(self.solsav+'/read_mesh.h5', 'w')
            hf.create_dataset('Xb',data=Xb)
            hf.create_dataset('Yb',data=Yb)
            hf.create_dataset('Zb',data=Zb)
            hf.close()
        else :
            hf = h5py.File(self.solsav+'/read_mesh.h5', 'r')
            Xb = np.array(hf.get('Xb'))
            Yb = np.array(hf.get('Yb'))
            Zb = np.array(hf.get('Zb'))
            
        ncell = np.size(Xb)
        if not self.read_point_nc:
            n2d, nz, pbed, pointer = create_point_2Dcyl(Xb, Yb, Zb)
            if self.save_point_nc:
                save_point(self.solsav, n2d, nz, pbed, Xb, Yb, Zb, pointer)
        else:
            n2d, nz, pbed, pointer = read_point(self.solsav)

        Xb = Xb[pbed]
        Yb = Yb[pbed]
        Zb = Zb[pointer][0,:]
        nx = np.unique(np.round(Xb,6)).shape[0]
        ny = np.unique(np.round(Yb,6)).shape[0]
        nz = np.unique(np.round(Zb,6)).shape[0]
        nvoid = nx*ny*nz - ncell #number of 'void' cells
        indcart = np.zeros((nx,ny))
        xcart = np.unique(np.round(Xb,6))
        ycart = np.unique(np.round(Yb,6))
        indorig = range(n2d)

        i=-1
        j=-1
        for xi in tqdm(xcart):
            j=-1
            i=i+1
            for yi in ycart:
                j=j+1
                if np.logical_and(np.abs(xi) <= 0.05, np.abs(yi) <= 0.05):
                    indcart[i,j] = -1
                else:
                    indcart[i,j]=int(np.argwhere(np.logical_and(np.round(Xb,6)==xi,np.round(Yb,6)==yi))[0][0])
        indcart=indcart.astype(int)
        
        imin = np.where(xcart >= self.xmin)[0][0]        # upstream limit of the control volume
        imax = np.where(xcart <= self.xmax)[-1][-1]      # downstream limit of the control volume

        jmin = np.where(ycart >= self.ymin)[0][0]        # right limit of the control volume
        jmax = np.where(ycart <= self.ymax)[-1][-1]      # left limit of the control volume
        
        #
        # Construct longitudinal mesh
        #
        
        #Length
        L0X = 0.35  # Upstream
        L1X = 0.1   # Cylinder
        L2X = 0.75  # Downstream

        dx2, dx2N = fluidfoam.meshdesign.getdzs(L2X, g2X, N2X)
        x2i, dx2, g2X = fluidfoam.meshdesign.getgz(L2X, dx2, N2X)
        dx1 = np.ones(N1X)*L1X/N1X
        x1i = np.linspace(-0.05,0.05,N1X+1)
        dx0, dx0N = fluidfoam.meshdesign.getdzs(L0X, g0X, N0X)
        x0i, dx0, g0X = fluidfoam.meshdesign.getgz(L0X, dx0, N0X)

        deltaX = np.concatenate((dx0, dx1, dx2))
        xp = np.concatenate((x0i-0.4, x1i[1:], x2i[1:]+0.05))

        #
        # Construct transversal mesh
        #
        
        # Length
        L0Y = 0.35  # Right
        L1Y = 0.1   # Cylinder
        L2Y = 0.35  # Left

        dy2, dy2N = fluidfoam.meshdesign.getdzs(L2Y, g2Y, N2Y)
        y2i, dy2, g2Y = fluidfoam.meshdesign.getgz(L2Y, dy2, N2Y)
        dy1 = np.ones(N1Y)*L1Y/N1Y
        y1i = np.linspace(-0.05,0.05,N1Y+1)
        dy0, dy0N = fluidfoam.meshdesign.getdzs(L0Y, g0Y, N0Y)
        y0i, dy0, g0Y = fluidfoam.meshdesign.getgz(L0Y, dy0, N0Y)

        deltaY = np.concatenate((dy0, dy1, dy2))
        yp = np.concatenate((y0i-0.4, y1i[1:], y2i[1:]+0.05))

        #
        # Construct vertical mesh
        #

        # Length
        Lzb = 0.2   # Lower part (water)
        Lz1 = 0.05  # Part (sediment)

        dzb, dzbN = fluidfoam.meshdesign.getdzs(Lzb, gZ, nzb)
        zbi, dzb, gZ = fluidfoam.meshdesign.getgz(Lzb, dzb, nzb)
        dz1, dz1N = fluidfoam.meshdesign.getdzs(Lz1, gZ1, nz1)
        z1i, dz1, gZ1 = fluidfoam.meshdesign.getgz(Lz1, dz1, nz1)

        deltaZ = np.concatenate((dz1, dzb))
        zp= np.concatenate((z1i-Lz1, zbi[1:]))
        
        self.Xb = Xb
        self.Yb = Yb
        self.Zb = Zb
        self.imin = imin
        self.imax = imax
        self.jmin = jmin
        self.jmax = jmax
        self.xcart = xcart
        self.ycart = ycart
        self.ncell = ncell
        self.n2d = n2d
        self.nx = nx
        self.ny = ny
        self.nz = nz
        self.pbed = pbed
        self.pointer = pointer
        self.deltaX = deltaX
        self.deltaY = deltaY
        self.indorig = indorig
        self.indcart = indcart
        self.deltaZ = deltaZ
        self.zp = zp
        
        self.createtime(read_result)
        
    def createtime(self, read_result):
        try:
            proc = subprocess.Popen(["foamListTimes", "-case", self.sol], stdout=subprocess.PIPE)
        except FileNotFoundError:
            print("foamListTimes : command not found")
            print("Do you have load OpenFoam environement?")
            sys.exit(0)
        output = proc.stdout.read()
        tread = output.decode().rstrip().split("\n")
        if len(tread) != 1 :
            tread= tread[:80]
            dt = float(tread[1])-float(tread[0])
            Nt = len(tread)
        else :
            tread = np.arange(0.25,20.25,0.25)
            tread = np.array(tread).astype(str)
            dt = 0.25
            Nt = 80
        k=-1
        for s in tread:
            k=k+1
            s=s.replace(".0","")
            tread[k]=s
            
        time = np.zeros(Nt)
        
        self.time = time
        self.dt = dt
        self.Nt = Nt
        self.tread = tread
        
        self.postProcess(read_result)
          
    def postProcess(self, read_result):
        k = -1
        if not read_result:
            dVuns = np.zeros(self.ncell)
            dV = np.zeros((self.nx, self.ny, self.nz))
            print(np.shape(self.xcart), np.shape(self.ycart), np.shape(dV))
            alphauns = np.zeros((self.ncell, self.Nt))
            alpha = np.zeros((self.nx, self.ny, self.nz, self.Nt))
            aUauns = np.zeros((3, self.ncell, self.Nt))
            aUa = np.zeros((3, self.nx, self.ny, self.nz, self.Nt))

            zbed, dzbed_sur_dt, dVolPhi_sur_dt, VoldPhi_sur_dt = np.zeros((4, self.nx, self.ny, self.Nt))
            phi_dzbed_sur_dt, intdVolPhi_sur_dt, intVolPhi = np.zeros((3, self.Nt))
            intS_PindS, intS2_PindS, intS3_PindS, intSlat_PindS, intSlatin_PindS, intSlatleft_PindS, intSlatright_PindS, intSlatout_PindS, intStop_PindS = np.zeros((9, self.Nt))

            dVuns[:] = fluidfoam.readscalar(self.sol, "constant", "V", verbose=False, precision=13)
            varorig = dVuns[:]
            varorig = varorig[self.pointer]
            dV[:,:,:] = uns2cart(varorig, self.nx, self.ny, self.nz, self.indcart, self.indorig)
            print(np.sum(varorig), np.nansum(dV))
            
            for t in tqdm(self.tread):
                print("Reading time: %s s" % t)
                k = k + 1
                alphauns[:, k] = fluidfoam.readscalar(self.sol, t, "alpha.a", verbose=False, precision=13)
                aUauns[:,:,k] = fluidfoam.readvector(self.sol, t, "alphaUa", verbose=False, precision=13)
                self.time[k] = float(t)
                varorig = alphauns[:,k]
                varorig = varorig[self.pointer]
                alpha[:,:,:,k] = uns2cart(varorig, self.nx, self.ny, self.nz, self.indcart, self.indorig)
                varorig = aUauns[:,:,k]
                varorig = varorig[:,self.pointer]
                print(np.shape(varorig))
                aUa[:,:,:,:,k] = uns2cartvec(varorig, self.nx, self.ny, self.nz, self.indcart, self.indorig)
            
            for i in range(self.imin,self.imax+1):
                for j in range(self.jmin,self.jmax+1):
                    for t in range(self.Nt):
                        if np.isnan(alpha[i,j,:,t]).any():
                            pass
                        else:
                            bedcondi = np.where(alpha[i,j,:,t] <= self.asint)
                            zbed[i, j, t] = self.zp[bedcondi[0][0]]
                            intVolPhi[t] = intVolPhi[t] + np.nansum(alpha[i,j,bedcondi,t]*dV[i,j,bedcondi])
                    dzbed_sur_dt[i, j, :] = ddt('eulerFor', zbed[i, j, :], self.dt)
            
            intdVolPhi_sur_dt = ddt('eulerFor', intVolPhi, self.dt)

            for i in range(self.imin,self.imax+1):
                for j in range(self.jmin,self.jmax+1):
                    for t in range(self.Nt):
                        if np.isnan(alpha[i,j,:,t]).any():
                            pass
                        else:
                            bedcondi = np.where(alpha[i,j,:,t] <= self.asint)
                            bedcondi1 = np.where(alpha[i+1,j,:,t] <= self.asint)
                            if bedcondi[0][0] == 0 :
                                phi_dzbed_sur_dt[t] = phi_dzbed_sur_dt[t] + alpha[i, j, bedcondi[0][0], t]*dzbed_sur_dt[i, j, t]*self.deltaY[j]*self.deltaX[i]
                            else:
                                phi_dzbed_sur_dt[t] = phi_dzbed_sur_dt[t] + (alpha[i, j, bedcondi[0][0], t]*self.deltaZ[bedcondi[0][0]-1]+alpha[i, j, bedcondi[0][0]-1, t]*self.deltaZ[bedcondi[0][0]])/(self.deltaZ[bedcondi[0][0]]+self.deltaZ[bedcondi[0][0]-1])*dzbed_sur_dt[i, j, t]*self.deltaY[j]*self.deltaX[i]
                                intS_PindS[t] = intS_PindS[t] - (aUa[2, i, j, bedcondi[0][0], t]*self.deltaZ[bedcondi[0][0]-1]+aUa[2, i, j, bedcondi[0][0]-1, t]*self.deltaZ[bedcondi[0][0]])/(self.deltaZ[bedcondi[0][0]]+self.deltaZ[bedcondi[0][0]-1])*self.deltaY[j]*self.deltaX[i]
                            if i!=self.imax:
                                dz = (zbed[i+1, j, t] - zbed[i, j, t])
                                match dz:
                                    case dz if dz > 0:
                                        S2 = np.where(np.logical_and(alpha[i,j,:,t] <= self.asint, alpha[i+1,j,:,t] > self.asint))[0]
                                        intS2_PindS[t] = intS2_PindS[t] + np.nansum((aUa[0, i, j, S2, t]*self.deltaX[i+1]+aUa[0, i+1, j, S2, t]*self.deltaX[i])/(self.deltaX[i]+self.deltaX[i+1])*self.deltaY[j]*self.deltaZ[S2])
                                    case dz if dz < 0:
                                        S2 = np.where(np.logical_and(alpha[i,j,:,t] > self.asint, alpha[i+1,j,:,t] <= self.asint))[0]
                                        intS2_PindS[t] = intS2_PindS[t] - np.nansum((aUa[0, i, j, S2, t]*self.deltaX[i+1]+aUa[0, i+1, j, S2, t]*self.deltaX[i])/(self.deltaX[i]+self.deltaX[i+1])*self.deltaY[j]*self.deltaZ[S2])
                        intStop_PindS[t] = intStop_PindS[t] + aUa[2, i, j, -1, t]*self.deltaY[j]*self.deltaX[i]

            for i in range(self.imin,self.imax+1):
                for j in range(self.jmin,self.jmax+1):
                    for t in range(self.Nt):
                        if np.isnan(alpha[i,j,:,t]).any():
                            pass
                        else:
                            bedcondi = np.where(alpha[i,j,:,t] <= self.asint)
                            bedcondi1 = np.where(alpha[i,j+1,:,t] <= self.asint)
                            if j!=self.jmax:
                                dz = (zbed[i, j+1, t] - zbed[i, j, t])
                                match dz:
                                    case dz if dz > 0:
                                        S3 = np.where(np.logical_and(alpha[i,j,:,t] <= self.asint, alpha[i,j+1,:,t] > self.asint))[0]
                                        intS3_PindS[t] = intS3_PindS[t] + np.nansum((aUa[1, i, j, S3, t]*self.deltaY[j+1]+aUa[1, i, j+1, S3, t]*self.deltaY[j])/(self.deltaY[j]+self.deltaY[j+1])*self.deltaX[i]*self.deltaZ[S3])
                                    case dz if dz < 0:
                                        S3 = np.where(np.logical_and(alpha[i,j,:,t] > self.asint, alpha[i,j+1,:,t] <= self.asint))[0]
                                        intS3_PindS[t] = intS3_PindS[t] - np.nansum((aUa[1, i, j, S3, t]*self.deltaY[j+1]+aUa[1, i, j+1, S3, t]*self.deltaY[j])/(self.deltaY[j]+self.deltaY[j+1])*self.deltaX[i]*self.deltaZ[S3])
                        
            for j in range(self.jmin,self.jmax+1):
                for t in range(self.Nt):
                    if np.isnan(alpha[self.imin,j,:,t]).any():
                        pass
                    else:
                        bedcondi = np.where(alpha[self.imin,j,:,t] <= self.asint)
                        for k in range(bedcondi[0][0],self.nz):
                            intSlatin_PindS[t] = intSlatin_PindS[t] - (aUa[0, self.imin, j, k, t]*self.deltaX[self.imin-1]+aUa[0, self.imin-1, j, k, t]*self.deltaX[self.imin])/(self.deltaX[self.imin]+self.deltaX[self.imin-1])*self.deltaY[j]*self.deltaZ[k]

            for j in range(self.jmin,self.jmax+1):
                for t in range(self.Nt):
                    if np.isnan(alpha[self.imax,j,:,t]).any():
                        pass
                    else:
                        bedcondi = np.where(alpha[self.imax,j,:,t] <= self.asint)
                        for k in range(bedcondi[0][0],self.nz):
                            intSlatout_PindS[t] = intSlatout_PindS[t] + (aUa[0, self.imax, j, k, t]*self.deltaX[self.imax+1] + aUa[0, self.imax+1, j, k, t]*self.deltaX[self.imax])/(self.deltaX[self.imax]+self.deltaX[self.imax+1])*self.deltaY[j]*self.deltaZ[k]

            for i in range(self.imin,self.imax+1):
                for t in range(self.Nt):
                    if np.isnan(alpha[i,self.jmin,:,t]).any():
                        pass
                    else:
                        bedcondi = np.where(alpha[i,self.jmin,:,t] <= self.asint)
                        for k in range(bedcondi[0][0],self.nz):
                            intSlatright_PindS[t] = intSlatright_PindS[t] - (aUa[1, i, self.jmin, k, t]*self.deltaY[self.jmin-1]+aUa[1, i, self.jmin-1, k, t]*self.deltaY[self.jmin])/(self.deltaY[self.jmin]+self.deltaY[self.jmin-1])*self.deltaX[i]*self.deltaZ[k]
                        
            for i in range(self.imin,self.imax+1):
                for t in range(self.Nt):
                    if np.isnan(alpha[i,self.jmax,:,t]).any():
                        pass
                    else:
                        bedcondi = np.where(alpha[i,self.jmax,:,t] <= self.asint)
                        for k in range(bedcondi[0][0],self.nz):
                            intSlatleft_PindS[t] = intSlatleft_PindS[t] + (aUa[1, i, self.jmax, k, t]*self.deltaY[self.jmax+1]+aUa[1, i, self.jmax+1, k, t]*self.deltaY[self.jmax])/(self.deltaY[self.jmax]+self.deltaY[self.jmax+1])*self.deltaX[i]*self.deltaZ[k]

            for t in range(self.Nt):
                intSlat_PindS[t] = np.nansum([intSlatin_PindS[t],intSlatout_PindS[t],intSlatright_PindS[t],intSlatleft_PindS[t]])
            
            
            hf = h5py.File(self.solsav+'/read_massBalance'+str(self.asint).replace('.','p')+'.h5', 'w')
            hf.create_dataset('phi_dzbed_sur_dt',data=phi_dzbed_sur_dt)
            hf.create_dataset('intdVolPhi_sur_dt',data=intdVolPhi_sur_dt)
            hf.create_dataset('intS_PindS',data=intS_PindS)
            hf.create_dataset('intS2_PindS',data=intS2_PindS)
            hf.create_dataset('intS3_PindS',data=intS3_PindS)
            hf.create_dataset('intStop_PindS',data=intStop_PindS)
            hf.create_dataset('intSlat_PindS',data=intSlat_PindS)
            hf.create_dataset('intSlatleft_PindS',data=intSlatleft_PindS)
            hf.create_dataset('intSlatright_PindS',data=intSlatright_PindS)
            hf.create_dataset('intSlatin_PindS',data=intSlatin_PindS)
            hf.create_dataset('intSlatout_PindS',data=intSlatout_PindS)
            hf.close()
        else :
            for t in tqdm(self.tread):
                k = k + 1
                self.time[k] = float(t)
            with h5py.File(self.solsav+'/read_massBalance'+str(self.asint).replace('.','p')+'.h5', 'r') as hf:
                intVoldPhi_sur_dt = np.array(hf.get('intVoldPhi_sur_dt'))
                phi_dzbed_sur_dt = np.array(hf.get('phi_dzbed_sur_dt'))
                intdVolPhi_sur_dt = np.array(hf.get('intdVolPhi_sur_dt'))
                intS_PindS = np.array(hf.get('intS_PindS'))
                intS2_PindS = np.array(hf.get('intS2_PindS'))
                intS3_PindS = np.array(hf.get('intS3_PindS'))
                intStop_PindS = np.array(hf.get('intStop_PindS'))
                intSlat_PindS = np.array(hf.get('intSlat_PindS'))
                intSlatleft_PindS = np.array(hf.get('intSlatleft_PindS'))
                intSlatright_PindS = np.array(hf.get('intSlatright_PindS'))
                intSlatin_PindS = np.array(hf.get('intSlatin_PindS'))
                intSlatout_PindS = np.array(hf.get('intSlatout_PindS'))

        # Forward [:-1] Backward [1:] for temporal derivative
        self.phi_dzbed_sur_dt = phi_dzbed_sur_dt[:-1]           # term 1 : bed evolution
        self.intdVolPhi_sur_dt = intdVolPhi_sur_dt[:-1]         # term 2 : storage evolution
        self.intSlat_PindS = intSlat_PindS[:-1]                 # term 3 : lateral flux
        self.intSlatleft_PindS = intSlatleft_PindS[:-1]         # term 3a : lateral flux -> left face
        self.intSlatright_PindS = intSlatright_PindS[:-1]       # term 3b : lateral flux -> right face
        self.intSlatin_PindS = intSlatin_PindS[:-1]             # term 3c : lateral flux -> upstream face
        self.intSlatout_PindS = intSlatout_PindS[:-1]           # term 3d : lateral flux -> downstream face
        self.intS_PindS = intS_PindS[:-1]                       # term 4a : bed flux -> vertical component
        self.intS2_PindS = intS2_PindS[:-1]                     # term 4b : bed flux -> streamwise component
        self.intS3_PindS = intS3_PindS[:-1]                     # term 4c : bed flux -> spanwise component
        self.intStop_PindS = intStop_PindS[:-1]                 # term 5 : top flux

#
# extract the entire domain
#
class sedFoamPostPro(object):
    def __init__(self,path = None ,simu = None,
                 asint = 0.57, asusp = 0.08,
                 rho = 1000, rhos = 2650, 
                 ds = 260e-6, nu = 1.0e-6,  
                 delete_mesh = False,delete_PostProFiles = False, 
                 FolderSaveFiles = 'constant', PostProFilesToDelete = ['alphainterface.h5']):
        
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
        self.postProcess()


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
            
            hf = h5py.File(self.directory + self.FolderSaveFiles +'/mesh.h5', 'w')
            hf.create_dataset('Xb',data=Xb)
            hf.create_dataset('Yb',data=Yb)
            hf.create_dataset('Zb',data=Zb)
            hf.create_dataset('V',data=V)
            hf.create_dataset('dS_bottom',data=dS_bottom)
            hf.create_dataset('dz_slice',data=dz_slice)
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
        self.ncell = ncell
        self.n2d = n2d
        self.nz = nz
        self.pbed = pbed
        self.pointer = pointer
        self.createtime()#Keep unstructured array (to compute profikles with 'get_profiles.py')
    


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
          

    def postProcess(self):
        """
        Compute and write in .h5 file : 
             - zbed : position (in z direction) of the bed at each time step 
               (such that phis < asint) [m]
             - zbedload : position (in z direction) of the bedload layer at each time step
               (such that phis < asusp) [m]
             - phis_bedload : Average fraction of volume fraction in bedload layer 
               (average over depth) [-]
             - phis_susp : Average fraction of volume fraction in suspension layer 
               (average over depth) [-]
             - transport_rate : Integrated over depth the quantity: phis * (velcoity of particles) / (rhos * omega_0 * ds) [-]
             - ustar_simu : Friction velocity at the bed [m/s]
             - transport_rate_Yang_et_Nepf : Transport rate using Yang et Nepf law (2018) [-]
             - error_transport : Error of transport between simulation and transport_rate_Yang_et_Nepf [%]

        """
        k = -1 #Index for the time
        if not os.path.exists(self.directory + self.FolderSaveFiles + '/alphainterface.h5') : 
            # If '/alphainterface.h5' does not exist --> create it
            self.zbed = np.zeros((self.n2d, self.Nt)) #Elevation of the bed
            self.zbedload = np.zeros((self.n2d, self.Nt)) #Elevation of bed load layer
            self.phis_bedload = np.zeros((self.n2d, self.Nt)) #Average value of volume fraction in bedload layer
            self.phis_susp = np.zeros((self.n2d, self.Nt)) #Average value of volume fraction in supsension layer
            self.transport_rate = np.zeros((self.n2d, self.Nt)) #Integrated value of transport rate above the bed
            self.ustar_simu = np.zeros((self.n2d, self.Nt)) #Friction velocity at the bed 
            self.kt_star = np.zeros((self.n2d, self.Nt)) #Dimensionless TKE
            self.transport_rate_Yang_et_Nepf = np.zeros((self.n2d, self.Nt)) #Transport rate using Yang et Nepf law (2018)
            self.error_transport = np.zeros((self.n2d, self.Nt)) #Error in transport rate 

            #Define array of 'ordered' quantities from OF 
            alpha = np.zeros((self.n2d, self.nz, self.Nt))
            U_a = np.zeros((self.n2d, self.nz, self.Nt))
            ustar_simu = np.zeros((self.n2d, self.nz, self.Nt))
            kt_star = np.zeros((self.n2d, self.nz, self.Nt))
            transport_rate_Yang_et_Nepf = np.zeros((self.n2d, self.nz, self.Nt))
            error_transport = np.zeros((self.n2d, self.nz, self.Nt))

            for t in tqdm(self.tread):
                print("Reading time: %s s" % t)
                k = k + 1

                # - Time
                self.time[k] = float(t)

                #Read 'unstructured' data from OF and 'order' it 
                
                
                # - Volume fraction of particles
                alphauns = fluidfoam.readscalar(self.directory , t, "alpha.a", verbose=True, precision=13)
                alpha[:, :, k] = alphauns[self.pointer]
               
               
                # - Velocity of particles (streamwise direction)
                U_auns = fluidfoam.readvector(self.directory , t, "U.a", verbose=True, precision=13)
                U_a[:, :, k] = U_auns[0][self.pointer]
                
                
                # - Stress (Taub) (streamwise direction)
                Taub_uns = fluidfoam.readtensor(self.directory , t, "Taub", verbose=True, precision=13)[0]
                Taua_uns = fluidfoam.readtensor(self.directory , t, "Taua", verbose=True, precision=13)[0]
                ustar_simu[:,:,k] = np.sqrt(np.abs(Taub_uns[self.pointer] + Taua_uns[self.pointer])/self.rho)
                

                # - SGS TKE (averaged in time)
                if os.path.exists(self.directory + t +'/k.bMean') : 
                    k_SGS = fluidfoam.readscalar(self.directory , t, "k.bMean", verbose=True, precision=13)
                else : 
                    k_SGS = np.zeros(len(alphauns))

                # - Resolved TKE (averaged in time)
                if os.path.exists(self.directory + t +'/U.bMean') : 
                    U_bbar = fluidfoam.readvector(self.directory , t, "U.bMean", verbose=True, precision=13)
                    UUbar = fluidfoam.readscalar(self.directory , t, "UUMean", verbose=True, precision=13)
                    VVbar = fluidfoam.readscalar(self.directory , t, "VVMean", verbose=True, precision=13)
                    WWbar = fluidfoam.readscalar(self.directory , t, "WWMean", verbose=True, precision=13)

                else : 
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
                kt_star_uns = k_tot / ((self.rhos / self.rho) * self.g * self.ds)
                kt_star[:,:,k] = kt_star_uns[self.pointer]
                
            #Compute and get the attributes
            for i in range(self.n2d):
                for t in range(self.Nt):
                    if np.isnan(alpha[i,:, t]).any():
                        pass
                    else:
                        ## -- ##
                        bedcondi = np.min(np.where(alpha[i, :, t] <= self.asint)[0])
                        self.zbed[i, t] = self.Zb[i,bedcondi]
                        
                        ## -- ##
                        bedloadcondi = np.min(np.where(alpha[i, :, t] <= self.asusp)[0])
                        self.zbedload[i,t] = self.Zb[i,bedloadcondi]

                        ## -- ##
                        self.phis_bedload[i,t] = (np.sum(self.V[i, :] * alpha[i, :, t],
                                                        where=np.logical_and(self.Zb[i, :] <= self.zbedload[i,t],
                                                                        self.Zb[i, :] >= self.zbed[i,t]))
                                                        / np.sum(self.V[i, :],
                                                        where=np.logical_and(self.Zb[i, :] <= self.zbedload[i,t],
                                                                        self.Zb[i, :] >= self.zbed[i,t])))


                        ## -- ##
                        self.phis_susp[i,t] = (np.sum(self.V[i, :] * alpha[i, :, t],
                                                        where=self.Zb[i, :] > self.zbedload[i,t])
                                                        / np.sum(self.V[i, :],
                                                        where=self.Zb[i, :] > self.zbedload[i,t])
                                                )
                        ## -- ##
                        #Velocity of a particle in a fluid at rest
                        s = self.rhos / self.rho
                        omega_0 = (np.sqrt((2/3) + (36 * self.nu ** 2)/((s-1) * self.g * self.ds**3)) - np.sqrt((36*self.nu**2)/((s-1) * self.g * self.ds**3))) * np.sqrt((s-1) * self.g* self.ds)
                        self.transport_rate[i,t] = (np.sum(alpha[i,:,t] * U_a[i,:,t] * self.dz_slice[:],
                                                where = np.logical_and(self.Zb[i, :] > self.zbed[i,t],self.Zb[i,:] < self.zbedload[i,t])
                                                )) / (self.rhos * omega_0 * self.ds)



                        ## -- ##
                        self.ustar_simu[i,t] = ustar_simu[i,bedloadcondi,t]

                        ## -- ##  
                        self.kt_star[i,t] = (np.sum(kt_star[i,:,t] * self.dz_slice[:],
                                                where = self.Zb[i, :] > self.zbed[i,t]
                                                )) / (np.sum(self.dz_slice[:],
                                                where = self.Zb[i, :] > self.zbed[i,t]
                                                ))
                        #Yang et Nepf law
                        if self.kt_star[i,t] == 0 : 
                            self.transport_rate_Yang_et_Nepf[i,t] = 0

                        elif self.kt_star[i,t] < 0.95  : 
                            self.transport_rate_Yang_et_Nepf[i,t] = 2.15 * np.exp(-2.06 /self.kt_star[i,t] )
                        
                        elif np.logical_and(self.kt_star[i,t] >= 0.95,self.kt_star[i,t] < 2.74 ) : 
                            self.transport_rate_Yang_et_Nepf[i,t] = 0.27 * (self.kt_star[i,t])**3
                        
                        else : 
                            self.transport_rate_Yang_et_Nepf[i,t] = np.nan 


                        ## -- ##
                        self.error_transport[i,t] = (np.abs(self.transport_rate[i,t] - self.transport_rate_Yang_et_Nepf[i,t]) 
                            / self.transport_rate_Yang_et_Nepf[i,t]) * 100

                      
                            
            hf = h5py.File(self.directory + self.FolderSaveFiles+'/alphainterface.h5', 'w')
            hf.create_dataset('zbed',data=self.zbed)
            hf.create_dataset('zbedload',data=self.zbedload)
            hf.create_dataset('phis_bedload',data=self.phis_bedload)
            hf.create_dataset('phis_susp',data=self.phis_susp)
            hf.create_dataset('transport_rate',data=self.transport_rate)
            hf.create_dataset('ustar_simu',data=self.ustar_simu)
            hf.create_dataset('kt_star',data=self.kt_star)
            hf.create_dataset('transport_rate_Yang_et_Nepf',data=self.transport_rate_Yang_et_Nepf)
            hf.create_dataset('error_transport',data=self.error_transport)
            hf.close()
        else :
            # If '/alphainterface.h5' exists --> read it
            for t in tqdm(self.tread):
                print("\n Reading time: %s s" % t)
                k = k + 1
                self.time[k] = float(t)
            with h5py.File(self.directory + self.FolderSaveFiles + '/alphainterface.h5', 'r') as hf:
                self.zbed = np.array(hf.get('zbed'))
                self.zbedload = np.array(hf.get('zbedload'))
                self.phis_bedload = np.array(hf.get('phis_bedload'))
                self.phis_susp = np.array(hf.get('phis_susp'))
                self.transport_rate = np.array(hf.get('transport_rate'))
                self.ustar_simu = np.array(hf.get('ustar_simu'))
                self.kt_star = np.array(hf.get('kt_star'))
                self.transport_rate_Yang_et_Nepf = np.array(hf.get('transport_rate_Yang_et_Nepf'))
                self.error_transport = np.array(hf.get('error_transport'))

            #hf.close()
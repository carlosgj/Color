import logging
import numpy as np
from matplotlib import pyplot as plt
import sys
import h5py
from scipy.optimize import minimize
import matplotlib
matplotlib.use('qtagg')

fname = sys.argv[1]

#Load CMF
cmf = np.loadtxt('CIE_xyz_1931_2deg.csv', delimiter=',')
cmfWls = cmf[:,0].T

#Load spectral locus
specLoc = np.loadtxt('CIE_cc_1931_2deg.csv', delimiter=',')

with h5py.File(fname, 'r') as fob:
    specWls = fob['wavelengths'][...]
    specData = fob['dark_subtracted'][...]


#Resample spectrum wls to CMF
cieData = np.interp(cmfWls, specWls, specData)

myXYZ = np.sum(cieData[:, np.newaxis] * cmf[:,1:], axis=0)
den = np.sum(myXYZ)
if den != 0.:
    myXYZ /= den

print("CIE XYZ:", myXYZ)


XYZtoRGB = np.array([[ 3.2404542, -1.5371385, -0.4985314],
                     [-0.9692660,  1.8760108,  0.0415560],
                     [ 0.0556434, -0.2040259,  1.0572252]])

myx = myXYZ[0]/np.sum(myXYZ)
myy = myXYZ[1]/np.sum(myXYZ)

print("CIE xyY:", myx, myy, myXYZ[1])

#Find closest color temperature
def Ttoxy(T):
    ret = np.array([np.nan, np.nan])
    if T < 1667:
        return ret
    if T > 25000:
        return ret
    if T < 4000:
        ret[0] = -0.2661239*(1E9/T**3)-0.2343589*(1E6/T**2)+0.8776956*(1E3/T)+0.179910
    else:
        ret[0] = -3.0258469*(1E9/T**3)+2.1070379*(1E6/T**2)+0.2226347*(1E3/T)+0.240390
    xc = ret[0]
    if T < 2222:
        ret[1] = -1.1063814*xc**3 - 1.34811020*xc**2 + 2.18555832*xc - 0.20219683
    elif T < 4000:
        ret[1] = -0.9549476*xc**3 - 1.37418593*xc**2 + 2.09137015*xc - 0.16748867
    else:
        ret[1] = 3.0817580*xc**3 - 5.87338670*xc**2 + 3.75112997*xc - 0.37001483
    return ret


def costFunc(candidateCT, measuredxy):
    candxy = Ttoxy(candidateCT)
    dist = np.sqrt((measuredxy[0]-candxy[0])**2 + (measuredxy[1]-candxy[1])**2)
    return dist

res = minimize(costFunc, 3000, args=([myx, myy]))
if res.success:
    nearestCT = res.x[0]
    print(f"Closest color temperature: {nearestCT:.1f} K")
    nearestCTdist = res.fun
    print(f"Off-Planckian-locus distance: {nearestCTdist:.3f}")

fig, axs = plt.subplots(2, 2)

ax = axs[0,0]
ax.plot(specWls, specData, label="Original")
ax.plot(cmfWls, cieData, label="Resampled")
ax.legend()
ax.set_title("Spectra")

ax = axs[0,1]
ax.plot(cmfWls, cmf[:,1], color='red')
ax.plot(cmfWls, cmf[:,2], color='green')
ax.plot(cmfWls, cmf[:,3], color='blue')
ax.set_title("Color Matching F'ns")


ax = axs[1,0]
xs = np.linspace(0, 1, 500)
ys = np.linspace(0, 1, 500)

#Plot color space
xygamut = np.zeros((500, 500, 3))
for i, x in enumerate(xs):
    for j, y in enumerate(ys):
        if y == 0:
            rgb = np.array([np.nan, np.nan, np.nan])
        else:
            Y = 1.0
            X = (Y/y)*x
            Z = (Y/y)*(1-x-y)
            XYZ = np.array([[X, Y, Z]]).T
            rgb = XYZtoRGB @ XYZ
            rgb = (rgb.T)[0]
        xygamut[j, i] = rgb

im = ax.imshow(xygamut, origin='lower', extent=(0, 1, 0, 1))
specLoc = np.append(specLoc, [specLoc[0]], axis=0)
ax.plot(specLoc[:,1], specLoc[:,2], color='black')

#Plot Planckian locus

T = np.linspace(1000, 11000, 101)
pl = [Ttoxy(t) for t in T]
pl = np.array(pl)
ax.plot(pl[:,0], pl[:,1], color='black')
ax.scatter(pl[::10,0], pl[::10,1], color='black', marker='.')

ax.plot(myx, myy, color='black', marker='x')

plt.colorbar(im)

plt.show()

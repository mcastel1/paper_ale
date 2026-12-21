import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from skimage.measure import marching_cubes

# 1. sample f(x, y, z) on a regular grid

# 1.1 create a regular grid
n = 8
x = np.linspace(-2, 2, n)
y = np.linspace(-2, 2, n)
z = np.linspace(-2, 2, n)
X, Y, Z = np.meshgrid(x, y, z, indexing="ij")   # 'ij' so axes match (x, y, z)

'''
the function of which the contour plots will be used
'''
def f(x, y, z):
    return x**2+y**2+0.3*z**3 - 0.5 * np.cos(2*np.pi*x)

'''
`F` are the values of the function on the grid `X`, `Y`, `Z`
F = [
[
    [F_000, F_001, ...],
    [F_010, F_011, ...],
    ...
],
[
    [F_100, F_101, ...],
    [F_110, F_111, ...],
    ...
],
...
]

'''
F = f(X, Y, Z)    # example function

print(f'F = {F}')


 # value of `f` for the contour plots: f(x,y,z) = level
f_0 = 1.0                                    

# Extract the isosurface (vertices are returned in index units → rescale with spacing)
verts, faces, normals, values = marching_cubes(
    F, level=f_0,
    spacing=(x[1] - x[0], y[1] - y[0], z[1] - z[0])
)
verts += np.array([x[0], y[0], z[0]])           # shift to physical coordinates

# Plot
fig = plt.figure(figsize=(6, 6))
ax = fig.add_subplot(projection="3d")

# ax.plot_trisurf(verts[:, 0], verts[:, 1], faces, verts[:, 2],
                # cmap="viridis", linewidth=1, alpha=1, antialiased=True)
ax.add_collection3d(Poly3DCollection(verts[faces], alpha=0.7, edgecolor="black", lw=0.5))

ax.set(xlim=(x[0], x[-1]), ylim=(y[0], y[-1]), zlim=(z[0], z[-1]),
       xlabel="x", ylabel="y", zlabel="z")
ax.set_box_aspect((1, 1, 1))
plt.show()
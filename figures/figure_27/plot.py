import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from skimage.measure import marching_cubes

# Plot
fig = plt.figure(figsize=(6, 6))
ax = fig.add_subplot(projection="3d")


# 1. sample f(x, y, z) on a regular grid

# 1.1 create a regular grid
n = 32
x = np.linspace(-2, 2, n)
y = np.linspace(-2, 2, n)
z = np.linspace(-2, 2, n)

dx = x[1] - x[0]
dy = y[1] - y[0]
dz = z[1] - z[0]
X, Y, Z = np.meshgrid(x, y, z, indexing="ij")   # 'ij' so axes match (x, y, z)

'''
the function of which the contour plots will be used
'''
def f(x, y, z):

    a=1.0
    b=0.5   
    c=2.0

    return x**2/a**2 + y**2/b**2 +z**2/c**2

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

'''
Extract the isosurface (vertices are returned in index units → rescale with spacing)
`vertices` are the coordinates of the vertices of the triangiulation 
vertices = [
    [v_0_x, v_0_y, v_0_z],
    [v_1_x, v_1_y, v_1_z],
    ...
]

faces is an array in which each entry correspond to one mesh facet: each entry of `faces` contains the collection of the indices in `vertices` of the vertices of the facet
faces = [
    [id_0_0, id_0_1, id_0_2],
    [id_1_0, id_1_1, id_1_2],
    ...
] 
'''

vertices, faces, normals, values = marching_cubes(
    F, level=f_0,
    spacing=(dx, dy, dz)
)
vertices += np.array([x[0], y[0], z[0]])           # shift to physical coordinates


# ax.plot_trisurf(verts[:, 0], verts[:, 1], faces, verts[:, 2],
                # cmap="viridis", linewidth=1, alpha=1, antialiased=True)
ax.add_collection3d(Poly3DCollection(vertices[faces], alpha=0.7, edgecolor="black", lw=0.5))

ax.set(xlim=(x[0], x[-1]), ylim=(y[0], y[-1]), zlim=(z[0], z[-1]),
       xlabel="x", ylabel="y", zlabel="z")
ax.set_box_aspect((1, 1, 1))
plt.show()
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import os
import pandas as pd
import shutil
import sys
import ultraplot as pplt
import warnings

import graphics.utils as gr
import graphics.vector_plot as vec
import input_output.utils as io
import preambles.utils as pre
import system.paths as paths
import system.utils as sys_utils


'''
to copy figure parameters to finite_elements

    cp figures/figure_28/mesh_parameters.csv ~/Documents/finite_elements/generate_mesh/3d/box/ball/mesh_parameters.csv 
    cp figures/figure_28/solution_parameters.csv ~/Documents/finite_elements/dynamics/channel_with_cylinder_flat_cn/parameters_bc_box_ball.csv 
'''

# clean up the cache directory and create a new one
cache_dir = os.path.expanduser("~/.matplotlib/tex.cache")
shutil.rmtree(cache_dir, ignore_errors=True)
os.makedirs(cache_dir, exist_ok=True)

warnings.filterwarnings("ignore", message=".*Z contains NaN values.*", category=UserWarning)

'''
# 1. read data from local folder 
path = os.path.dirname( os.path.abspath(__file__))
solution_path = os.path.join(os.path.dirname( os.path.abspath(__file__)), "solution")
snapshot_path = os.path.join(solution_path, 'snapshots/csv/')
solution_parameters = io.read_parameters_from_csv_file('solution_parameters.csv')
'''

# 2 read data from external folder
path = '/Users/michelecastellana/Documents/finite_elements/dynamics/channel_with_cylinder_flat_cn'
solution_path = os.path.join(path, "solution")
snapshot_path = os.path.join(solution_path, 'snapshots/csv')
mesh_path = "/Users/michelecastellana/Documents/finite_elements/generate_mesh/3d/box/ball/solution"
solution_parameters = io.read_parameters_from_csv_file(os.path.join(path, 'parameters_bc_box_ball.csv'))


parameters = io.read_parameters_from_csv_file(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "parameters.csv")
)
mesh_parameters = io.read_parameters_from_csv_file(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "mesh_parameters.csv")
)


if parameters['interactive']:
    matplotlib.use("macosx")   # or "QtAgg" / "TkAgg"
else:
    matplotlib.use("Agg")

figure_path = os.path.join(os.path.dirname(
    os.path.abspath(__file__)), parameters['figure_name'])


preamble = pre.figure_preamble([
            paths.definitions_path, 
            paths.latex_module_definitions_path,
            paths.ale_definitions_path,
            os.path.join(os.path.dirname(os.path.abspath(__file__)), 
            '../../definitions.tex')
        ])

pplt.rc['grid'] = False  # disables default gridlines


plt.rcParams.update({
    "pgf.texsystem": "pdflatex",
    "pgf.preamble": preamble,
    "text.usetex": True,
    "text.latex.preamble": preamble,
})

snapshot_min, snapshot_max = sys_utils.n_min_max('sigma_n_12_', snapshot_path)




# Plot
fig = pplt.figure(figsize=np.array(parameters['figure_size']), tight=False)

fig.add_subplot(1, 1, 1, projection="3d", auto_add_to_figure=False)

def plot_snapshot(n, fig, azimuth_altitude):

    data_sigma = pd.read_csv(os.path.join(solution_path, f'snapshots/csv/sigma_n_12_{n}.csv'))

    sigma_min = float(np.min(data_sigma['f']))
    sigma_max = float(np.max(data_sigma['f']))

    if ((parameters['f_0'] < sigma_max) and (parameters['f_0'] > sigma_min)) is False:
         print(f'Error: min and max of field do not bracket f_0!!')
         sys.exit(1)

    f = (vec.interpolating_function_field(data_sigma))



    # =============
    # surface plot
    # =============

    ax = fig.axes[0]  # Use the existing axis
    ax.set_box_aspect(mesh_parameters['L'])
    gr.empty_panes(ax)
    ax.set_axis_off()

    ax.view_init(elev=azimuth_altitude[1], azim=azimuth_altitude[0])



    gr.contour_plot(f, parameters['f_0'], [0, 0, 0], mesh_parameters['L'], parameters['n_bins'], ax,
                        edgecolor=parameters['edge_color'],
                        facecolor=parameters['face_color'],
                        alpha=parameters['alpha'])


    gr.plot_3d_axes(ax, 
                        [0]*3, 
                        mesh_parameters['L'],
                        axis_origin=parameters['axis_origin'],
                        axis_label=parameters['axis_label'],
                        axis_label_offset=parameters['axis_label_offset'],
                        tick_label_offset=parameters['tick_label_offset'],
                        tick_label_format=parameters['tick_label_format_3d'],
                        tick_length=parameters['tick_length_3d'],
                        minor_tick_length=parameters['minor_tick_length_3d'],
                        n_minor_ticks=parameters['n_minor_ticks_3d'],
                        font_size=parameters['font_size'],
                        line_width=parameters['axis_line_width_3d'],
                        plot_label_position=parameters['plot_label_offset_3d'],
                        plot_label_font_size=parameters['plot_label_font_size']
                        )


if parameters['mode'] == 'figure':

    plot_snapshot(snapshot_max, fig, parameters['azimuth_altitude'])

    if parameters['interactive']:
            plt.show()
    else:
        plt.savefig(figure_path + "_large.pdf")
        os.system(
                    f'magick -density {parameters["compression_density"]} {figure_path}_large.pdf -quality {parameters["compression_quality"]} -compress JPEG {figure_path}.pdf'
            )
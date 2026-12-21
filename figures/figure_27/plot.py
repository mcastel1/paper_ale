'''
this code draws the contour plot of a function of three variables 
'''
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import os
import shutil
import ultraplot as pplt
import warnings

import graphics.utils as gr
import input_output.utils as io
import preambles.utils as pre
import system.paths as paths


# clean up the cache directory and create a new one
cache_dir = os.path.expanduser("~/.matplotlib/tex.cache")
shutil.rmtree(cache_dir, ignore_errors=True)
os.makedirs(cache_dir, exist_ok=True)

warnings.filterwarnings("ignore", message=".*Z contains NaN values.*", category=UserWarning)



parameters = io.read_parameters_from_csv_file(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "parameters.csv")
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



'''
the function of which the contour plots will be used
'''
def f(x, y, z):

    a=1.0
    b=0.5   
    c=2.0

    return (x*y*z)**2/(1+x**2)/b**2 +z**2/c**2


# Plot
fig = pplt.figure(figsize=np.array(parameters['figure_size']), tight=False)

fig.add_subplot(1, 1, 1, projection="3d", auto_add_to_figure=False)

def plot_snapshot(fig, azimuth_altitude):

    
    # =============
    # surface plot
    # =============

    ax = fig.axes[0]  # Use the existing axis
    ax.set_box_aspect((1, 1, 1))
    gr.empty_panes(ax)
    ax.set_axis_off()

    ax.view_init(elev=azimuth_altitude[1], azim=azimuth_altitude[0])



    r = gr.contour_plot(f, parameters['f_0'], parameters['r'], parameters['L'], parameters['n_bins'], ax,
                        edgecolor=parameters['edge_color'],
                        facecolor=parameters['face_color'],
                        alpha=parameters['alpha'])

    # ax.set(xlim=(r[0][0], r[0][-1]), ylim=(r[1][0], r[1][-1]), zlim=(r[2][0], r[2][-1]))



    gr.plot_3d_axes(ax, 
                        parameters['r'], 
                        parameters['L'],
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

    plot_snapshot(fig, parameters['azimuth_altitude'])

    if parameters['interactive']:
            plt.show()
    else:
        plt.savefig(figure_path + "_large.pdf")
        os.system(
                    f'magick -density {parameters["compression_density"]} {figure_path}_large.pdf -quality {parameters["compression_quality"]} -compress JPEG {figure_path}.pdf'
            )
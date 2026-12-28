import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import os
import pandas as pd
import shutil
import sys
import ultraplot as pplt
import warnings

import calculus.utils as cal
import list.column_labels as clab
import constants.utils as const
import graphics.utils as gr
import graphics.vector_plot as vec
import input_output.utils as io
import preambles.utils as pre
import system.paths as paths
import system.utils as sys_utils


'''
to copy files for this figure from abacus do :

    INPUT_PATH="box_ball_3"
    OUTPUT_PATH="/Users/michelecastellana/Documents/work/manuscripts/paper_ale/figures/figure_28/"
    SNAPSHOT_MIN="0"
    SNAPSHOT_MAX="1000000"
    STRIDE="1" 
    cd $OUTPUT_PATH/../
    rm -rf $OUTPUT_PATH/solution $OUTPUT_PATH/mesh
    mkdir -p $OUTPUT_PATH/solution/snapshots/mesh $OUTPUT_PATH/mesh/solution/

    ./copy_from_abacus.sh $INPUT_PATH/solution/snapshots/csv 'sigma_n_12_*' 'v_n_*' $OUTPUT_PATH $SNAPSHOT_MIN $SNAPSHOT_MAX $STRIDE; 

    mv $OUTPUT_PATH/$INPUT_PATH/solution $OUTPUT_PATH/
    cp -r $OUTPUT_PATH/$INPUT_PATH/solution/snapshots/csv $OUTPUT_PATH/solution/snapshots/
    rm -rf $OUTPUT_PATH/$INPUT_PATH/

    rsync -avr mcastel1@abacus:$INPUT_PATH/mesh/solution $OUTPUT_PATH/mesh
    rsync -avr mcastel1@abacus:$INPUT_PATH/solution/solution_metadata.csv $OUTPUT_PATH/solution
    rsync -avr mcastel1@abacus:$INPUT_PATH/solution/data.csv $OUTPUT_PATH/solution


to copy figure parameters to finite_elements

    cp figures/figure_28/mesh_parameters.csv ~/Documents/finite_elements/generate_mesh/3d/box/ball/mesh_parameters.csv 
    cp figures/figure_28/solution_parameters.csv ~/Documents/finite_elements/dynamics/channel_with_cylinder_flat_cn/parameters_bc_box_ball.csv 
'''

# clean up the cache directory and create a new one
cache_dir = os.path.expanduser("~/.matplotlib/tex.cache")
shutil.rmtree(cache_dir, ignore_errors=True)
os.makedirs(cache_dir, exist_ok=True)

warnings.filterwarnings("ignore", message=".*Z contains NaN values.*", category=UserWarning)


# 1. read data from local folder 
path = os.path.dirname( os.path.abspath(__file__))
mesh_path = os.path.join(path, "mesh/solution")

'''
# 2 read data from external folder
path = '/Users/michelecastellana/Documents/finite_elements/dynamics/channel_with_cylinder_flat_cn'
mesh_path = "/Users/michelecastellana/Documents/finite_elements/generate_mesh/3d/box/ball/solution"
solution_parameters = io.read_parameters_from_csv_file(os.path.join(path, 'parameters_bc_box_ball.csv'))
'''

solution_path = os.path.join(path, "solution")
snapshot_path = os.path.join(solution_path, 'snapshots')
snapshot_csv_path = os.path.join(solution_path, 'snapshots/csv/')





solution_parameters = io.read_parameters_from_csv_file(os.path.join(solution_path,'solution_metadata.csv'))
mesh_parameters = io.read_parameters_from_csv_file(os.path.join(mesh_path, "mesh_metadata.csv"))


parameters = io.read_parameters_from_csv_file(os.path.join(os.path.dirname(os.path.abspath(__file__)), "parameters.csv"))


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

snapshot_min, snapshot_max = sys_utils.n_min_max('sigma_n_12_', snapshot_csv_path)

# reference coordinates of mesh vertices
data_vertices = pd.read_csv(os.path.join(mesh_path, "vertices.csv")).set_index('id')

# load the data on the tetrahedra of the mesh: each tetrahedron is a list of four vertex labels, labelled as in `data_vertices`: these vertices delimit the tetrahedron
data_tetrahedra = pd.read_csv(os.path.join(mesh_path, "tetrahedra.csv"))

tetrahedra_coordinates = []
for i in range(len(data_tetrahedra)):
    
    p_1_tag = data_tetrahedra['p_1'][i]
    p_2_tag = data_tetrahedra['p_2'][i]
    p_3_tag = data_tetrahedra['p_3'][i]
    p_4_tag = data_tetrahedra['p_4'][i]

    tetrahedra_coordinates.append([
        [data_vertices[':0'][p_1_tag], data_vertices[':1'][p_1_tag], data_vertices[':2'][p_1_tag]], 
        [data_vertices[':0'][p_2_tag], data_vertices[':1'][p_2_tag], data_vertices[':2'][p_2_tag]],
        [data_vertices[':0'][p_3_tag], data_vertices[':1'][p_3_tag], data_vertices[':2'][p_3_tag]],
        [data_vertices[':0'][p_4_tag], data_vertices[':1'][p_4_tag], data_vertices[':2'][p_4_tag]]
        ])

tetrahedra_coordinates = np.array(tetrahedra_coordinates)

tetrahedron_start = []
tetrahedron_end = []
for tetrahedron in tetrahedra_coordinates:      
    for a, b in const.tetrahedron_edge_pairs:
        tetrahedron_start.append(tetrahedron[a])
        tetrahedron_end.append(tetrahedron[b])

tetrahedron_start = np.array(tetrahedron_start)                 
tetrahedron_end   = np.array(tetrahedron_end)

tetrahedron_edge_data_frame = pd.DataFrame({
        clab.label_start_x_column: tetrahedron_start[:, 0],
        clab.label_start_y_column: tetrahedron_start[:, 1],
        clab.label_start_z_column: tetrahedron_start[:, 2],
        clab.label_end_x_column:   tetrahedron_end[:, 0],
        clab.label_end_y_column:   tetrahedron_end[:, 1],
        clab.label_end_z_column:   tetrahedron_end[:, 2],
    })


# Plot
fig = pplt.figure(figsize=np.array(parameters['figure_size']), 
                left=parameters['figure_margin'][0][0],
                right=parameters['figure_margin'][0][1],
                bottom=parameters['figure_margin'][1][1],
                top=parameters['figure_margin'][1][0],
                wspace=parameters['wspace'],
                hspace=parameters['hspace'],
                tight=False,
                share=False
                )

if parameters['mode'] == 'animation':
    # I am plotting the animation -> select min and max as the global min and max across files

    # v
    # CHANGE the frist `snapshot_max` here
    norm_v_min_max = cal.min_max_interpolated_vector_field(snapshot_max,
                                          snapshot_max, parameters['frame_stride'],
                                          snapshot_csv_path, 'v_n_',
                                          parameters['n_bins_v'],
                                          [[0] * 3, mesh_parameters['L']]
                                          )

fig.add_subplot(2, 1, 1, projection="3d", auto_add_to_figure=False)
fig.add_subplot(2, 1, 2, projection="3d", auto_add_to_figure=False)

v_colorbar_axis = fig.add_axes([parameters['v_colorbar_position'][0],
                                parameters['v_colorbar_position'][1],
                                parameters['v_colorbar_size'][0],
                                parameters['v_colorbar_size'][1]])

v_colorbar = None


def plot_snapshot(n, fig, azimuth_altitude):

    global v_colorbar

    # boundaries of the points in `data_vertices`
    min_max = [[min(data_vertices[":0"]),max(data_vertices[":0"])],[min(data_vertices[":1"]),max(data_vertices[":1"])],[min(data_vertices[":2"]),max(data_vertices[":2"])]]

    data_v = pd.read_csv(os.path.join(snapshot_csv_path, f'v_n_{n}.csv'))
    data_sigma = pd.read_csv(os.path.join(solution_path, f'snapshots/csv/sigma_n_12_{n}.csv'))

    sigma_min = float(np.min(data_sigma['f']))
    sigma_max = float(np.max(data_sigma['f']))
    
    if ((parameters['f_0'] < sigma_max) and (parameters['f_0'] > sigma_min)) is False:
         print(f'Error: min and max of field do not bracket f_0!!\n f_min = {sigma_min}, f_max = {sigma_max}, f_0 = {parameters["f_0"]
         }')
         sys.exit(1)

    f = vec.interpolating_function_field(data_sigma)

    X, V, grid_norm_v, _, _, _ = vec.interpolate_vector_field(
        data_v,
        [min_max[0][0], min_max[1][0], min_max[2][0]],
        [min_max[0][1] - min_max[0][0], min_max[1][1]-min_max[1][0], min_max[2][1]-min_max[2][0]],
        parameters['n_bins_v']
    )

    norm_v_min_max = [np.nanmin(grid_norm_v), np.nanmax(grid_norm_v)]


    # =============
    # sigma plot
    # =============

    ax = fig.axes[0]  # Use the existing axis
    ax.set_box_aspect(mesh_parameters['L'])
    gr.empty_panes(ax)
    ax.set_axis_off()

    ax.view_init(elev=azimuth_altitude[1], azim=azimuth_altitude[0])


    # 1. make contour plot wrt f_0
    gr.contour_plot(f, parameters['f_0'], [0, 0, 0], mesh_parameters['L'], parameters['n_bins'], ax,
                        edgecolor=parameters['edge_color'],
                        facecolor=parameters['face_color'],
                        alpha=parameters['alpha_f'])

    # 2. make contour plot wrt (min+max)/2
    # gr.contour_plot(f, (sigma_min+sigma_max)/2, [0, 0, 0], mesh_parameters['L'], parameters['n_bins'], ax,
    #                     edgecolor=parameters['edge_color'],
    #                     facecolor=parameters['face_color'],
    #                     alpha=parameters['alpha_f'])

    # plot the tetrahedron mesh of surface in the current configuration
    gr.plot_mesh(ax, tetrahedron_edge_data_frame, parameters['mesh_line_width'], parameters['mesh_color'], parameters['alpha_mesh'])

    gr.plot_3d_axes(ax, 
                        [0]*3, 
                        mesh_parameters['L'],
                        axis_origin=parameters['axis_origin'],
                        axis_label=parameters['axis_label'],
                        axis_label_offset=parameters['axis_label_offset'],
                        tick_label_offset=parameters['tick_label_offset'],
                        tick_label_format=parameters['tick_label_format_3d'],
                        tick_length=parameters['tick_length'],
                        minor_tick_length=parameters['minor_tick_length'],
                        n_minor_ticks=parameters['n_minor_ticks_3d'],
                        font_size=parameters['font_size'],
                        line_width=parameters['axis_line_width_3d'],
                        plot_label_position=parameters['plot_label_offset_3d'],
                        plot_label_font_size=parameters['plot_label_font_size']
                        )


    # =============
    # v plot
    # =============

    ax = fig.axes[1]  # Use the existing axis
    ax.set_box_aspect(mesh_parameters['L'])
    gr.empty_panes(ax)
    ax.set_axis_off()

    ax.view_init(elev=azimuth_altitude[1], azim=azimuth_altitude[0])



    # plot the tetrahedron mesh of surface in the current configuration
    gr.plot_mesh(ax, tetrahedron_edge_data_frame, parameters['mesh_line_width'], parameters['mesh_color'], parameters['alpha_mesh'])

    # plot velocity of fluid
    vec.plot_3d_vector_field(ax, X, V,
                             parameters['shaft_length'],
                             parameters['head_over_shaft_length'],
                             parameters['arrow_head_angle'],
                             parameters['arrow_line_width'],
                             color='color_from_map',
                             threshold_arrow_length=parameters['threshold_arrow_length'])

    if v_colorbar is None:

        # first frame: create with real data, axis already positioned by ProPlot
        v_colorbar, _ = gr.cb.make_colorbar(fig, grid_norm_v, norm_v_min_max[0], norm_v_min_max[1],
                        parameters['v_colorbar_position'], parameters['v_colorbar_size'],
                        label_pad=parameters['colorbar_label_offset'],
                        label=parameters['v_colorbar_axis_label'],
                        font_size=parameters['color_map_font_size'],
                        tick_label_offset=parameters['v_colorbar_tick_label_offset'],
                        tick_length=parameters['v_colorbar_tick_length'],
                        axis=v_colorbar_axis
                        )

    gr.plot_3d_axes(ax, 
                        [0]*3, 
                        mesh_parameters['L'],
                        axis_origin=parameters['axis_origin'],
                        axis_label=parameters['axis_label'],
                        axis_label_offset=parameters['axis_label_offset'],
                        tick_label_offset=parameters['tick_label_offset'],
                        tick_label_format=parameters['tick_label_format_3d'],
                        tick_length=parameters['tick_length'],
                        minor_tick_length=parameters['minor_tick_length'],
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
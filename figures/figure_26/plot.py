import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import os
import pandas as pd
import re
import ultraplot as pplt
import shutil
import warnings

import calculus.utils as cal
import constants.utils as const
import input_output.utils as io
import graphics.vector_plot as vec
import graphics.utils as gr
import list.column_labels as clab
import preambles.utils as pre
import system.paths as paths
import system.utils as sys_utils
import graphics.vector_plot as vp

'''
to copy files for this figure from abacus do :

    INPUT_PATH="rigid_obstacle_mon_3d_free_1"
    OUTPUT_PATH="/Users/michelecastellana/Documents/work/manuscripts/paper_ale/figures/figure_26/"
    SNAPSHOT_MIN="0"
    SNAPSHOT_MAX="1000000"
    STRIDE="1" 
    cd $OUTPUT_PATH/../
    rm -rf $OUTPUT_PATH/solution $OUTPUT_PATH/mesh
    mkdir -p $OUTPUT_PATH/solution/snapshots/mesh $OUTPUT_PATH/mesh/solution/

    ./copy_from_abacus.sh $INPUT_PATH/solution/snapshots/csv 'def_v_n_*' 'u_n_*'   'theta_n_*' 'line_mesh_n_*' $OUTPUT_PATH $SNAPSHOT_MIN $SNAPSHOT_MAX $STRIDE; 

    mv $OUTPUT_PATH/$INPUT_PATH/solution $OUTPUT_PATH/
    cp -r $OUTPUT_PATH/$INPUT_PATH/solution/snapshots/csv $OUTPUT_PATH/solution/snapshots/
    rm -rf $OUTPUT_PATH/$INPUT_PATH/

    rsync -avr mcastel1@abacus:$INPUT_PATH/solution/snapshots/mesh $OUTPUT_PATH/solution/snapshots/
    rsync -avr mcastel1@abacus:$INPUT_PATH/mesh/mesh_parameters.csv $OUTPUT_PATH
    rsync -avr mcastel1@abacus:$INPUT_PATH/solution/solution_metadata.csv $OUTPUT_PATH/solution
    rsync -avr mcastel1@abacus:$INPUT_PATH/solution/data.csv $OUTPUT_PATH/solution
    rsync -avr mcastel1@abacus:$INPUT_PATH/mesh/solution/mesh_metadata.csv $OUTPUT_PATH/mesh/solution/

to copy parameters to reproduce this figure to finite_elements do: 

    cp ~/Documents/work/manuscripts/paper_ale/figures/figure_26/mesh_parameters.csv ~/Documents/finite_elements/generate_mesh/3d/box/surface/mesh_parameters.csv
    cp ~/Documents/work/manuscripts/paper_ale/figures/figure_26/mesh/mesh.obj ~/Documents/finite_elements/generate_mesh/3d/box/surface/ 
    cp ~/Documents/work/manuscripts/paper_ale/figures/figure_26/solution_parameters.csv ~/Documents/finite_elements/fluid_structure_interaction/rigid_obstacle/monolithic/3d/parameters_bc_box_surface.csv
'''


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



# 1. read data from local folder 
path = os.path.dirname( os.path.abspath(__file__))
mesh_path = os.path.join(path, 'mesh')
mesh_solution_path = os.path.join(mesh_path, 'solution')


'''
# 2 read data from external folder
path = '/Users/michelecastellana/Documents/finite_elements/fluid_structure_interaction/rigid_obstacle/monolithic/3d'
mesh_path = '/Users/michelecastellana/Documents/finite_elements/generate_mesh/3d/box/surface'
'''

solution_path = os.path.join(path, "solution")
snapshot_path = os.path.join(solution_path, 'snapshots')
solution_mesh_path = os.path.join(snapshot_path, "mesh")
snapshot_csv_path = os.path.join(snapshot_path, 'csv')



solution_parameters = io.read_parameters_from_csv_file(os.path.join(solution_path, 'solution_metadata.csv'))
mesh_parameters = io.read_parameters_from_csv_file(os.path.join(mesh_solution_path, "mesh_metadata.csv"))


if parameters['frame_stride'] % solution_parameters['print_out_stride'] != 0:
    
    raise RuntimeError(f'Error: Animation frame stride is not a multiple of print out stride ! \n animation frame stride = {parameters["frame_stride"]} \n print out stride = {solution_parameters["print_out_stride"]} \nAborting...')


figure_path = os.path.join(os.path.dirname(
    os.path.abspath(__file__)), parameters['figure_name'])

fig = pplt.figure(figsize=np.array(parameters['figure_size']),
                  left=parameters['figure_margin'][0][0],
                  right=parameters['figure_margin'][0][1],
                  bottom=parameters['figure_margin'][1][1],
                  top=parameters['figure_margin'][1][0],
                  wspace=parameters['wspace'],
                  hspace=parameters['hspace'])

snapshot_min, snapshot_max = sys_utils.n_min_max('line_mesh_n_', snapshot_csv_path)
snapshot_max = parameters['snapshot_to_plot']

number_of_frames = snapshot_max - snapshot_min + 1

if parameters['mode'] == 'animation':
    # I am plotting the animation -> select min and max as the global min and max across files

    # v
    # 1. determine `norm_v_min_max` across all snapshots
    # norm_v_min_max = cal.min_max_interpolated_vector_field(snapshot_min,
    #                                       snapshot_max, parameters['frame_stride'],
    #                                       snapshot_csv_path, 'def_v_n_',
    #                                       parameters['n_bins_v'],
    #                                       [mesh_parameters['r'], mesh_parameters['L']]
    #   )

    # 2. determine `norm_v_min_max` from last snapshot
    norm_v_min_max = cal.min_max_interpolated_vector_field(snapshot_max,
                                          snapshot_max, parameters['frame_stride'],
                                          snapshot_csv_path, 'def_v_n_',
                                          parameters['n_bins_v'],
                                          [mesh_parameters['r'], mesh_parameters['L']]
                                          )


# create axes
fig.add_subplot(1, 1, 1, projection="3d", auto_add_to_figure=False)

v_colorbar_axis = fig.add_axes([parameters['v_colorbar_position'][0],
                                parameters['v_colorbar_position'][1],
                                parameters['v_colorbar_size'][0],
                                parameters['v_colorbar_size'][1]])


def last_remesh_step(folder, step):
    """Return the largest k <= step such that folder/mesh_n_k exists, or None if there is none."""
    steps = (
        int(m.group(1))
        for name in os.listdir(folder)
        if (m := re.fullmatch(r'mesh_n_(\d+)', name))
    )
    return max((k for k in steps if k <= step), default=None)



v_colorbar = None
# initialize to `None` quantitites needed to plot the mesh
tetrahedron_edge_data_frame_cur = None
surface_tetrahedron_edge_rows = None
box_tetrahedron_edge_rows = None
surface_tetrahedra_ref = None
box_tetrahedra_ref = None

n_last_remeesh = 0

def plot_snapshot(n, fig, azimuth_altitude):

    global v_colorbar, tetrahedron_edge_data_frame_cur, surface_tetrahedron_edge_rows, box_tetrahedron_edge_rows, surface_tetrahedra_ref, box_tetrahedra_ref

    # `n` corresponding to the last remesh
    # n_last_remesh = int(solution_parameters['remesh_stride'] * np.floor(float(n)/solution_parameters['remesh_stride']))
    n_last_remesh = last_remesh_step(solution_mesh_path, n)


    data_u = pd.read_csv(os.path.join(snapshot_csv_path, f'u_n_{n}.csv'))

    mesh_ref_path = os.path.join(snapshot_path, f"mesh/mesh_n_{n_last_remesh}")

    # reference coordinates of mesh vertices
    data_vertices_ref = pd.read_csv(os.path.join(mesh_ref_path, "vertices.csv")).set_index('id')

    
    # build current coordinates of mesh vertices

    # build two a vector field which interpolates the displacement field in data_u_msh
    u_interp = vp.interpolating_function_field(data_u)
    
    data_vertices_cur = data_vertices_ref.copy()
    for id, row in data_vertices_ref.iterrows():

        x_ref = [row[':0'], row[':1'], row[':2']]
    
        data_vertices_cur.loc[id, [':0', ':1', ':2']] = np.add(x_ref,
                                        [float(u_interp[0](x_ref[0], x_ref[1], x_ref[2])), 
                                         float(u_interp[1](x_ref[0], x_ref[1], x_ref[2])), 
                                         float(u_interp[2](x_ref[0], x_ref[1], x_ref[2]))]
                                        ).tolist()

    # load the data on the triangles of the mesh: each triangle is a list of three vertex labels, labelled as in `data_vertices`: these vertices delimit the triangle
    data_triangles_ref = pd.read_csv(os.path.join(mesh_ref_path, "triangles.csv"))

    # load the data on the tetrahedra of the mesh: each tetrahedron is a list of four vertex labels, labelled as in `data_vertices`: these vertices delimit the tetrahedron
    data_tetrahedra_ref = pd.read_csv(os.path.join(mesh_ref_path, "tetrahedra.csv"))

    '''
    triangle_coordinates = [
                            [[p_1_triangle_0_x, p_1_triangle_0_y, p_1_triangle_0_z], ..., [p_3_triangle_0_x, p_3_triangle_0_y, p_3_triangle_0_z]],
                            [[p_1_triangle_1_x, p_1_triangle_1_y, p_1_triangle_1_z], ..., [p_3_triangle_1_x, p_3_triangle_1_y, p_3_triangle_1_z]],
                            ...
                            ]
    '''
    triangle_coordinates_ref = []
    for i in range(len(data_triangles_ref)):
        
        p_1_tag = data_triangles_ref['p_1'][i]
        p_2_tag = data_triangles_ref['p_2'][i]
        p_3_tag = data_triangles_ref['p_3'][i]

        triangle_coordinates_ref.append([
            [data_vertices_ref[':0'][p_1_tag], data_vertices_ref[':1'][p_1_tag], data_vertices_ref[':2'][p_1_tag]], 
            [data_vertices_ref[':0'][p_2_tag], data_vertices_ref[':1'][p_2_tag], data_vertices_ref[':2'][p_2_tag]],
            [data_vertices_ref[':0'][p_3_tag], data_vertices_ref[':1'][p_3_tag], data_vertices_ref[':2'][p_3_tag]],
            ])

    triangle_coordinates_ref = np.array(triangle_coordinates_ref)

    '''
    tetrahedra_coordinates_cur = [
                            [[p_1_tetrahedron_0_x, p_1_tetrahedron_0_y, p_1_tetrahedron_0_z], ..., [p_4_tetrahedron_0_x, p_4_tetrahedron_0_y, p_4_tetrahedron_0_z]],
                            [[p_1_tetrahedron_1_x, p_1_tetrahedron_1_y, p_1_tetrahedron_1_z], ..., [p_4_tetrahedron_1_x, p_4_tetrahedron_1_y, p_4_tetrahedron_1_z]],
                            ...
                            ]
    '''
    tetrahedra_coordinates_cur = []
    for i in range(len(data_tetrahedra_ref)):
        
        p_1_tag = data_tetrahedra_ref['p_1'][i]
        p_2_tag = data_tetrahedra_ref['p_2'][i]
        p_3_tag = data_tetrahedra_ref['p_3'][i]
        p_4_tag = data_tetrahedra_ref['p_4'][i]

        tetrahedra_coordinates_cur.append([
            [data_vertices_cur[':0'][p_1_tag], data_vertices_cur[':1'][p_1_tag], data_vertices_cur[':2'][p_1_tag]], 
            [data_vertices_cur[':0'][p_2_tag], data_vertices_cur[':1'][p_2_tag], data_vertices_cur[':2'][p_2_tag]],
            [data_vertices_cur[':0'][p_3_tag], data_vertices_cur[':1'][p_3_tag], data_vertices_cur[':2'][p_3_tag]],
            [data_vertices_cur[':0'][p_4_tag], data_vertices_cur[':1'][p_4_tag], data_vertices_cur[':2'][p_4_tag]]
            ])

    tetrahedra_coordinates_cur = np.array(tetrahedra_coordinates_cur)

    '''
    generate `triangle_start` and `triangle_end`

    start = [
        [p_edge_0_start_x, p_edge_0_start_y, p_edge_0_start_z],
        [p_edge_1_start_x, p_edge_1_start_y, p_edge_1_start_z],
        ....
    ]
    end = [
        [p_edge_0_end_x, p_edge_0_end_y, p_edge_0_end_z],
        [p_edge_1_end_x, p_edge_1_end_y, p_edge_1_end_z],
        ....
    ]
    '''

    triangle_start_ref = []
    triangle_end_ref = []
    for triangle_ref in triangle_coordinates_ref:      
        for a, b in const.triangle_edge_pairs:
            triangle_start_ref.append(triangle_ref[a])
            triangle_end_ref.append(triangle_ref[b])

    triangle_start_ref = np.array(triangle_start_ref)                 
    triangle_end_ref   = np.array(triangle_end_ref)

    '''
    generate `triangle_edge_data_frame_ref`, which contains all the edges obtained from `triangle_coordinates_ref` and it has the structure

        p_start_edge_0_x, p_start_edge_0_y, p_start_edge_0_z, p_end_edge_0_x, p_end_edge_0_y, p_end_edge_0_z
        p_start_edge_1_x, p_start_edge_1_y, p_start_edge_1_z, p_end_edge_1_x, p_end_edge_1_y, p_end_edge_1_z
        ...

    '''
    triangle_edge_data_frame_ref = pd.DataFrame({
        clab.label_start_x_column: triangle_start_ref[:, 0],
        clab.label_start_y_column: triangle_start_ref[:, 1],
        clab.label_start_z_column: triangle_start_ref[:, 2],
        clab.label_end_x_column:   triangle_end_ref[:, 0],
        clab.label_end_y_column:   triangle_end_ref[:, 1],
        clab.label_end_z_column:   triangle_end_ref[:, 2],
    })



    '''
    generate `tetrahedron_start_ref` and `tetrahedron_end_ref`

    start = [
        [p_edge_0_start_x, p_edge_0_start_y, p_edge_0_start_z],
        [p_edge_1_start_x, p_edge_1_start_y, p_edge_1_start_z],
        ....
    ]
    end = [
        [p_edge_0_end_x, p_edge_0_end_y, p_edge_0_end_z],
        [p_edge_1_end_x, p_edge_1_end_y, p_edge_1_end_z],
        ....
    ]
    '''

    tetrahedron_start_cur = []
    tetrahedron_end_cur = []
    for tetrahedron in tetrahedra_coordinates_cur:      
        for a, b in const.tetrahedron_edge_pairs:
            tetrahedron_start_cur.append(tetrahedron[a])
            tetrahedron_end_cur.append(tetrahedron[b])

    tetrahedron_start_cur = np.array(tetrahedron_start_cur)                 
    tetrahedron_end_cur   = np.array(tetrahedron_end_cur)

    '''
    generate `tetrahedron_edge_data_frame_cur`, which contains all the edges obtained from `triangle_coordinates` but in the current configuration, and it has the structure

        p_start_edge_0_x, p_start_edge_0_y, p_start_edge_0_z, p_end_edge_0_x, p_end_edge_0_y, p_end_edge_0_z
        p_start_edge_1_x, p_start_edge_1_y, p_start_edge_1_z, p_end_edge_1_x, p_end_edge_1_y, p_end_edge_1_z
        ...

    '''
    tetrahedron_edge_data_frame_cur = pd.DataFrame({
        clab.label_start_x_column: tetrahedron_start_cur[:, 0],
        clab.label_start_y_column: tetrahedron_start_cur[:, 1],
        clab.label_start_z_column: tetrahedron_start_cur[:, 2],
        clab.label_end_x_column:   tetrahedron_end_cur[:, 0],
        clab.label_end_y_column:   tetrahedron_end_cur[:, 1],
        clab.label_end_z_column:   tetrahedron_end_cur[:, 2],
    })


    '''
    `all_triangles_ref` is a list containing all triangles in `data_triangles_ref`
    '''
    # all_triangles_ref = [i for i in range(len(data_triangles_ref))]

    '''
    `surface_triangles_ref` is a list containing  triangles in `data_triangles_ref` which have tag = mesh_parameters['surface_surface_id']
    `box_triangles_ref` is a list containing  triangles in `data_triangles_ref` which have tag = mesh_parameters['box_surface_id']
    '''
    surface_triangles_ref = []
    # box_triangles_ref = []
    for i in range(len(data_triangles_ref)):

        if data_triangles_ref['tag'][i] == mesh_parameters['surface_surface_id']:
            
            surface_triangles_ref.append(i)

        '''
        elif (data_triangles['tag'][i] == mesh_parameters['boundary_le_id']) or (data_triangles['tag'][i] == mesh_parameters['boundary_ri_id']) or (data_triangles['tag'][i] == mesh_parameters['boundary_to_id']) or (data_triangles['tag'][i] == mesh_parameters['boundary_bo_id']) or (data_triangles['tag'][i] == mesh_parameters['boundary_fr_id']) or (data_triangles['tag'][i] == mesh_parameters['boundary_ba_id']):
            
            box_triangles_ref.append(i)
        '''


    '''
    `surface_tetrahedra_ref` is a list containing  tetrahedra in `data_tetrahedra_ref` which have tag = mesh_parameters['surface_volume_id']
    `box_tetrahedra_ref` is a list containing  tetrahedra in `data_tetrahedra_ref` which have tag = mesh_parameters['box_volume_id']
    '''
    surface_tetrahedra_ref = []
    box_tetrahedra_ref = []
    for i in range(len(data_tetrahedra_ref)):

        if data_tetrahedra_ref['tag'][i] == mesh_parameters['surface_volume_id']:
            
            surface_tetrahedra_ref.append(i)
        
        if data_tetrahedra_ref['tag'][i] == mesh_parameters['box_volume_id']:
            
            box_tetrahedra_ref.append(i)
            



        

    data_v = pd.read_csv(os.path.join(solution_path, f'snapshots/csv/def_v_n_{n}.csv'))
    # select from data_v_raw only data which belong to box_volume_id
    data_v = data_v[data_v['tag'] == mesh_parameters['box_volume_id']]

    # boundaries of the points in `data_vertices_ref`
    min_max = [[min(data_vertices_ref[":0"]),max(data_vertices_ref[":0"])],[min(data_vertices_ref[":1"]),max(data_vertices_ref[":1"])],[min(data_vertices_ref[":2"]),max(data_vertices_ref[":2"])]]


    X, V, grid_norm_v, _, _, _ = vec.interpolate_vector_field(
        data_v,
        [min_max[0][0], min_max[1][0], min_max[2][0]],
        [min_max[0][1] - min_max[0][0], min_max[1][1]-min_max[1][0], min_max[2][1]-min_max[2][0]],
        parameters['n_bins_v']
    )



    norm_v_min_max = [np.nanmin(grid_norm_v), np.nanmax(grid_norm_v)]


 

    # =============
    # mesh plot
    # =============

    ax = fig.axes[0]  # Use the existing axis

    ax.set_box_aspect([min_max[0][1] - min_max[0][0], min_max[1][1]-min_max[1][0], min_max[2][1]-min_max[2][0]])
    gr.empty_panes(ax)
    ax.set_axis_off()
    ax.view_init(elev=azimuth_altitude[1], azim=azimuth_altitude[0])

    if parameters['mode'] == 'figure':
    # I am plotting the figure -> select min and max according to the current frame 

        norm_v_min_max = [np.nanmin(grid_norm_v), np.nanmax(grid_norm_v)]


    # n > parameters['number_of_frames_1']: I want to plot the full mesh -> same as the case above, with `triangles_to_plot` replaced by `all_trianges`
    # edge_rows = [3 * t + k for t in all_triangles for k in range(3)]
    # surface_triangle_edge_rows = [3 * t + k for t in surface_triangles for k in range(3)]

    surface_tetrahedron_edge_rows = [6 * t + k for t in surface_tetrahedra_ref for k in range(6)]
    box_tetrahedron_edge_rows = [6 * t + k for t in box_tetrahedra_ref for k in range(6)]




    # plot the triangle mesh of surface  
    # gr.plot_mesh(ax, triangle_edge_data_frame.iloc[surface_triangle_edge_rows], parameters['mesh_line_width'], 'black', parameters['alpha_mesh'], zorder=1)

    # plot the triangle mesh of box  
    # gr.plot_mesh(ax, edge_data_frame.iloc[box_edge_rows], parameters['mesh_line_width'], 'black', parameters['alpha_mesh'], zorder=1)

    # plot the tetrahedron mesh of surface in the current configuration
    gr.plot_mesh(ax, tetrahedron_edge_data_frame_cur.iloc[surface_tetrahedron_edge_rows], parameters['surface_line_width'], 'red', parameters['alpha_mesh_surface'], zorder=1)

    # plot the tetrahedron mesh of box  
    gr.plot_mesh(ax, tetrahedron_edge_data_frame_cur.iloc[box_tetrahedron_edge_rows], parameters['box_line_width'], 'black', parameters['alpha_mesh_box'], zorder=1)

    print('|v| min, max =', np.nanmin(grid_norm_v), np.nanmax(grid_norm_v))
    print(f'threshold arrow length = {parameters["threshold_arrow_length"]}')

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
                        axis=v_colorbar_axis
                        )

    gr.plot_3d_axes(ax, 
                    [min_max[0][0], min_max[1][0], min_max[2][0]], 
                    [min_max[0][1] - min_max[0][0], min_max[1][1]-min_max[1][0], min_max[2][1]-min_max[2][0]],
                    axis_origin=parameters['axis_origin_3d'],
                    axis_label=parameters['axis_label_3d'],
                    axis_label_offset=parameters['axis_label_offset_3d'],
                    tick_label_offset=parameters['tick_label_offset_3d'],
                    tick_label_format=parameters['tick_label_format_3d'],
                    tick_length=parameters['tick_length_3d'],
                    minor_tick_length=parameters['minor_tick_length_3d'],
                    n_minor_ticks=parameters['n_minor_ticks_3d'],
                    font_size=parameters['font_size'],
                    line_width=parameters['axis_line_width_3d'],
                    plot_label_position=parameters['plot_label_offset_3d'],
                    plot_label_font_size=parameters['plot_label_font_size'])
    




if parameters['mode'] == 'figure':

    plot_snapshot(parameters['snapshot_to_plot'], fig, [parameters['azimuth'], parameters['altitude']])
    # plot_snapshot(snapshot_max, fig, [parameters['azimuth'], parameters['altitude']])


    if parameters['interactive']:
        plt.show()
    else:
        plt.savefig(figure_path + "_large.pdf")
        os.system(
            f'magick -density {parameters["compression_density"]} {figure_path}_large.pdf -quality {parameters["compression_quality"]} -compress JPEG {figure_path}.pdf'
        )
    



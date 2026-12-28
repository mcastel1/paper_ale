import matplotlib.animation as ani
import os
import time

import graphics.utils as gr
import text.utils as text
import plot


animation_duration_in_sec = (
        plot.parameters['number_of_frames'] / plot.parameters['frame_stride']) / plot.parameters['frames_per_second']
animation_path = os.path.join(os.path.dirname(os.path.abspath(
    __file__)), 'animation_' + plot.parameters['figure_name'] + '.mp4')


print(f'number of frames to draw ~ {int((plot.snapshot_max-plot.snapshot_min)/plot.parameters['frame_stride'])}',
    flush=True)


if plot.parameters['frame_stride'] % plot.solution_parameters['print_out_stride'] != 0:
    
    raise RuntimeError(f'Error: Animation frame stride is not a multiple of print out stride ! \n animation frame stride = {plot.parameters["frame_stride"]} \n print out stride = {plot.solution_parameters["print_out_stride"]} \nAborting...')


Writer = ani.writers['ffmpeg']
writer = Writer(fps=plot.parameters['frames_per_second'], metadata=dict(
    artist='Michele'), bitrate=(int)(plot.parameters['bit_rate']))


def update_animation(n):

    print("Calling update_animation with n = ", n, " ... ", flush=True)
    start_time = time.time()

    # clear only the major axes of the plot. The colorbar axes need not be cleaned because make_colorbar already clears them
    for ax in plot.fig.axes[:2]:
        ax.clear()
        # clear() resets the background to opaque white, which would hide the overlapping axes
        ax.patch.set_visible(False)

    # Clear text objects (the snapshot label accumulates)
    for txt in plot.fig.texts[:]:
        txt.remove()
    # plot.gr.delete_all_axes(plot.fig)

    text.clear_labels_with_patterns(
        plot.fig, ["\\second", "\\msecond", "\\minute", "\\hour", "\\pas"])

    # plot with fixed azimuth and altitude
    # plot.plot_snapshot(n, plot.fig, [plot.parameters['azimuth'], plot.parameters['altitude']])

    # plot with variable azimuth and altitude
    plot.plot_snapshot(n, plot.fig, gr.azimuth_altitude(n, plot.parameters['number_of_frames'], 
                                                     [plot.parameters['azimuth_altitude_min'][0], plot.parameters['azimuth_altitude_max'][0]],
                                                    [plot.parameters['azimuth_altitude_min'][1], plot.parameters['azimuth_altitude_max'][1]]))

    # Stop timer
    end_time = time.time()
    print(f"... done in {end_time - start_time:.2f} s", flush=True)


animation = ani.FuncAnimation(
    fig=plot.fig,
    func=update_animation,
    frames=range(plot.snapshot_min, plot.snapshot_max,
                 plot.parameters['frame_stride']),
    interval=30
)

animation.save(animation_path, dpi=plot.parameters['dpi'], writer=writer)

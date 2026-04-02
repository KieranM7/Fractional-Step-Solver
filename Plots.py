# Here we define the functions for the streamline plot, centerline plot, and convergence plot to analyze the results of the solver
# The Ghia benchmark data is also stored in this file

import numpy as np
from matplotlib import pyplot as plt


def plot_streamlines(u, v, nx, ny, h, Re, num_levels=25, save_image=True):
    """
    Streamline plot with arrows on contour lines pointing in flow direction.

    Parameters:
    num_levels: determines the number of contour lines produced in the plot
    save_image: Boolean that when set to True (default) will save the plot produced as a pdf image titled streamlines_Re{Re}.pdf
    """
    
    # Interpolate to cell centers
    u_cc = 0.5 * (u[1:-1, :-1] + u[1:-1, 1:])
    v_cc = 0.5 * (v[:-1, 1:-1] + v[1:, 1:-1])
    
    # Create coordinate arrays
    x = np.linspace(h/2, 1 - h/2, nx)
    y = np.linspace(h/2, 1 - h/2, ny)
    X, Y = np.meshgrid(x, y)
    
    # Compute streamfunction psi
    psi = np.zeros((ny, nx))
    for i in range(1, ny):
        psi[i, 0] = psi[i-1, 0] - 0.5 * (u_cc[i-1, 0] + u_cc[i, 0]) * h
    for i in range(ny):
        for j in range(1, nx):
            psi[i, j] = psi[i, j-1] + 0.5 * (v_cc[i, j-1] + v_cc[i, j]) * h
    psi = psi - psi.min()
    
    # Create contour levels (adaptive spacing used to get secondary vortices to show since their magnitude is much lower than main vortex)
    psi_max = psi.max()
    n_fine = int(num_levels * 0.4)
    n_med = int(num_levels * 0.3)
    n_coarse = num_levels - n_fine - n_med
    
    levels_fine = np.linspace(0, 0.05 * psi_max, n_fine)
    levels_med = np.linspace(0.05 * psi_max, 0.2 * psi_max, n_med)
    levels_coarse = np.linspace(0.2 * psi_max, psi_max, n_coarse)
    levels = np.unique(np.concatenate([levels_fine, levels_med, levels_coarse]))
    
    # Create plot
    fig, ax = plt.subplots(figsize=(10, 10))
    
    # Plot contours
    cs = ax.contour(X, Y, psi, levels=levels, colors='blue', linewidths=1.2)
    
    # Add arrows on contour lines matching direction of velocity
    # for collection in cs.get_paths(): #Used for older version of matplotlib.
    #     paths = collection.get_paths()
    for path in cs.get_paths():
        vertices = path.vertices
        if len(vertices) > 10:  # Only add arrows to longer contours
            # Place arrows at regular intervals
            num_arrows = max(2, len(vertices) // 25)
            arrow_indices = np.linspace(10, len(vertices) - 10, num_arrows, dtype=int)
            
            for idx in arrow_indices:
                if idx < len(vertices) - 1:
                    x0, y0 = vertices[idx]
                    
                    # Find the velocity at this point
                    i = np.clip(int((y0 - y[0]) / h), 0, ny - 1)
                    j = np.clip(int((x0 - x[0]) / h), 0, nx - 1)
                    
                    # Get velocity components
                    u_arrow = u_cc[i, j]
                    v_arrow = v_cc[i, j]
                    
                    # Normalize to get direction
                    vel_mag = np.sqrt(u_arrow**2 + v_arrow**2)
                    if vel_mag > 1e-10:
                        u_norm = u_arrow / vel_mag
                        v_norm = v_arrow / vel_mag
                        
                        # Arrow length
                        arrow_length = 0.015
                        
                        # Arrow end point
                        x1 = x0 + arrow_length * u_norm
                        y1 = y0 + arrow_length * v_norm
                        
                        # Add arrow pointing in flow direction
                        ax.annotate('', xy=(x1, y1), xytext=(x0, y0),
                                    arrowprops=dict(arrowstyle='->', 
                                                color='blue', 
                                                lw=1.5,
                                                mutation_scale=15))
    
    # Can change formatting options for the actual plot generation here
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect('equal')
    ax.set_xlabel('Position (x/L)', fontsize=12)
    ax.set_ylabel('Position (y/L)', fontsize=12)
    ax.set_title(f'Streamline Pattern with Re = {Re}', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    if save_image==True:
        plt.savefig(f'streamlines_Re{Re}.pdf', format='pdf', bbox_inches='tight') # Saves the plot as a pdf
    plt.show()
    
    return psi

def plot_centerline_with_benchmark(u, v, nx, ny, h, Re, benchmark_data=None, save_image=True):
    """
    Plot centerline velocities with benchmark comparison to the data listed in Ghia et. al.

    Parameters:
    benchmark_data: Stores benchmark data for comparison in plots. This will only be the Ghia data in the current version but is there to 
                    allow for different data to be compared in later versions. Set to none by default to allow for no comparison or to handle
                    issues with the Ghia data.
    save_image: Boolean that when set to True (default) will save the plot produced as a pdf image titled centerline_Re{Re}.pdf
    """
    
    # Interpolate to cell centers
    u_cc = 0.5 * (u[1:-1, :-1] + u[1:-1, 1:])
    v_cc = 0.5 * (v[:-1, 1:-1] + v[1:, 1:-1])
    
    # Coordinates
    x_cc = np.linspace(h/2, 1 - h/2, nx)
    y_cc = np.linspace(h/2, 1 - h/2, ny)
    
    # Extract centerline data for u and v. We find the center line using a floor division with (nx+2)//2 to handle the case of odd spacing
    i_mid = nx // 2
    u_centerline = u_cc[:, i_mid]
    
    j_mid = ny // 2 # This is redundant with the current code but could add flexibility later for non-square grids
    v_centerline = v_cc[j_mid, :]
    
    # Creates the plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Here we plot the u values along the centerline
    ax1.plot(u_centerline, y_cc, 'b-o', linewidth=2, markersize=4, 
             markevery=max(1, ny//20), label='Computed', zorder=3)  
    
    if benchmark_data and 'u_bench' in benchmark_data:
        ax1.plot(benchmark_data['u_bench'], benchmark_data['y_bench'], 
                'ro', markersize=8, fillstyle='none', linewidth=2,
                label='Benchmark (Ghia et al.)', zorder=2)
    
    ax1.axvline(0, color='k', linestyle='--', alpha=0.3, linewidth=1)
    ax1.grid(True, alpha=0.3)
    ax1.set_xlabel('U velocity', fontsize=13)
    ax1.set_ylabel('y position', fontsize=13)
    ax1.set_title(f'U-velocity at vertical centerline (x = 0.5)\nRe = {Re}', 
                  fontsize=14, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.set_ylim(0, 1)
    
    # Here we plot the v values along the centerline
    ax2.plot(x_cc, v_centerline, 'b-s', linewidth=2, markersize=4,
             markevery=max(1, nx//20), label='Computed', zorder=3) 
    
    if benchmark_data and 'v_bench' in benchmark_data:
        ax2.plot(benchmark_data['x_bench'], benchmark_data['v_bench'], # This benchmark data will come from the stored data from Ghia et. al.
                'ro', markersize=8, fillstyle='none', linewidth=2,
                label='Benchmark (Ghia et al.)', zorder=2)
    
    ax2.axhline(0, color='k', linestyle='--', alpha=0.3, linewidth=1)
    ax2.grid(True, alpha=0.3)
    ax2.set_xlabel('x position', fontsize=13)
    ax2.set_ylabel('V velocity', fontsize=13)
    ax2.set_title(f'V-velocity at horizontal centerline (y = 0.5)\nRe = {Re}', 
                  fontsize=14, fontweight='bold')
    ax2.legend(fontsize=11)
    ax2.set_xlim(0, 1)
    
    plt.tight_layout()
    if save_image == True:
        plt.savefig(f'centerline_Re{Re}.pdf', format='pdf', bbox_inches='tight') # Saves the plot as a pdf
    plt.show()
    
    return u_centerline, v_centerline


def ghia_benchmark_data(Re):
    """
    This function just looks at the Reynold's number to spit out benchmark data from Ghia et. al. for the plotting function to use for a comparison.
    Data is available for Re = 100, 400, 1000, 3200, 5000
    Data for Re = 7500 or 10000 can be found in Ghia et. al. but the solution takes longer to converge at high Reynold's number so I did not test this
    case so I have not included the data for these two. 
    """
    
    benchmark = {}
    
    if Re == 100:
        # U velocity at x=0.5
        benchmark['y_bench'] = np.array([
            1.00000, 0.9766, 0.9688, 0.9609, 0.9531, 0.8516, 0.7344, 0.6172, 0.5000, 0.4531, 0.2813,
            0.1719, 0.1016, 0.0703, 0.0625, 0.0547, 0.0000
        ])
        benchmark['u_bench'] = np.array([
            1.00000, 0.84123, 0.78871, 0.73722, 0.68717, 0.23151, 0.00332, -0.13641, -0.20581,
            -0.21090, -0.15662, -0.10150, -0.06434, -0.04775, -0.04192, -0.03717, 0.00000
        ])
        
        # V velocity at y=0.5
        benchmark['x_bench'] = np.array([
            1.0000, 0.9688, 0.9609, 0.9531, 0.9453, 0.9063, 0.8594, 0.8047, 0.5000, 
            0.2344, 0.2266, 0.1563, 0.0938, 0.0781, 0.0703, 0.0625, 0.0000
        ])
        benchmark['v_bench'] = np.array([
            0.0000, -0.05906, -0.07391, -0.08864, -0.10313, -0.16914, -0.22445,
            -0.24533, 0.05454, 0.17527, 0.17507, 0.16077, 0.12317, 0.10890, 0.10091, 0.09233, 0.0000
        ])

    elif Re == 400:
        # U velocity at x=0.5
        benchmark['y_bench'] = np.array([
            1.00000, 0.9766, 0.9688, 0.9609, 0.9531, 0.8516, 0.7344, 0.6172, 0.5000, 0.4531, 0.2813,
            0.1719, 0.1016, 0.0703, 0.0625, 0.0547, 0.0000
        ])
        benchmark['u_bench'] = np.array([
            1.00000, 0.75837, 0.68439, 0.61756, 0.55892, 0.29093, 0.16256, 0.02135, -0.11477, -0.17119,
            -0.32726, -0.24299, -0.14612, -0.10338, -0.09266, -0.08186, 0.00000
        ])
        
        # V velocity at y=0.5
        benchmark['x_bench'] = np.array([
            1.0000, 0.9688, 0.9609, 0.9531, 0.9453, 0.9063, 0.8594, 0.8047, 0.5000, 
            0.2344, 0.2266, 0.1563, 0.0938, 0.0781, 0.0703, 0.0625, 0.0000
        ])
        benchmark['v_bench'] = np.array([
            0.0000, -0.12146, -0.15663, -0.19254, -0.22847, -0.23827, -0.44993, -0.38598,
            0.05186, 0.30174, 0.30203, 0.28124, 0.22965, 0.20920, 0.19713, 0.18360, 0.0000
        ])
    
    elif Re == 1000:
        # U velocity at x=0.5
        benchmark['y_bench'] = np.array([
            1.00000, 0.9766, 0.9688, 0.9609, 0.9531, 0.8516, 0.7344, 0.6172, 0.5000, 0.4531, 0.2813,
            0.1719, 0.1016, 0.0703, 0.0625, 0.0547, 0.0000
        ])
        benchmark['u_bench'] = np.array([
            1.00000, 0.65928, 0.57492, 0.51117, 0.46604, 0.33304, 0.18719, 0.05702, -0.06080, -0.10648,
            -0.27805, -0.38289, -0.29730, -0.22220, -0.20196, -0.18109, 0.00000
        ])
        
        # V velocity at y=0.5
        benchmark['x_bench'] = np.array([
            1.0000, 0.9688, 0.9609, 0.9531, 0.9453, 0.9063, 0.8594, 0.8047, 0.5000, 
            0.2344, 0.2266, 0.1563, 0.0938, 0.0781, 0.0703, 0.0625, 0.0000
        ])
        benchmark['v_bench'] = np.array([
            0.0000, -0.21388, -0.27669, -0.33714, -0.39188, -0.51550, -0.42665, -0.31966,
            0.02526, 0.32235, 0.33075, 0.37095, 0.32627, 0.30353, 0.29012, 0.27485, 0.0000
        ])

    elif Re == 3200:
        # U velocity at x=0.5
        benchmark['y_bench'] = np.array([
            1.00000, 0.9766, 0.9688, 0.9609, 0.9531, 0.8516, 0.7344, 0.6172, 0.5000, 0.4531, 0.2813,
            0.1719, 0.1016, 0.0703, 0.0625, 0.0547, 0.0000
        ])
        benchmark['u_bench'] = np.array([
            1.00000, 0.53236, 0.48296, 0.46547, 0.46101, 0.34682, 0.19791, 0.07156, -0.04272, -0.86636,
            -0.24427, -0.34323, -0.41933, -0.37827, -0.35344, -0.32407, 0.00000
        ])
        
        # V velocity at y=0.5
        benchmark['x_bench'] = np.array([
            1.0000, 0.9688, 0.9609, 0.9531, 0.9453, 0.9063, 0.8594, 0.8047, 0.5000, 
            0.2344, 0.2266, 0.1563, 0.0938, 0.0781, 0.0703, 0.0625, 0.0000
        ])
        benchmark['v_bench'] = np.array([
            0.0000, -0.39017, -0.47425, -0.52357, -0.54053, -0.44307, -0.37401, -0.31184,
            0.00999, 0.28188, 0.29030, 0.37119, 0.42768, 0.41906, 0.40917, 0.39560, 0.0000
        ])
    
    elif Re == 5000:
        # U velocity at x=0.5
        benchmark['y_bench'] = np.array([
            1.00000, 0.9766, 0.9688, 0.9609, 0.9531, 0.8516, 0.7344, 0.6172, 0.5000, 0.4531, 0.2813,
            0.1719, 0.1016, 0.0703, 0.0625, 0.0547, 0.0000
        ])
        benchmark['u_bench'] = np.array([
            1.0000, 0.48223, 0.46120, 0.45992, 0.46036, 0.33556, 0.20087, 0.08183,
            -0.03039, -0.07404, -0.22855, -0.33050, -0.40435, -0.43643, -0.42901, -0.41165, 0.0000
        ])
        
        # V velocity at y=0.5
        benchmark['x_bench'] = np.array([
            1.0000, 0.9688, 0.9609, 0.9531, 0.9453, 0.9063, 0.8594, 0.8047, 0.5000, 
            0.2344, 0.2266, 0.1563, 0.0938, 0.0781, 0.0703, 0.0625, 0.0000
        ])
        benchmark['v_bench'] = np.array([
            0.0000, -0.49774, -0.55069, -0.55408, -0.52876, -0.41442, -0.36214, -0.30018,
            0.00945, 0.27280, 0.28006, 0.35368, 0.42951, 0.43648, 0.43329, 0.42447, 0.0000
        ])
    
    else:
        print(f"Benchmark data not available for Re = {Re}")
        print("Available: Re = 100, 400, 1000, 3200, 5000")
        return None
    
    return benchmark

def plot_convergence(results, save_image=True, first_order_ref=True, second_order_ref=True, fig_width=14, fig_height=6):
    """
    Plot convergence results from grid_convergence_test().
    Can be called multiple times with different options without re-running test.
    
    Parameters:
    -----------
    results : dictionary that should be the results the convergence test.
    save_image : Boolean set to True by default that when set to true saves the image produced as a pdf
    show_1st_order : Optional Boolean set to True by default that adds a first order convergence reference line to the plot
    show_2nd_order : Optional Boolean set to True by default that adds a second order convergence reference line to the plot
    fig_width : Optional float value adjusting plot width with default=14
    fig_height : Optional float value adjusting plot height with default=6
    
    Returns:
    Matplotlib plot showing results from convergence test with one image but two plots one for U and one for V
    .pdf image titled convergence_Re{Re}.pdf if save_image is set to True
    """
    
    # Extract data from results parameter (should be the results produced by the convergence test or this function will not do well)
    Re = results['Re']
    niter = results['niter']
    h_values = results['h_values']
    u_errors = results['u_errors']
    v_errors = results['v_errors']
    grid_sizes = results['grid_sizes']
    
    # Grid spacings for test grids (excludes the reference value)
    h_plot = np.array(h_values[:-1])
    
    # Creates the plot that will hold both our U-velocity and V-velocity convergence plots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(fig_width, fig_height))
    
    # Here we create the U-Velocity convergence plot
    ax1.loglog(h_plot, u_errors, 'bo-', linewidth=2.5, markersize=10, 
               label='U-velocity error', zorder=3)
    
    # Adds reference lines but these can be turned off if desired
    if first_order_ref:
        ref_line_1st = u_errors[0] * (h_plot / h_plot[0])**1
        ax1.loglog(h_plot, ref_line_1st, 'k--', linewidth=1.5, alpha=0.6, 
                   label='1st order slope', zorder=1)
    
    if second_order_ref:
        ref_line_2nd = u_errors[0] * (h_plot / h_plot[0])**2
        ax1.loglog(h_plot, ref_line_2nd, 'r--', linewidth=1.5, alpha=0.6, 
                   label='2nd order slope', zorder=1)
    
    ax1.grid(True, which='both', alpha=0.3, linestyle='-', linewidth=0.5)
    ax1.set_xlabel('Grid spacing h', fontsize=13, fontweight='bold')
    ax1.set_ylabel('L2 Norm Error', fontsize=13, fontweight='bold')
    ax1.set_title(f'U-velocity Convergence (Interior Points)\nRe = {Re}, {niter} iterations', 
                  fontsize=14, fontweight='bold')
    ax1.legend(fontsize=11, loc='best')
    ax1.invert_xaxis()  
    
    # Here we create the V-velocity convergence plot
    ax2.loglog(h_plot, v_errors, 'ro-', linewidth=2.5, markersize=10,
               label='V-velocity error', zorder=3)
    
    # Adds reference lines but these can be turned off if desired
    if first_order_ref:
        ref_line_1st = v_errors[0] * (h_plot / h_plot[0])**1
        ax2.loglog(h_plot, ref_line_1st, 'k--', linewidth=1.5, alpha=0.6,
                   label='1st order slope', zorder=1)
    
    if second_order_ref:
        ref_line_2nd = v_errors[0] * (h_plot / h_plot[0])**2
        ax2.loglog(h_plot, ref_line_2nd, 'r--', linewidth=1.5, alpha=0.6,
                   label='2nd order slope', zorder=1)
    
    ax2.grid(True, which='both', alpha=0.3, linestyle='-', linewidth=0.5)
    ax2.set_xlabel('Grid spacing h', fontsize=13, fontweight='bold')
    ax2.set_ylabel('L2 Norm Error', fontsize=13, fontweight='bold')
    ax2.set_title(f'V-velocity Convergence (Interior Points)\nRe = {Re}, {niter} iterations',
                  fontsize=14, fontweight='bold')
    ax2.legend(fontsize=11, loc='best')
    ax2.invert_xaxis()  # Finer grids (smaller h) on the right
    
    plt.tight_layout()
    
    # Saves the image as a .pdf file if save_image is set to True
    if save_image == True:
        filename = f'convergence_Re{Re}.pdf'
        plt.savefig(filename, format='pdf', bbox_inches='tight', dpi=300)
    
    plt.show()
    
    return fig, (ax1, ax2)

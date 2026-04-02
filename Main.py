# This is the main file which runs the solver and generates the plots.
# It can also run the convergence test and convergence test plots but these are commented out by default since they take a long time.

import numpy as np # This is only needed if we initialize the matrices here.
import Plots
import Solver
import Convergence_Test # This is only needed if we run the convergence test.

# Geometry specifications and flow conditions
# These can be tweaked to test different results and are useful for debugging
# These don't have to be defined here since all of the values can be passed to the solver directly but declaring them globally helps avoid mistakes
nx = 64 # Number of x axis positions within flow (Does not count ghost point positions)
ny = nx  # separate ny variable allows asymmetric grids for debugging but otherwise will be set equal to nx
niter = 90000 # number of iterations the solver progresses through
h = 1/(nx-1) # Distance between each point in both x and y this also assumes ny = nx
Re = 1000 # Reynolds number (This can be changed to test different flow conditions)
k = 0.001 # Time step used for each iteration (in seconds)

# Allocating matrices needed to store each variable with zeroes (not the most efficient but easier to avoid mistakes when updating)
# This is super unnecessary since the solver will redo this step in the current version anyways but I have left it here for redundancy, testing,
# and to visualize the matrix dimensions for the staggered mesh configuration with ghost points. 
# u = np.zeros ((ny+2, nx+1))
# v = np.zeros ((ny+1, nx+2))
# u_old = np.zeros ((ny+2, nx+1))
# v_old = np.zeros ((ny+1, nx+2))
# phi = np.zeros ((ny+2, nx+2))
# phi_new = np.zeros((ny+2, nx+2))
# u_hat = np.zeros ((ny+2, nx+2))
# v_hat = np.zeros ((ny+2, nx+2))
# u_hat_old = np.zeros ((ny+2, nx+2)) #used to store n-1 values of u_hat and v_hat 
# v_hat_old = np.zeros ((ny+2, nx+2))
# u_star = np.zeros ((ny+2, nx+1))
# v_star = np.zeros ((ny+1, nx+2))
# u_new = np.zeros ((ny+2, nx+1)) #unew and vnew can be used to store the values of u(n+1) and v(n+1) before merging to the u and v matrix 
# v_new = np.zeros ((ny+1, nx+2)) 

# Line to run the solver once. Can comment out in order to run convergence test without running the solver for this step.
u, v = Solver.run_solver(nx, ny, k, Re, h, niter, counter=10000, count_progress=True)


# Here we run the streamline plotting function. The number of contour lines produced can be altered using the num_levels argument. num_levels=25 is a good start.
Plots.plot_streamlines(u, v, nx, ny, h, Re, num_levels=25,save_image=True) 

# Here we run the centerline plotting function with the stored benchmark data
# The centerline function can also be plotted without this data by commenting out the benchmark line
benchmark = Plots.ghia_benchmark_data(Re) # Running this through a function isn't super necessary but allows one to use different benchmark data if they want
    
# This if statement lets one simply run the code while only needing to change the line above where benchmark is set. The if statement is really 
# unnecessary but isn't a bad final check to make sure the benchmark data is actually getting passed from ghia_benchmark_data.
if benchmark is None:
    print("Plotting without benchmark data...")
    Plots.plot_centerline_velocities(u, v, nx, ny, h, Re)
else:
    Plots.plot_centerline_with_benchmark(u, v, nx, ny, h, Re, benchmark)

# Run the convergence test here. You will not want to rerun this many times as it takes a while especially at high Re values!!!
# I recommend commenting these lines out for initial testing as this can take hours to days
# results = Convergence_Test.grid_convergence_test(Re=1000, k=0.001, niter=90000, counter=10000, count_progress=True)
# Plots.plot_convergence(results)
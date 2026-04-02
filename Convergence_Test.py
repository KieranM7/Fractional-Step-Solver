# Here we define the grid convergence test function which will run the solver for multiple grid sizes.
# This function can take hours to even days depending on the grid sizes tested and Reynold's number.

import numpy as np
import Solver


def grid_convergence_test(Re, k, niter, counter=1000, count_progress=True):
    """
    Grid convergence test that compares nx = 32, 64, 128 against nx = 256 reference.
    Comparisons are done at grid points that exist on all grids (nx=32 locations).
    Calculates L2 norm error at these aligned grid points and does a comparison for the respective h values.
    All tests are done for the same Reynold's number so this parameter will not change once passed to the function.
    
    Parameters:
    niter: Must be an integer and will determine how many time steps the solver uses for each grid size. This will be the same for all grids tested
    counter: Optional integer passed to the solver to print the number of iterations completed. See "run_solver" function
    count_progress: Boolean passed to the solver that will enable or disable the solver printing the number of iterations completed. Set to True
                    by default.
    
    Returns:
    results : dict
        Dictionary containing:
        - 'h_values': List of grid spacings
        - 'u_errors': L2 norm errors for u-velocity
        - 'v_errors': L2 norm errors for v-velocity
        - 'u_solutions': Dictionary of u arrays for each grid
        - 'v_solutions': Dictionary of v arrays for each grid
    """
    
    # Define grid sizes for convergence study
    # These can be changed as long as there are only 4 values. The function should work for more but I only tested it using 4 at a time.
    # If you change them you will need to change nx_base to the smallest value and nx_ref to the largest.
    # I will most likely change this to be a function parameter in a later version but for now it is hard-coded.
    grid_sizes = [64, 128, 256, 512]
    
    # Storage for solutions and grid spacings
    u_solutions = {}
    v_solutions = {}
    h_values = []
    
    # Listing all of this isn't necessary but is useful for ensuring these parameters are passed to the convergence test function properly.
    print(f" Running convergence test for")
    print(f"Reynolds number: Re = {Re}")
    print(f"Time step: k = {k}")
    print(f"Iterations: {niter}")
    print(f"Grid sizes: {grid_sizes}")
    
    # Run solver for each grid size
    for nx in grid_sizes:
        ny = nx
        h = 1.0 / (nx - 1)
        h_values.append(h)
        
        print(f"Running solver for nx = {nx}, h = {h:.6f}")
        
        # Run the solver
        u, v = Solver.run_solver(nx, ny, k, Re, h, niter, counter, count_progress)
        
        # Store solutions in a dict for each appropriate nx value
        u_solutions[nx] = u
        v_solutions[nx] = v
        
        print(f" Completed nx = {nx}")
    
    # Use the values for nx, ny from the coarsest grid to define comparison point locations
    # This will need to be changed in later versions if grid sizes become a parameter****
    nx_base = 64
    ny_base = 64
    
    # Use finest grid (512) as reference solution
    # This will need to be changed in later versions if grid sizes become a parameter****
    nx_ref = 512
    ny_ref = 512
    u_ref = u_solutions[nx_ref]
    v_ref = v_solutions[nx_ref]
    
    # These aren't entirely necessary but they are very helpful for debugging
    print(f"Computing L2 norm errors at nx={nx_base} interior grid point locations")
    print(f"Reference solution: nx = {nx_ref}")

    
    # Here we will calculate the errors for each test grid
    u_errors = []
    v_errors = []
    
    for nx in grid_sizes[:-1]:  # Runs for all of the test grids. 
                                # Assumes nx for reference grid is the last value which may cause issues if nx is made a parameter****
        ny = nx  # Square grids
        
        # Helps identify where the test is getting stuck if the error calculation is causing issues
        print(f"Calculating error for nx = {nx}...")
        
        # Calculate strides needed to match up test grid and reference grid to nx=32 grid locations
        stride_to_ref = nx_ref // nx_base    # We will ignore one of the boundary rows/columns to make the matrix square so these should align
        stride_to_test = nx // nx_base # Ignoring this shouldn't matter since the boundaries are held constant in the solver anyways.
        
        # Super useful for seeing if the gride locations are matching up properly
        print(f"{' '*5}  stride_to_ref (256→32 locations) = {stride_to_ref}")
        print(f"{' '*5}  stride_to_test ({nx}→32 locations) = {stride_to_test}")
        
        # We calculate the U-velocity error here using L2 norm error       
        u_ref_interior = u_ref[1:ny_ref+1, 1:]  # We ignore the left-most column and ghost point rows (top and bottom) here to make the matrix square.
        u_test_interior = u_solutions[nx][1:ny+1, 1:] # Same thing here
        
        u_ref_sampled = u_ref_interior[::stride_to_ref, ::stride_to_ref]
        u_test_sampled = u_test_interior[::stride_to_test, ::stride_to_test]
        
        min_rows_u = min(u_ref_sampled.shape[0], u_test_sampled.shape[0])
        min_cols_u = min(u_ref_sampled.shape[1], u_test_sampled.shape[1])
        
        u_ref_aligned = u_ref_sampled[:min_rows_u, :min_cols_u]
        u_test_aligned = u_test_sampled[:min_rows_u, :min_cols_u]
        
        u_error = np.sqrt(np.sum((u_test_aligned - u_ref_aligned)**2))
        
        # We calculate the V-velocity error here using L2 norm error
        v_ref_interior = v_ref[1:, 1:nx_ref+1]  # We ignore the bottom row and ghost point columns (left and right) here to make the matrix square.
        v_test_interior = v_solutions[nx][1:, 1:nx+1] # Same thing here
        
        v_ref_sampled = v_ref_interior[::stride_to_ref, ::stride_to_ref]
        v_test_sampled = v_test_interior[::stride_to_test, ::stride_to_test]
        
        min_rows_v = min(v_ref_sampled.shape[0], v_test_sampled.shape[0])
        min_cols_v = min(v_ref_sampled.shape[1], v_test_sampled.shape[1])
        
        v_ref_aligned = v_ref_sampled[:min_rows_v, :min_cols_v]
        v_test_aligned = v_test_sampled[:min_rows_v, :min_cols_v]
        
        v_error = np.sqrt(np.sum((v_test_aligned - v_ref_aligned)**2))
        
        # Store errors for use in plots
        u_errors.append(u_error)
        v_errors.append(v_error)
        
        # Print results
        print(f"{' '*5}  Interior u-points sampled: {min_rows_u} × {min_cols_u}")
        print(f"{' '*5}  Interior v-points sampled: {min_rows_v} × {min_cols_v}")
        print(f"{' '*5}  U-velocity L2 error: {u_error:.6e}")
        print(f"{' '*5}  V-velocity L2 error: {v_error:.6e}")

    
    # Stores all of the results in a dictionary so you can pass them to the plotting function later
    results = {
        'grid_sizes': grid_sizes,
        'h_values': h_values,
        'u_errors': u_errors,
        'v_errors': v_errors,
        'u_solutions': u_solutions,
        'v_solutions': v_solutions,
        'Re': Re,
        'niter': niter,
        'k': k
    }
    
    print("Convergence test completed")
    
    return results

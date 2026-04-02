# Here we implement the solver using everything we coded above
# We code the solver as a function so we can later call it multiple times for a convergence test

import numpy as np
from scipy.sparse.linalg import splu
from scipy.sparse.linalg import LinearOperator, gmres
import Operators
import LHS_Matrix_Generation
import RHS_Matrix_Generation


def run_solver(nx, ny, k, Re, h, niter, counter, count_progress=True):
    """
    Updates the u and v matrices for the given number of time steps (niter) using a time step size (k) in seconds. The solver uses L,U factorization
    on the left hand side matrices and then solves the matrix equations with gmres.

    Parameters:
    counter: Number of iterations the solver will run through between each time it prints the number of iterations completed
    count_progress: Boolean parameter which enables a print function in the loop to show the number of iterations completed each time niter%counter=0
    
    Returns: u and v arrays
    """
    # We reinitialize the matrices to zeros here so the values from previous tests aren't stored during convergence testing
    # This is a great place to input an option later to have more rapid convergence by initializing a high Reynold's number test using old data
    # from a lower Reynold's number.
    # If there are memory issues or the solver stops converging make sure this isn't causing a local/global variable issue 
    u = np.zeros ((ny+2, nx+1))
    v = np.zeros ((ny+1, nx+2))
    u_old = np.zeros ((ny+2, nx+1))
    v_old = np.zeros ((ny+1, nx+2))
    phi = np.zeros ((ny+2, nx+2))
    phi_new = np.zeros((ny+2, nx+2))
    u_hat = np.zeros ((ny+2, nx+2))
    v_hat = np.zeros ((ny+2, nx+2))
    u_hat_old = np.zeros ((ny+2, nx+2)) 
    v_hat_old = np.zeros ((ny+2, nx+2))
    u_star = np.zeros ((ny+2, nx+1))
    v_star = np.zeros ((ny+1, nx+2))
    u_new = np.zeros ((ny+2, nx+1)) 
    v_new = np.zeros ((ny+1, nx+2)) 
    
    
    # Initialize the top row (not the ghost points) to have a u value of 1 and set the u_old matrix to be the same to give us a previous time step
    # We also initialize the previous step to be the same as the initial conditions.
    # This could also be changed for later versions with a fast high Reynold's number convergence.
    u[-1, :] = 1.0
    u_old = u.copy()
    
    # Need to initialize u_hat and v_hat to beginning solution/initialized value of the lid driven cavity problem
    u_hat, v_hat = Operators.build_uhat_vhat(u, v)


    # Here we create the LHS matrices and perform the L,U factorization prior to running our update loop
    ustar_update = LHS_Matrix_Generation.create_ustar_update(nx, ny, k, Re, h)
    vstar_update = LHS_Matrix_Generation.create_vstar_update(nx, ny, k, Re, h)
    phi_update = LHS_Matrix_Generation.create_phi_update(nx, ny, k, h)
    lu_ustar = splu(ustar_update)
    lu_vstar = splu(vstar_update)
    lu_phi = splu(phi_update)
    
    for i in range(niter):
    
        # Prints set values showing the number of iterations that have been completed
        # This is very helpful for identifying if the solver is converging at each step
        if count_progress == True:
            if i % counter == 0:
                print(f"{i} iterations completed")
        
        # Stores the u_hat and v_hat from the last step into the u_hat_old and v_hat_old 
        u_hat_old = u_hat.copy()
        v_hat_old = v_hat.copy()
    
        u_hat, v_hat = Operators.build_uhat_vhat(u, v)
        
        
        bx = RHS_Matrix_Generation.compute_bx(u, v_hat, u_old, v_hat_old, phi, h, k, Re, nx, ny)
        by = RHS_Matrix_Generation.compute_by(v, u_hat, u_hat_old, v_old, phi, h, k, Re, nx, ny)
    
        
        # Here we perform the first step which is to calculate ustar and vstar
        precond_ustar = LinearOperator(ustar_update.shape, lu_ustar.solve)
        u_star_flat, info_u = gmres(ustar_update, bx, M=precond_ustar, rtol=1e-8) # rtol is used instead of tol on newer versions of python****
        if info_u != 0:
            print(f"GMRES for u_star did not converge: {info_u}")  # Helps for debugging as we can see the errors beginning here
        u_star = u_star_flat.reshape((ny + 2, nx + 1)) # Updates the ustar matrix using the output values from gmres
        
        
        precond_vstar = LinearOperator(vstar_update.shape, lu_vstar.solve)
        v_star_flat, info_v = gmres(vstar_update, by, M=precond_vstar, rtol=1e-8) # rtol is used instead of tol on newer versions of python****
        if info_v != 0:
            print(f"GMRES for v_star did not converge: {info_v}") # Same debugging use as before
        v_star = v_star_flat.reshape((ny + 1, nx + 2)) # Updates the vstar matrix using the output values from gmres
        
        
        # Here we perform the second step which is to compute the updated pressure array
        bphi = RHS_Matrix_Generation.compute_bphi(u_star, v_star, h, k, nx, ny) # This must be done after solving for ustar and vstar as they are required for calculating bphi
        
        precond_phi = LinearOperator(phi_update.shape, lu_phi.solve)
        phi_new_flat, info_phi = gmres(phi_update, bphi, M=precond_phi, rtol=1e-8) # rtol is used isntead of tol on newer versions of python****
        if info_phi != 0:
            print(f"GMRES for phi_new did not converge: {info_phi}") # Same debugging use as before
        phi_new = phi_new_flat.reshape((ny + 2, nx + 2))
        
        # Here we compute the fully updated u and v matrices and set them to the new matrices u_new and v_new
        dphi_dx = Operators.gradient_operator(phi_new, h, 'x')   
        dphi_dy = Operators.gradient_operator(phi_new, h, 'y')
        
        u_new = u_star - k * dphi_dx
        v_new = v_star - k * dphi_dy
        
        # We update our flow conditions for the next step here
        phi = phi_new.copy() # Stores the updated phi values to the phi matrix
        u_old = u.copy() # Here we store the u and v values we began this iteration with to the u_old and v_old matrices for use in the next iteration
        v_old = v.copy()
        u = u_new.copy() # Here we copy the u_new and v_new to the u and v matrices to finalize updating the u and v values
        v = v_new.copy()
    
        # Enforces boundary conditions on u and v once again to make sure the iteration did not change this
        u[ 0, :] = 0.0    # bottom
        u[-1, :] = 1.0    # top (moving lid)
        u[:,  0] = 0.0    # left
        u[:, -1] = 0.0    # right
    
        v[ 0, :] = 0.0    # bottom
        v[-1, :] = 0.0    # top
        v[:,  0] = 0.0    # left
        v[:, -1] = 0.0    # right
        
    
    # Here we do one last update on uhat and vhat for potential plotting purposes
    # The function in its current state will not output these values so it will have to be modified to get u_hat_old or v_hat_old.
    # If necessary, given u and v, one can compute u_hat and v_hat using the function output anyways
    u_hat_old = u_hat.copy()
    v_hat_old = v_hat.copy()
    u_hat, v_hat = Operators.build_uhat_vhat(u, v)
    
    # Shows the solver is finished so plots can be generated with confidence
    print("Solver finished")
    return(u, v)
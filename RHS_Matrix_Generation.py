# Here we define functions that generate the right hand side for our matrix equations that we use throughout the solver. These functions will automatically
# enforce the boundary conditions we have for the lid driven cavity and keep the solver code clean

import numpy as np
import Operators


def compute_bx(u, v_hat, u_old, v_hat_old, phi, h, k, Re, nx, ny):
    """
    Computes the right-hand side vector bx in order to solve the ustar update

    """
    
    # Compute required operators (call after updating/building u_hat, v_hat, etc.)
    Nx = Operators.convective_operator(u, v_hat, h, 'x')
    Nx_old = Operators.convective_operator(u_old, v_hat_old, h, 'x')
    Lx = Operators.viscous_operator(u, h)
    
   
    # Initialize bx array with zeros so we can more easily assign values to the correct location
    # Shape is forced to be the same shape as the u matrix so check here if there are shape errors this could be the cause!!!!
    bx_2d = np.zeros_like(u)
    
    # Set interior points
    bx_2d[1:-1, 1:-1] = (k / 2) * (3 * Nx - Nx_old) + u[1:-1, 1:-1] + (k / (2 * Re)) * Lx
    
    # Sets boundary conditions with some redundancy but should help keep the solution stable in case of errors
    bx_2d[:, 0] = 0  
    bx_2d[:, -1] = 0  
    bx_2d[-1, :] = 1  # Sets top row values to 1 including corners
    
    # Set bottom row using given boundary conditions and gradient approximation
    # This will allow us to calculate the value of ustar at the ghost points
    # We don't divide by h we will place the h in the sparse matrix A when we solve 
    # This convention is carried over into the by computation as well to maintain consistency when coding the solver
    bx_2d[0, 1:(nx + 1)] = k * ((phi[0, 1:(nx + 1)] - phi[0, 0:nx]) + (phi[1, 1:(nx + 1)] - phi[1, 0:nx]))  
    
    # Returns the bx_2d matrix as a 1d vector for use in our vector equation
    return bx_2d.flatten()





def compute_by(v, u_hat, u_hat_old, v_old, phi, h, k, Re, nx, ny):
    """
    Compute the right-hand side vector by to solve the vstar update
    """

    Ny = Operators.convective_operator(u_hat, v, h, 'y')
    Ny_old = Operators.convective_operator(u_hat_old, v_old, h, 'y')
    Ly = Operators.viscous_operator(v, h)

   
    # Calculates viscous operator before assigning values for easier indexing and to help me avoid errors
    Ly = Operators.viscous_operator(v, h)                        

    # Build 2D by array given the same shape as v to avoid issues
    # Directly enforcing this shape could cause errors so not a bad place to look if you're getting a shape error!!!!
    by_2d = np.zeros_like(v)

    # Set interior points 
    by_2d[1:-1, 1:-1] = (
        (k/2.0) * (3.0 * Ny - Ny_old) + v[1:-1, 1:-1] + (k / (2.0 * Re)) * Ly)

    
    # Enforcing boundary conditions
    # Enforcing the pressure gradient for our boundary conditions on the left and right columns 
    by_2d[:-1, 0] =  k * ((phi[1:-1, 0] - phi[:-2, 0]) + (phi[1:-1, 1] - phi[:-2, 1])) #Left Column
    by_2d[:-1, -1] = k * ((phi[1:-1, nx] - phi[:-2, nx]) + (phi[1:-1, nx+1] - phi[:-2, nx+1])) #Right Column
    
    # Top and bottom rows are set to 0 to enforce the dirichlet conditions
    by_2d[0, :]   = 0.0
    by_2d[-1, :]  = 0.0


    # Flatten the matrix to return a vector for use in the implicit solver
    return by_2d.flatten()




def compute_bphi(u_star, v_star, h, k, nx, ny):
    """
    Compute the right-hand side vector bphi for the pressure term update
    """
    
    # Compute divergence for interior
    div = Operators.divergence(u_star, v_star, h)
    
    # Initialize the array to zeros
    bphi_2d = np.zeros((ny + 2, nx + 2))
    
    # Interior points can be found from just the divergence
    bphi_2d[1:-1, 1:-1] = div
    

    
    # Coefficient to simplify the equations
    alpha = (2 * h**2) / k

    # We set the boundary conditions here
    # BOTTOM ROW 
    bphi_2d[0, :] = alpha * v_star[0, :] + alpha * v_star[1, :]
    
    # TOP ROW 
    bphi_2d[-1, :] = alpha * v_star[ny-1, :] + alpha * v_star[ny, :]
    
    # LEFT COLUMN 
    bphi_2d[1:-1, 0] = alpha * u_star[1:-1, 0] + alpha * u_star[1:-1, 1]
    
    # RIGHT COLUMN 
    bphi_2d[1:-1, -1] = alpha * u_star[1:-1, nx-1] + alpha * u_star[1:-1, nx]
    
    # Here we pin the bottom left corner to be 0. This is to handle infinite solutions which only differ by a constant.
    bphi_2d[1, 1] = 0.0
    
    return bphi_2d.flatten()
    
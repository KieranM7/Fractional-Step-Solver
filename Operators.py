# Here we define the operators which we will use later for creating uhat and vhat as well as building the RHS of our matrix equations

import numpy as np


def build_uhat_vhat(u, v):
    """
    Creates uhat and vhat arrays using the u and v arrays passed to it

    """

    # By taking the size of the arrays from the u and v shape, we avoid having issues with making the uhat and vhat arrays the wrong shape
    ny_plus_2, nx_plus_1 = u.shape  # u shape is (ny+2, nx+1)
    ny_plus_1, nx_plus_2 = v.shape  # v shape is (ny+1, nx+2)
    
    # Create arrays with correct size
    u_hat = np.zeros((ny_plus_2, nx_plus_2))
    v_hat = np.zeros((ny_plus_2, nx_plus_2))
    

    u_hat[:, 1:-1] = (u[:, :-1] + u[:, 1:]) / 2.0 #This could throw errors later if the grid is not filling out correctly so look at staggered mesh
    v_hat[1:-1, :] = (v[:-1, :] + v[1:, :]) / 2.0

    return u_hat, v_hat

# Used for debugging
# u_hat, v_hat = build_uhat_vhat(u, v)


def gradient_operator(phi, h, direction):
    """
    Computes the  gradient of phi in the specified direction (will need both for the solver).
    - Only computes for interior mesh; ghosts are used but not included in output since they aren't needed for the solver and would cause an error
    
    """
    if direction == 'x':
        return (phi[:, 1:] - phi[:, :-1]) / h        
    elif direction == 'y':
        return (phi[1:, :] - phi[:-1, :]) / h
    else:
        raise ValueError("Direction must be 'x' or 'y'")


# Used for debugging
# GphiX = gradient_operator(phi_new, h, 'x')  # shape (ny, nx)
# GphiY = gradient_operator(phi_new, h, 'y')  # shape (ny, nx)


# This divergence operator will give an nx x ny array will need to be careful with how we handle the BCS

def divergence(u, v, h):
    """
    Computes divergence of input velocity fields which will typically be ustar and vstar being passed from the solver
    
    """

    du_dx = u[1:-1, 1:]   - u[1:-1, :-1]   # shape: (ny, nx)
    dv_dy = v[1:  , 1:-1] - v[:-1 , 1:-1]   # shape: (ny, nx)

    div = (du_dx + dv_dy) / h                  # shape: (ny, nx)

    return div



def convective_operator(u, v, h, direction):
    """
    Computes the convective term in the given direction using the two velocity arrays passed from the solver
    
    """
    if direction == 'x':
        convx = (-u[1:-1,1:-1] * (u[1:-1,2:] - u[1:-1,:-2]) - ((v[1:-1,2:-1] + v[1:-1,1:-2])/2) * (u[2:,1:-1] - u[:-2,1:-1])) / (2*h)
        return convx
    
    elif direction == 'y':
        convy = (-((u[2:-1,1:-1] + u[1:-2,1:-1])/2) * (v[1:-1,2:] - v[1:-1,:-2]) - v[1:-1,1:-1] * (v[2:,1:-1] - v[:-2,1:-1])) / (2*h)
        return convy
    
    else:
        raise ValueError("direction must be 'x' or 'y'")

# Used for debugging
# convx = convective_operator(u_hat, v_hat, h, 'x')
# convy = convective_operator(u_hat, v_hat, h, 'y')


def viscous_operator(a, h):
    """
    Compute viscous term (approximated Laplacian) for interior points of the matrix passed by the solver. This implementation is used in the
    case that the values of a are already known. Should not be confused with the implicit case where we create a sparse matrix to solve for ustar 
    as appears later in the code.
    
    """
    viscous_explicit = (a[1:-1, 2:] + a[2:, 1:-1] - 4 * a[1:-1, 1:-1] + a[1:-1, :-2] + a[:-2, 1:-1]) / (h ** 2)
    return viscous_explicit

# Used for debugging
# viscous_u = viscous_operator(u_star, h)  
# viscous_v = viscous_operator(v_star, h) 


# Here we will create our A (Left hand side) matrices that we will use to compute the values of ustar and vstar.
# These matrices will be sparse and will be used with gmres to solve each step. 


from scipy.sparse import csr_matrix



# Creates ustar_update matrix for use in the gmres solver to update the u array into ustar
# Matrix will be factorized in the solver so we can test different nx, ny, k, Re, h
def create_ustar_update(nx, ny, k, Re, h):
    """
    Creates ustar_update matrix for use in the gmres solver to update the u array into ustar. 
    ustar_update will be factorized in the solver so we can test different nx, ny, k, Re, h and do a convergence test.
    """
    N_row = ny + 2
    N_col = nx + 1
    N = N_row * N_col
    
    alpha = (k / (2.0 * Re)) / h**2
    
    data = []
    rows = []
    cols = []
    
    # Interior points
    for i in range(1, ny + 1):          
        for j in range(1, nx):          
            idx = i * N_col + j
            
            data.extend([1.0 + 4*alpha, -alpha, -alpha, -alpha, -alpha])
            rows.extend([idx, idx, idx, idx, idx])
            cols.extend([idx, idx-1, idx+1, idx-N_col, idx+N_col])
    
    
    # We enforce boundary conditions here with extra care taken to manage the corners as this caused issues with convergence since it's a sparse matrix
    # Top row 
    for j in range(N_col):
        idx = (ny + 1) * N_col + j
        data.append(1.0)
        rows.append(idx)
        cols.append(idx)
    
    # Left column (Corners excluded)
    for i in range(1, N_row):  # <-- FIX: start at 1, not 0
        idx = i * N_col + 0
        data.append(1.0)
        rows.append(idx)
        cols.append(idx)
    
    # Right column (Corners excluded)
    for i in range(1, N_row):  # <-- FIX: start at 1, not 0
        idx = i * N_col + nx
        data.append(1.0)
        rows.append(idx)
        cols.append(idx)
    
    # Bottom row (Corners are set here)
    for j in range(N_col):
        idx = j
        data.extend([h, h])
        rows.extend([idx, idx])
        cols.extend([idx, idx + N_col])
    
    # Build CSR matrix called ustar_update that we will factorize at the end
    ustar_update = csr_matrix((data, (rows, cols)), shape=(N, N))
    return ustar_update


# Creates the vstar_update matrix which will be factorized in the solver so we can test different nx, ny, k, Re, h
def create_vstar_update(nx, ny, k, Re, h):
    """
    Creates vstar_update matrix for use in the gmres solver to update the v array into vstar. 
    vstar_update will be factorized in the solver so we can test different nx, ny, k, Re, h and do a convergence test.
    """
    N_row_v = ny + 1
    N_col_v = nx + 2
    N_v = N_row_v * N_col_v

    alpha = (k / (2.0 * Re)) / h**2
    
    data_v = []
    rows_v = []
    cols_v = []
    
    # Interior points
    for i in range(1, ny):
        for j in range(1, nx + 1):
            idx = i * N_col_v + j
            data_v.extend([1.0 + 4*alpha, -alpha, -alpha, -alpha, -alpha])
            rows_v.extend([idx, idx, idx, idx, idx])
            cols_v.extend([idx, idx-1, idx+1, idx-N_col_v, idx+N_col_v])
    
    # Boundary conditions
    
    # Top row (Excludes corners)
    for j in range(1, N_col_v - 1):  # <-- FIX: exclude corners
        idx = ny * N_col_v + j
        data_v.append(1.0)
        rows_v.append(idx)
        cols_v.append(idx)
    
    # Bottom row (Excludes corners)
    for j in range(1, N_col_v - 1):  # <-- FIX: exclude corners
        idx = j
        data_v.append(1.0)
        rows_v.append(idx)
        cols_v.append(idx)
    
    # Left column (Includes corners)
    for i in range(N_row_v):
        idx = i * N_col_v + 0
        data_v.extend([h, h])
        rows_v.extend([idx, idx])
        cols_v.extend([idx, idx + 1])
    
    # Right column (Includes corners)
    for i in range(N_row_v):
        idx = i * N_col_v + (nx + 1)
        data_v.extend([h, h])
        rows_v.extend([idx, idx])
        cols_v.extend([idx - 1, idx])
    
    # Build CSR matrix here where we will once again perform the L,U factorization at the bottom of the cell
    vstar_update = csr_matrix((data_v, (rows_v, cols_v)), shape=(N_v, N_v))
    return vstar_update


# Creates the phi_update matrix 
# I ran into an issue with the solver not converging and had to pin a reference point to get it to work after looking around online for how to address it
# Pinning this reference point (bottom left corner) keeps the phi matrix from diverging since the solver can find infinite solutions which differ only 
# by a constant

def create_phi_update(nx, ny, k, h):
    """
    Creates vstar_update matrix for use in the gmres solver to update the v array into vstar. 
    vstar_update will be factorized in the solver so we can test different nx, ny, k, Re, h and do a convergence test.
    """
    
    N_row = ny + 2
    N_col = nx + 2
    N = N_row * N_col
    
    beta = k / h**2  
    
    data = []
    rows = []
    cols = []
    
    # Reference point (pin phi to remove constant offset)
    ref_i = 1
    ref_j = 1
    ref_idx = ref_i * N_col + ref_j
    
    # Interior points (skips reference point to handle later)
    for i in range(1, ny + 1):
        for j in range(1, nx + 1):
            idx = i * N_col + j
            
            if idx == ref_idx:
                continue  # Skips reference point
            
            # 
            data.extend([-4.0 * beta, beta, beta, beta, beta])
            rows.extend([idx, idx, idx, idx, idx])
            cols.extend([idx, idx-1, idx+1, idx-N_col, idx+N_col])
    
    # Pin reference point to phi = 0 since right side is initialized to 0
    data.append(1.0)
    rows.append(ref_idx)
    cols.append(ref_idx)
    
    # Boundary conditions: 
    
    # Bottom row (EXCLUDING CORNERS)
    for j in range(1, N_col - 1):
        idx = 0 * N_col + j
        data.extend([1.0, -1.0])
        rows.extend([idx, idx])
        cols.extend([idx, idx + N_col])
    
    # Top row (EXCLUDING CORNERS)
    for j in range(1, N_col - 1):
        idx = (ny + 1) * N_col + j
        data.extend([1.0, -1.0])
        rows.extend([idx, idx])
        cols.extend([idx, idx - N_col])
    
    # Left column (EXCLUDING CORNERS)
    for i in range(1, ny + 1):
        idx = i * N_col + 0
        data.extend([1.0, -1.0])
        rows.extend([idx, idx])
        cols.extend([idx, idx + 1])
    
    # Right column (EXCLUDING CORNERS)
    for i in range(1, ny + 1):
        idx = i * N_col + (nx + 1)
        data.extend([1.0, -1.0])
        rows.extend([idx, idx])
        cols.extend([idx - 1, idx])
        
    # Here we handle the corners manually to avoid issues with overwriting the sparse matrix (may not be necessary but I had issues at one point)
    # Bottom-left corner
    idx = 0
    data.extend([1.0, -1.0])
    rows.extend([idx, idx])
    cols.extend([idx, idx + N_col])
    
    # Bottom-right corner
    idx = nx + 1
    data.extend([1.0, -1.0])
    rows.extend([idx, idx])
    cols.extend([idx, idx + N_col]) 
    
    # Top-left corner
    idx = (ny + 1) * N_col
    data.extend([1.0, -1.0])
    rows.extend([idx, idx])
    cols.extend([idx, idx - N_col]) 
    
    # Top-right corner
    idx = (ny + 1) * N_col + (nx + 1)
    data.extend([1.0, -1.0])
    rows.extend([idx, idx])
    cols.extend([idx, idx - N_col]) 
    
    
    # Build CSR matrix
    phi_update = csr_matrix((data, (rows, cols)), shape=(N, N))
    return phi_update




# Used for debugging
# Creates all three matrices and performs L,U factorization on each.
# This is redone in the solver anyways so not necessary to do it here

# ustar_update = create_ustar_update(nx, ny, k, Re, h)
# vstar_update = create_vstar_update(nx, ny, k, Re, h)
# phi_update = create_phi_update(nx, ny, k, h)
# lu_ustar = splu(ustar_update)
# lu_vstar = splu(vstar_update)
# lu_phi = splu(phi_update)

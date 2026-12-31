"""Clone-calling functions of the CellTag authors (Morris lab, CellTag-multi), used by call_clones_and_filter_cells.py.

Only the five functions that are used here are kept, with their code unchanged, except that the plotting option of ident_sparse_clones is removed.
They need igraph < 0.10.
"""
# %% Imports
import igraph as ig
import numpy as np
import pandas as pd
import scipy.sparse


# %% Functions
def table_to_spmtx(row_data, col_data, count_data):
    '''
    Convert a table to csr sparse matrix
    '''

    cb_u = list(np.sort(np.unique(row_data)))
    celltag_u = list(np.sort(np.unique(col_data)))

    data = count_data.tolist()
    row = pd.Categorical(row_data, categories= cb_u).codes
    col = pd.Categorical(col_data, categories = celltag_u).codes
    celltag_mat = scipy.sparse.csr_matrix((data, (row, col)), shape=(len(cb_u), len(celltag_u)))

    cells = np.array(cb_u)
    celltags = np.array(celltag_u)

    return(celltag_mat, cells, celltags)


def jaccard_similarities(mat):
    """Jaccard similarity of every pair of columns of a sparse binary matrix (authors' helper)."""
    #finds jaccard similarity between all pairs of columns
    cols_sum = mat.getnnz(axis=0)
    ab = mat.T * mat

    # for rows
    aa = np.repeat(cols_sum, ab.getnnz(axis=0))
    # for columns
    bb = cols_sum[ab.indices]

    similarities = ab.copy()
    similarities.data /= (aa + bb - ab.data)

    return(similarities)


def call_clones(jac_mat_low, cells, jac_th=0.6, return_graph = True):
    '''
    Performs CellTag clone calling and returns a clone table
    '''
    jac_mat = jac_mat_low > jac_th

    edge_df = pd.DataFrame(np.array(jac_mat.nonzero()).T)
    vertex_df = pd.DataFrame(cells)
    vertex_df['cb'] = vertex_df[0]
    vertex_df[0] = vertex_df.index
    
    #create clone graph
    g = ig.Graph.DataFrame(edges=edge_df, directed=False, vertices=vertex_df)
    g.vs.select(_degree = 0).delete()
    
    #call clones
    clones = g.components()

    
    #evaluate cols for clone table
    edge_den = [[g.induced_subgraph(i).density()]*len(i) for i in clones]
    clones_bc = [g.induced_subgraph(i).vs['cb'] for i in clones]
    clone_id = [[j+1]*len(i) for j,i in enumerate(clones_bc)]
    
    #create and return clone table
    clone_table = pd.concat([pd.DataFrame((i,j,k), index = ['clone.id','cell.bc','edge.den']).T for i,j,k in zip(clone_id,clones_bc,edge_den)])

    if(return_graph):
        return(g, clone_table)
        
    return(clone_table)


def ident_sparse_clones(clone_info, n_largest = 10, density_th = 0.2):
    '''
        Function for sparse clone identification. Takes clone meta data as input and returns sparse clone metadata as output.
        returns clone metadata for sparse clones
    '''
    clone_info_subset = clone_info.nlargest(n_largest, columns='size')
    clone_info_subset = clone_info_subset[clone_info_subset['edge.den'] < density_th].copy()

    if(len(clone_info_subset) == 0):
        print("No sparse clones found!")
        return(None)

    return(clone_info_subset)


def fix_sparse_clones(clone_graph, sparse_ids = None):
    '''Function to fix sparse clones and rebuild clone table. This takes in the original clone graph and list of sparse clone IDs and returns a new clone table.'''

    if(isinstance(sparse_ids, type(None))):
        print("No sparse clones found")
        return()

    new_clones = []
    edge_density = []
    og_clones = clone_graph.components()

    #define variables for cell number snaity check
    init_cells = sum([len(i) for i in og_clones])
    wasted_cells = 0
    new_cells = 0

    for i in range(len(og_clones)):

        #if sparse clone is encountered
        if(i in sparse_ids-1):
            idx_curr = i

            #extract clone
            sub_gr = clone_graph.induced_subgraph(og_clones[i])

            #extract maximum clique from clone and add to new_clones
            while sub_gr.ecount() > 0:
                new_idx = sub_gr.largest_cliques()[0]
                new_gr = sub_gr.induced_subgraph(new_idx)
                new_cb = new_gr.vs['cb']

                #add new cb to list
                new_clones.append(new_cb)

                #assert edge density is 1 and add to density list
                try:
                    assert(new_gr.density() == 1)
                except AssertionError:
                    print("Maximum clique density is less than 1, graph subsetting is incorrect")
                    return()

                edge_density.append([new_gr.density()]*len(new_cb))

                sub_gr.delete_vertices(new_idx)

            wasted_cells = wasted_cells + sub_gr.vcount()

        #add to clone list as normal if not sparse ID
        else:
            new_clones.append(clone_graph.induced_subgraph(og_clones[i]).vs['cb'])
            edge_density.append([clone_graph.induced_subgraph(og_clones[i]).density()]*len(og_clones[i]))

    #cell number sanity check
    new_cells = sum([len(i) for i in new_clones])

    try:
        assert(new_cells == (init_cells - wasted_cells))
    except AssertionError:
        print("Cell number sanity check failed!")
        return()

    clone_id = [[j+1]*len(i) for j,i in enumerate(new_clones)]
            
    #create and return clone table
    clone_table = pd.concat([pd.DataFrame((i,j,k), index = ['clone.id','cell.bc','edge.den']).T for i,j,k in zip(clone_id,new_clones,edge_density)])
    return(clone_table)

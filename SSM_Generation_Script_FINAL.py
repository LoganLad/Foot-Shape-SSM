# imports
import pandas as pd
import pyvista as pv
from pyvista import PolyData
import numpy as np
from sklearn.decomposition import PCA
import torch
from torchcpd import DeformableRegistration
import time
import vtk


############### save helpers for PLS / labels ###############

# clean the total data string of all apostrophes
def _clean_str(x):
    return str(x).strip().strip("'")

# define specified sex of subject as 1 (female) or 0 (male)
def _sex01(s):
    s = _clean_str(s).lower()
    return 1 if s.startswith("f") else 0

#############################################################


############### registration functions ###############

# iterative affine registration
def affine_reg(source_pv: PolyData, target_pv: PolyData, max_corresp_dist=10.0, max_iters=50):
    source_pts = np.asarray(source_pv.points, float)
    target_pts = np.asarray(target_pv.points, float)

    def to_poly(arr):
            pts = vtk.vtkPoints(); pts.SetNumberOfPoints(arr.shape[0])
            for i, p in enumerate(arr):
                 pts.SetPoint(i, float(p[0]), float(p[1]), float(p[2]))
            poly = vtk.vtkPolyData()
            poly.SetPoints(pts)
            return poly
    
    ICP = vtk.vtkIterativeClosestPointTransform()
    ICP.SetSource(to_poly(source_pts))
    ICP.SetTarget(to_poly(target_pts))
    ICP.GetLandmarkTransform().SetModeToRigidBody()
    ICP.SetMaximumNumberOfIterations(int(max_iters))
    ICP.StartByMatchingCentroidsOn()
    ICP.Modified()
    ICP.Update()

    # 4 x 4 VTK translation matrix:
    #
    #     R00   R01   R02   t1
    # M = R10   R11   R12   t2
    #     R20   R21   R22   t3
    #     0     0     0     1
    #
    # where the upper 3 x 3 is the rotation matrix and the final column is the translation vector
    M = ICP.GetMatrix()

    # conversion of 4 x 4 VTK matrix to NumPy array
    T = np.array([[M.GetElement(r, c) for c in range(4)] for r in range(4)], float)

    # add 1 to end of each source point co-ordinate to allow for transform to be applied
    source_pts_add1 = np.c_[source_pts, np.ones((len(source_pts), 1))]

    # apply ICP transform to source points, keeping only x, y, and z co-ordinates
    source_pts_transformed = (source_pts_add1 @ T.T)[:, :3]

    return source_pts_transformed

# coherent point drift non-rigid registration
def CPD_torch(meshes, reduced_meshes, reference_mesh, reference_shape, reference_faces, z_cut=None, rim_tol=0.003, max_iter=80):
    # define which hardware CPD algorithm should use:
    #   - torch allows use of GPU which is SIGNIFICANTLY faster than CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    matched_meshes = []

    h = median_edge_length(reference_mesh)
    betas = [3*h, 2*h, 1*h]
    lambdas = [10.0, 6.0, 3.0]
    outlier_w = 0.2

    ref_shape = reference_shape.astype(np.float32, copy = False)

    for i, mesh in enumerate(reduce_meshes):
        t0 = time.time()

        aligned_points = affine_reg(mesh, reference_mesh)
        X_np = aligned_points
        X_np = X_np.astype(np.float32, copy = False)

        Y_np = ref_shape.copy()
        for beta, lam in zip(betas, lambdas):
            reg = DeformableRegistration(X = X_np, Y = Y_np, brta = float(beta), lamb = float(lam), w = outlier_w, max_iter = int(max_iter), tolerance = 1e-5, device = device)
            Y_t, _ = reg.register()
            Y_np = Y_t.detach().cpu().numpy().astype(np.float32, copy = False)

        matched_meshes.append(pv.PolyData(Y_np, reference_faces))

        print(f"Mesh {i}: CPD (X={len(X_np)} pts, h={h:.6g}, "f"betas={[round(b,6) for b in betas]}) → {time.time()-t0:.2f}s")

    return matched_meshes

def reduce_meshes(meshes, target_faces):
    out = []
    for m in meshes:
        nf = max(int(m.n_faces), 1)
        keep = min(int(target_faces), nf)
        reduction = float(np.clip(1.0 - keep / nf, 0.0, 0.99))
        dm = m.decimate_pro(reduction, preserve_topology=True).clean()
        out.append(dm)
    return out

def median_edge_length(pv_mesh):
    e = pv_mesh.extract_all_edges()
    lines = e.lines.reshape(-1, 3)
    pts = e.points
    L = np.linalg.norm(pts[lines[:, 1]] - pts[lines[:, 2]], axis=1)
    return float(np.median(L)) if L.size else 0.0

def centroid_size(points: np.ndarray) -> float:
    c = points.mean(axis=0, keepdims=True)
    return float(np.sqrt(np.sum((points - c) ** 2)))

class subject:
    def __init__(self, ID_num, sex, height, weight, leg, data_origin):
        self.ID_num = ID_num
        self.sex = sex
        self.height = height
        self.weight = weight
        self.leg = leg
        self.data_origin = data_origin

        file_path_start = r'C:/Users/Logan Work/Foot SSM/'

        self.ID = ''
        if self.data_origin == 'Schuster':
            self.ID = 'schuster_' + str(self.ID_num)
            file_path_start = file_path_start + 'Schuster Scans/'

            if self.leg == 'Right':
                fBW_file_path = file_path_start + str(ID_num) + '_fBW_R.ply'
                mBW_file_path = file_path_start + str(ID_num) + '_mBW_R.ply'
            elif self.leg == 'Left':
                fBW_file_path = file_path_start + str(ID_num) + '_fBW_Lr.ply'
                mBW_file_path = file_path_start + str(ID_num) + '_mBW_Lr.ply'
            else:
                raise ValueError(f"Unexpected leg value: {self.leg}")

        self.fBW_mesh = pv.read(fBW_file_path).triangulate().clean()
        self.mBW_mesh = pv.read(mBW_file_path).triangulate().clean()

        self.fBW_surface_area = self.fBW_mesh.area
        self.mBW_surface_area = self.mBW_mesh.area

def obtain_scans():
    subjects = []
    for i in range(len(dataframe['ID'])):
        ID_num = dataframe['ID'][i]
        sex = dataframe['M/F'][i]
        height = dataframe['Height'][i]
        weight = dataframe['Weight'][i]
        leg = dataframe['Leg'][i]

        if isinstance(ID_num, str) and ID_num.startswith("'"):
            ID_num = ID_num.strip("'")
        if isinstance(sex, str) and sex.startswith("'"):
            sex = sex.strip("'")
        if isinstance(leg, str) and leg.startswith("'"):
            leg = leg.strip("'")

        sbj = subject(ID_num, sex, height, weight, leg, 'Schuster')
        subjects.append(sbj)

    meshes = [sbj.fBW_mesh for sbj in subjects]  # or sbj.fBW_mesh
    return meshes, subjects

def save_SSM():
    """
    Save everything needed for PCA-based work and PLS later.
    """
    save_name = input('Enter Name of File to Save: ').strip()

    ids          = np.array([_clean_str(s.ID_num) for s in subjects])
    sex_str      = np.array([_clean_str(s.sex)    for s in subjects])
    y_sex        = np.array([_sex01(s.sex)        for s in subjects], dtype=np.int8)
    height_cm    = np.array([float(s.height) if str(s.height) not in ["", "nan", "None"] else np.nan
                             for s in subjects], dtype=np.float32)
    weight_kg    = np.array([float(s.weight) if str(s.weight) not in ["", "nan", "None"] else np.nan
                             for s in subjects], dtype=np.float32)
    leg          = np.array([_clean_str(s.leg)    for s in subjects])

    # verts: (N, V, 3) from matched meshes
    verts = np.stack([m.points for m in matched_meshes]).astype(np.float32)  # N x V x 3

    # centroid sizes (computed on unscaled reduced meshes)
    cs     = centroid_sizes.astype(np.float32)
    log_cs = np.log(cs, out=np.empty_like(cs), where=cs > 0)

    # PCA objects
    modes_row = pca.components_.astype(np.float32)   # (k, 3V)
    modes_col = modes_row.T                          # (3V, k)
    mean_flat = μ.astype(np.float32)                 # (3V,)
    mean_pts  = mean_flat.reshape(-1, 3).astype(np.float32)

    meta = dict(
        reference_index=int(reference_index),
        data_origin="Schuster",
        centered="global-mean (center-only PCA prior to PCA fit)",
        scaled=False,             # no global scaling in this pipeline
        n_subjects=int(len(subjects)),
        n_points_per_mesh=int(verts.shape[1]),
        pca_n_components=int(pca.n_components_)
    )

    np.savez(
        save_name + ".npz",
        # geometry & PCA
        verts=verts,                         # (N, V, 3)  <-- for PLS on vertices
        mean=mean_flat,                      # (3V,)
        mean_pts=mean_pts,                   # (V, 3)
        modes=modes_row,                     # (k, 3V)
        modes_T=modes_col,                   # (3V, k)
        variance=pca.explained_variance_.astype(np.float32),
        faces=faces,                         # pyvista faces array

        # scores for PLS-on-scores
        scores=scores.astype(np.float32),

        # labels & covariates
        ids=ids,
        sex=sex_str,
        y_sex=y_sex,                         # 0=male, 1=female
        height_cm=height_cm,
        weight_kg=weight_kg,
        leg=leg,
        centroid_sizes=cs,
        log_centroid_sizes=log_cs,

        # small meta blob (object)
        meta=np.array(meta, dtype=object)
    )
    print(f"Saved → {save_name}.npz")

# CSV path
file_path1 = r'C:\Users\Logan Work\Foot SSM\Schuster Info\schuster_info.csv'
dataframe = pd.read_csv(file_path1)

# Load & pick meshes
meshes, subjects = obtain_scans()

# Reduce (UNSCALED)
reduced_meshes = reduce_meshes(meshes, target_faces=30000)

# Centroid sizes on unscaled, reduced meshes
centroid_sizes = np.array([centroid_size(m.points) for m in reduced_meshes], dtype=np.float32)

# Reference selection: closest area to average
avg_surface_area = float(np.mean([m.area for m in reduced_meshes]))
reference_index = 0
temp_ref_mesh = reduced_meshes[0]
temp_ref_diff = abs(temp_ref_mesh.area - avg_surface_area)
for i in range(len(reduced_meshes)):
    diff = abs(reduced_meshes[i].area - avg_surface_area)
    if diff < temp_ref_diff:
        reference_index = i
        temp_ref_diff = diff

reference_mesh = reduced_meshes[reference_index]
reference_shape = np.asarray(reference_mesh.points)
reference_faces = reference_mesh.faces.copy()

# CPD correspondence (UNSCALED inputs)
matched_meshes = CPD_torch(
    meshes,
    reduced_meshes,
    reference_mesh,
    reference_shape,
    reference_faces
)

# Feature matrix from matched meshes
verts = np.stack([m.points for m in matched_meshes]).astype(np.float32)   # (N, V, 3)
X = verts.reshape(len(matched_meshes), -1)                                # (N, 3V)

# PCA (center-only)
Xc = X - X.mean(axis=0, keepdims=True)
pca = PCA(n_components=20).fit(Xc)
scores = pca.transform(Xc)            # (N, k)
mean_f = X.mean(axis=0)               # (3V,)

# For saving
μ = mean_f
faces = matched_meshes[0].faces

save_SSM()
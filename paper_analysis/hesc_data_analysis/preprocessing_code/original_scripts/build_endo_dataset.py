"""Build the hPSC_diff_endo matrices with EXACTLY the hPSC recipe (exports/_probe_tmp/fanout_delta/HPSC_REPRODUCTION.md).

1. Cell QC: cellranger filtered_feature_bc_matrix.h5, pct_counts_mt < 20 and n_genes_by_counts >= 200.
2. clone_c5: singletCode on the per-read table (cellID, BC50StarcodeD8), min_umi_cutoff 5, umi_cutoff_ratio 0,
   umi_dominant_threshold 30, umi_diff_threshold 0; barcode = most unique UMIs, ties to the alphabetically first.
   clone_id: the same with singletCode defaults.
   env ENDO_UNION=1: singletCode is run ONCE on the pooled sheet of all samples and the across-sample criterion is applied (a cell with
   several barcodes whose barcode combination recurs only in another sample is a singlet): the statements of the collaborator tree's
   build_fm_fullsheet_rebuild.py from its single get_singlets call through the singlet table, executed verbatim (cell id made
   sample-unique, apply_cross_sample_rescue). Thresholds and the barcode of a cell are unchanged; obs gains criterion4_rescued (their name)
   for the cells kept by that criterion at the clone_c5 thresholds. Without the variable the build is the original one, one sample at a time.
3. Spliced layer: kb count --workflow=nac (cell.mtx = mature + ambiguous), cell set = the QC cells.
Outputs:
  datasets/twinfer_diff_endo/endo_counts_mito20_min200genes.h5ad
  datasets/twinfer_diff_endo/endo_kbnac_spliced_unspliced.h5ad
"""
# %% Imports
import os,sys,warnings
import numpy as np,pandas as pd,scanpy as sc,anndata as ad,scipy.sparse as ss,scipy.io as sio
warnings.filterwarnings("ignore")
# %% Settings
PROJECT=(os.environ.get("TWINFER_PROJECT_ROOT") or sys.exit("TWINFER_PROJECT_ROOT is not set: export TWINFER_PROJECT_ROOT (or source env.sh) first")); ROOT=os.path.join(PROJECT,"final_figure_data","hpsc_data_analysis","raw_data","Transcriptomic_Distance"); os.chdir(ROOT)
sys.path.insert(0,"pylibs")
from singletCode.get_singlets import get_singlets
CR=os.environ.get("ENDO_CR",os.path.join(PROJECT,"final_figure_data","real_data_analysis_and_melanoma","raw_data","hPSC_endo_cellranger_and_fastq_Hanxiao","cellranger_out"))
S3=os.environ.get("ENDO_S3","datasets/twinfer_diff_endo/sidereaction_d8/stepThree")   # starcode D8 read table per sample
KB=os.environ.get("ENDO_KB",os.path.join(ROOT,"datasets","twinfer_diff_endo","kb_nac"))
OUTD=os.environ.get("ENDO_OUT","datasets/twinfer_diff_endo"); PREFIX=os.environ.get("ENDO_PREFIX","endo")
SAMPLES=dict(kv.split(":") for kv in os.environ.get("ENDO_SAMPLES","endo_T0:T0,endo_T15:T15").split(","))   # stepThree sample name -> timepoint label
CRDIR=dict(kv.split(":") for kv in os.environ.get("ENDO_CRDIR","endo_T0:endo_T0,endo_T15:endo_T1").split(","))   # cellranger folder names on disk (the T15 sample is filed as endo_T1)

UNION=os.environ.get("ENDO_UNION","")=="1"
FMDIR=os.environ.get("ENDO_FMDIR","/projects/b1255/hzhang/TwINFER_KA/code/TwINFER/paper_analysis/real_data_analysis_and_melanoma/preprocessing_code/FateMap_FM01_FM06_Watermelon")

# %% Functions
def union_singlets(**kw):
    """singletCode once on the pooled sheet of all samples, then the across-sample criterion (see the docstring).
    Returns {sample: singlet cellIDs} and {sample: cellIDs kept by the across-sample criterion}."""
    import textwrap,singletCode
    if FMDIR not in sys.path: sys.path.insert(0,FMDIR)
    from singletcode_cross_sample_rescue import apply_cross_sample_rescue
    src=open(f"{FMDIR}/build_fm_fullsheet_rebuild.py").read().split("\n")
    a=[i for i,l in enumerate(src) if "good, _ = singletCode.get_singlets(sheet, dataset_name=ds, **kw)" in l]; b=[i for i,l in enumerate(src) if 'sing = good[good["label"] == "Singlet"]' in l]
    assert len(a)==1 and len(b)==1 and 0<b[0]-a[0]<10,(a,b); code=textwrap.dedent("\n".join(src[a[0]:b[0]+1])); assert "apply_cross_sample_rescue(good)" in code and '"\\t"' in code
    frames=[]
    for s in SAMPLES:
        r=pd.read_csv(f"{S3}/{s}/stepThreeStarcodeShavedReads.txt",sep="\t",usecols=["cellID","BC50StarcodeD8"]); r.columns=["cellID","barcode"]; r["sample"]=s; frames.append(r)
    sheet=pd.concat(frames,ignore_index=True); singletCode.check_sample_sheet(sheet)
    E=dict(singletCode=singletCode,apply_cross_sample_rescue=apply_cross_sample_rescue,sheet=sheet,ds=PREFIX,kw=kw); exec(code,E); sing,resc=E["sing"],E["rescued"]
    assert set(sing["sample"])<=set(SAMPLES) and all(len(x)==2 for x in resc)
    return {s:set(sing.loc[sing["sample"]==s,"cellID"]) for s in SAMPLES},{s:{c for ss,c in resc if ss==s} for s in SAMPLES}

def clones(sample,cells=None,**kw):
    """Clone barcode of every cell: the most frequent barcode among its UMIs (ties by barcode), for the singlet cells found by singletCode (or for ``cells`` when given)."""
    raw=pd.read_csv(f"{S3}/{sample}/stepThreeStarcodeShavedReads.txt",sep="\t",usecols=["cellID","UMI","BC50StarcodeD8"])
    raw.columns=["cellID","UMI","barcode"]
    if cells is None:                                         # the original call: one sample at a time
        sh=raw[["cellID","barcode"]].copy(); sh["sample"]=sample
        sl,_=get_singlets(sh,**kw)
        cells=set(sl.cellID[sl.label=="Singlet"])
    u=raw[raw.cellID.isin(cells)].drop_duplicates(["cellID","UMI","barcode"]).groupby(["cellID","barcode"]).size().rename("n").reset_index()
    return u.sort_values(["cellID","n","barcode"],ascending=[True,False,True]).groupby("cellID").barcode.first()

# %% Run
if UNION:
    U5,R5=union_singlets(min_umi_cutoff=5,umi_cutoff_ratio=0.0,umi_dominant_threshold=30,umi_diff_threshold=0); UD,RD=union_singlets()
    print("union of the samples; cells kept by the across-sample criterion (clone_c5 thresholds, singletCode defaults):",{s:(len(R5[s]),len(RD[s])) for s in SAMPLES},flush=True)
blocks=[]
for s,tp in SAMPLES.items():
    A=sc.read_10x_h5(f"{CR}/{CRDIR[s]}/outs/filtered_feature_bc_matrix.h5"); A.var_names_make_unique()
    A.var["mt"]=A.var_names.str.startswith("MT-")
    sc.pp.calculate_qc_metrics(A,qc_vars=["mt"],inplace=True,percent_top=None,log1p=False)
    A=A[(A.obs.pct_counts_mt<20)&(A.obs.n_genes_by_counts>=200)].copy()
    bc=A.obs_names.str.replace("-1","",regex=False)
    c5=clones(s,cells=(U5[s] if UNION else None),min_umi_cutoff=5,umi_cutoff_ratio=0.0,umi_dominant_threshold=30,umi_diff_threshold=0)
    cid=clones(s,cells=(UD[s] if UNION else None))            # singletCode defaults
    A.obs["cell_id"]=bc.values; A.obs["timepoint"]=tp
    A.obs["clone_c5"]=pd.Series(bc,index=A.obs_names).map(c5).values
    A.obs["clone_id"]=pd.Series(bc,index=A.obs_names).map(cid).values
    A.obs_names=[f"{tp}_{x}" for x in A.obs_names]
    if UNION: A.obs["criterion4_rescued"]=pd.Series(bc,index=A.obs_names).isin(R5[s]).values
    A.obs=A.obs[["cell_id","clone_c5","clone_id","n_genes_by_counts","pct_counts_mt","timepoint","total_counts","total_counts_mt"]+(["criterion4_rescued"] if UNION else [])]
    v=A.obs.clone_c5.dropna().value_counts()
    print(f"{s} -> {tp}: QC cells {A.n_obs}; clone_c5 cells {int(A.obs.clone_c5.notna().sum())}, clone_id cells {int(A.obs.clone_id.notna().sum())}; "
          f"clones 2-50 {int(((v>=2)&(v<=50)).sum())} over {int(v[(v>=2)&(v<=50)].sum())} cells",flush=True)
    blocks.append(A)
C=ad.concat(blocks,join="outer"); C.X=C.X.tocsr() if ss.issparse(C.X) else ss.csr_matrix(C.X)
for c in ("clone_c5","clone_id","timepoint"): C.obs[c]=C.obs[c].astype("category")
C.write_h5ad(f"{OUTD}/{PREFIX}_counts_mito20_min200genes.h5ad")
print("counts written:",C.shape,flush=True)

# %% spliced layer, cell set = the QC cells
# %% spliced layer, cell set = the QC cells
# %% spliced layer, cell set = the QC cells
# spliced layer, cell set = the QC cells
genes=None; lay={k:[] for k in ("cell","nascent","mature","ambiguous")}; keep_rows=[]
for s,tp in SAMPLES.items():
    d=f"{KB}/{s}/counts_unfiltered"
    bcs=pd.Index([l.strip() for l in open(f"{d}/cells_x_genes.barcodes.txt")])
    ids=[l.strip() for l in open(f"{d}/cells_x_genes.genes.txt")]
    nms=[l.strip().split("\t")[-1] for l in open(f"{d}/cells_x_genes.genes.names.txt")]
    if genes is None: genes=(ids,nms)
    else: assert ids==genes[0], f"{s}: gene order differs"
    m=(C.obs.timepoint==tp).to_numpy(); want=pd.Index(C.obs.cell_id[m].astype(str))
    pos=bcs.get_indexer(want); miss=int((pos<0).sum())
    print(f"{s}: QC cells {m.sum()}, kb barcodes {len(bcs)}, missing in kb {miss}",flush=True)
    keep_rows.append(np.flatnonzero(m)[pos>=0])
    for k in lay:
        X=sio.mmread(f"{d}/cells_x_genes.{k}.mtx").tocsr()
        lay[k].append(X[pos[pos>=0]])
rows=np.concatenate(keep_rows)
obs=C.obs.iloc[rows].copy()
var=pd.DataFrame(index=pd.Index(genes[1]).astype(str)); var["gene_id"]=genes[0]; var["gene_symbol"]=genes[1]
S=ad.AnnData(X=ss.vstack(lay["cell"]).tocsr(),obs=obs,var=var)
S.var_names_make_unique()
S.layers["spliced"]=S.X.copy(); S.layers["unspliced"]=ss.vstack(lay["nascent"]).tocsr()
S.layers["mature"]=ss.vstack(lay["mature"]).tocsr(); S.layers["ambiguous"]=ss.vstack(lay["ambiguous"]).tocsr()
S.write_h5ad(f"{OUTD}/{PREFIX}_kbnac_spliced_unspliced.h5ad")
print("spliced written:",S.shape,flush=True)

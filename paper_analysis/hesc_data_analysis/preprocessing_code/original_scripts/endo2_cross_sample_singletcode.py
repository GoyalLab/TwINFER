"""Endoderm datasets (0 h / 15 h; default the 2-way run, env ENDO_S3 / ENDO_SAMPLES / ENDO_H5 for another build): singletCode on the UNION of both samples with the across-sample criterion applied, against the build
one sample at a time (helpers/build_endo_dataset.py without ENDO_UNION; a cell's barcode = the one with the most unique UMIs).
The union procedure is the corrected sequence of the collaborator tree, executed verbatim: the statements of
preprocessing_code/FateMap_FM01_FM06_Watermelon/build_fm_fullsheet_rebuild.py from the single get_singlets call on the whole sheet through the
clone label (cell id made sample-unique, apply_cross_sample_rescue of singletcode_cross_sample_rescue.py; their fatemap_clone_singletcode =
all barcodes of a singlet cell, sorted and concatenated).
Thresholds = our build's (min_umi_cutoff 5, umi_cutoff_ratio 0, umi_dominant_threshold 30, umi_diff_threshold 0), barcode column BC50StarcodeD8.
env INPUT = reads (every read is a row, as our build; default) | umis (rows deduplicated by cellID, UMI, barcode).
Checks: with INPUT=reads the cells called singlets before the across-sample step, and their barcodes by the build's rule, must equal clone_c5
of the dataset file for the cells not flagged criterion4_rescued; when the file carries that flag, clone_c5 must also equal the calls with the
step. Reads only; writes <OUT>/clone_labels_union_<INPUT>.csv when env OUT is set."""
# %% Imports
import os,sys,io,contextlib,textwrap,numpy as np,pandas as pd
# %% Settings
PROJECT=(os.environ.get("TWINFER_PROJECT_ROOT") or sys.exit("TWINFER_PROJECT_ROOT is not set: export TWINFER_PROJECT_ROOT (or source env.sh) first")); ROOT=os.path.join(PROJECT,"final_figure_data","hesc_data_analysis","raw_data","Transcriptomic_Distance"); os.chdir(ROOT)
try: import singletCode
except ImportError: sys.path.append("pylibs"); import singletCode
KA=os.path.join(os.environ.get("TWINFER_CODE_ROOT") or os.path.join(PROJECT,"code","TwINFER"),"paper_analysis","real_data_analysis_and_melanoma"); FMDIR=f"{KA}/preprocessing_code/FateMap_FM01_FM06_Watermelon"
sys.path.insert(0,FMDIR); from singletcode_cross_sample_rescue import apply_cross_sample_rescue
sys.path.insert(0,f"{KA}/analysis_code/covariance_decomposition"); from real_data_units import clone_strings,read_h5_group
INPUT=os.environ.get("INPUT","reads"); assert INPUT in ("reads","umis"); S3=os.environ.get("ENDO_S3","datasets/twinfer_2way_endo/sidereaction/stepThree")
SAMPLES=dict(kv.split(":") for kv in os.environ.get("ENDO_SAMPLES","TwINFER_endoT0:T0,TwINFER_endoT15:T15").split(","))      # stepThree sample name -> timepoint label
H5=os.environ.get("ENDO_H5","datasets/twinfer_2way_endo/endo2_counts_mito20_min200genes.h5ad"); assert sorted(SAMPLES.values())==["T0","T15"]
BCCOL=os.environ.get("ENDO_BCCOL","BC50StarcodeD8"); OTHER=os.environ.get("ENDO_OTHER_TABLES","")=="1"      # ENDO_OTHER_TABLES=1: barcode tables that are not those the dataset file was built from (no equality checks)
KW=dict(min_umi_cutoff=5,umi_cutoff_ratio=0.0,umi_dominant_threshold=30,umi_diff_threshold=0)
if os.environ.get("ENDO_KW"):      # other thresholds: "min_umi_cutoff,umi_cutoff_ratio,umi_dominant_threshold,umi_diff_threshold"
    _k=os.environ["ENDO_KW"].split(","); KW=dict(min_umi_cutoff=int(_k[0]),umi_cutoff_ratio=float(_k[1]),umi_dominant_threshold=int(_k[2]),umi_diff_threshold=int(_k[3]))
# ---- the corrected union sequence, verbatim from build_fm_fullsheet_rebuild.py
src=open(f"{FMDIR}/build_fm_fullsheet_rebuild.py").read().split("\n"); a=[i for i,l in enumerate(src) if "good, _ = singletCode.get_singlets(sheet, dataset_name=ds, **kw)" in l]; b=[i for i,l in enumerate(src) if 'clone = sing.groupby(["sample", "cellID"])["barcode"].apply(' in l]
assert len(a)==1 and len(b)==1 and 0<b[0]-a[0]<12, (a,b); UNION=textwrap.dedent("\n".join(src[a[0]:b[0]+1])); assert "apply_cross_sample_rescue(good)" in UNION and '"\\t"' in UNION
# ---- the build rule for the barcode of a cell (most unique UMIs, ties alphabetical), verbatim from helpers/build_endo_dataset.py
bs=open("helpers/build_endo_dataset.py").read().split("\n"); u1=[l for l in bs if l.strip().startswith("u=raw[raw.cellID.isin(cells)]")]; u2=[l for l in bs if l.strip().startswith("return u.sort_values(")]; assert len(u1)==1 and len(u2)==1
ns={}; exec("def top_label(raw,cells):\n"+u1[0]+"\n"+u2[0],ns); top_label=ns["top_label"]
raws={}; frames=[]
for s in SAMPLES:
    raw=pd.read_csv(f"{S3}/{s}/stepThreeStarcodeShavedReads.txt",sep="\t",usecols=["cellID","UMI",BCCOL]); raw=raw[["cellID","UMI",BCCOL]]; raw.columns=["cellID","UMI","barcode"]; raws[s]=raw
    rows=raw if INPUT=="reads" else raw.drop_duplicates(["cellID","UMI","barcode"]); sh=rows[["cellID","barcode"]].copy(); sh["sample"]=s; frames.append(sh)
sheet=pd.concat(frames,ignore_index=True); print(f"INPUT={INPUT}: sheet rows "+", ".join(f"{s} {int((sheet['sample']==s).sum()):,}" for s in SAMPLES),flush=True)
CATS=os.environ.get("ENDO_CATEGORIES")=="1" and bool(os.environ.get("OUT"))      # ENDO_CATEGORIES=1 (with OUT): singletCode also saves its singlet categories; the table then carries a clone label by category
if CATS: os.makedirs(os.environ["OUT"],exist_ok=True); KW=dict(KW,output_path=os.environ["OUT"],save_all_singlet_categories=True)
E=dict(singletCode=singletCode,apply_cross_sample_rescue=apply_cross_sample_rescue,sheet=sheet,ds="endo2",kw=KW)
with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()): singletCode.check_sample_sheet(sheet); exec(UNION,E)
good,rescued,sing,clone=E["good"],E["rescued"],E["sing"],E["clone"]; assert all(len(x)==2 for x in rescued)
# ---- our QC cells
obs=read_h5_group(H5,"obs"); tp=obs["timepoint"].astype(str).to_numpy(); cid=obs["cell_id"].astype(str).to_numpy(); c5=clone_strings(obs["clone_c5"])
key=pd.Index([f"{t}|{c}" for t,c in zip(tp,cid)]); assert key.is_unique; shipped=pd.Series(c5,index=key)
flag=obs["criterion4_rescued"].to_numpy().astype(bool) if "criterion4_rescued" in obs.columns else np.zeros(len(obs),bool); built=shipped.where(~flag,"")      # the calls one sample at a time
# %% Functions
def to_series(d):                                           # {(sample, cellID): label} -> series over our QC cells ('' = none)
    """Series over the QC cells ('' = no clone) from a {(sample, cellID): label} dictionary."""
    out=pd.Series("",index=key); k=pd.Index([f"{SAMPLES[s]}|{c}" for s,c in d.keys()]); v=np.array(list(d.values()),dtype=object); m=k.isin(key); out.loc[k[m]]=v[m]; return out
# %% Run
sing_cells={s:set(sing.loc[sing["sample"]==s,"cellID"]) for s in SAMPLES}; resc={s:{c for ss,c in rescued if ss==s} for s in SAMPLES}; assert all(resc[s]<=sing_cells[s] for s in SAMPLES)
joined=dict(clone.items())                                  # label: joined sorted barcodes, after the across-sample step
top={}; top_pre={}
for s in SAMPLES:
    t=top_label(raws[s],sing_cells[s]); top.update({(s,c):b for c,b in t.items()}); top_pre.update({(s,c):b for c,b in t.items() if c not in resc[s]})
L={"union, clone_c5 rule, before the across-sample step":to_series(top_pre),"union, clone_c5 rule, with the across-sample step":to_series(top),
   "union, fatemap_clone_singletcode rule, before the across-sample step":to_series({k:v for k,v in joined.items() if k[1] not in resc[k[0]]}),"union, fatemap_clone_singletcode rule, with the across-sample step":to_series(joined)}
if INPUT=="reads" and not OTHER:                            # one call on the union must give the build one sample at a time back before the across-sample step
    pre=L["union, clone_c5 rule, before the across-sample step"]; d=int((pre!=built).sum()); print(f"cells whose label differs from clone_c5 one sample at a time, before the across-sample step: {d:,} of {len(built):,}"); assert d==0, "the union call does not reproduce the build one sample at a time"
    if flag.any():
        d2=int((L["union, clone_c5 rule, with the across-sample step"]!=shipped).sum()); print(f"cells whose label differs from clone_c5 of the dataset file, with the across-sample step: {d2:,} of {len(shipped):,}"); assert d2==0, "the dataset file does not carry the union calls"
def stats(lab):
    """Counts of a label series: cells with a clone and twin pairs per time point, clones in both samples and cross-sample twin pairs."""
    o={}
    for t in ("T0","T15"):
        l=lab[(lab.index.str.startswith(t+"|"))&(lab!="")]; v=l.value_counts(); o[f"{t} cells with a clone"]=len(l); o[f"{t} twin pairs"]=int((v*(v-1)//2).sum())
    v0=lab[(lab.index.str.startswith("T0|"))&(lab!="")].value_counts(); v1=lab[(lab.index.str.startswith("T15|"))&(lab!="")].value_counts(); sh=v0.index.intersection(v1.index)
    o["clones in both samples"]=len(sh); o["cross-sample twin pairs"]=int((v0.loc[sh]*v1.loc[sh]).sum()); return o
rows=[{"calls":"one sample at a time (clone_c5 rule)",**stats(built)}]+[{"calls":n,**stats(l)} for n,l in L.items()]
inq={s:len({f"{SAMPLES[s]}|{c}" for c in resc[s]}&set(key)) for s in SAMPLES}
infile={s:int((shipped.reindex([f"{SAMPLES[s]}|{c}" for c in resc[s]]).fillna("")!="").sum()) for s in SAMPLES}
print(f"dataset file {H5}: column criterion4_rescued {'present' if 'criterion4_rescued' in obs.columns else 'absent'}; cells kept by the across-sample step that carry clone_c5 in the file: "+", ".join(f"{SAMPLES[s]} {infile[s]} of {len(resc[s])}" for s in SAMPLES)); nb=sing[sing["cellID"].isin(set().union(*resc.values()))].groupby(["sample","cellID"])["barcode"].nunique()
print("cells made singlets by the across-sample step: "+", ".join(f"{SAMPLES[s]} {len(resc[s]):,} ({inq[s]:,} among the QC cells)" for s in SAMPLES)+f"; barcodes per such cell: {dict(nb.value_counts().sort_index())}")
with pd.option_context("display.width",250,"display.max_colwidth",90): print(pd.DataFrame(rows).set_index("calls").to_string())
if os.environ.get("OUT"):
    os.makedirs(os.environ["OUT"],exist_ok=True); f=f"{os.environ['OUT']}/clone_labels_union_{INPUT}.csv"
    pd.DataFrame({"cell":obs.index.astype(str),"timepoint":tp,"clone_c5_one_sample_at_a_time":built.to_numpy(),"clone_c5_union":L["union, clone_c5 rule, with the across-sample step"].to_numpy(),"fatemap_clone_singletcode_union":L["union, fatemap_clone_singletcode rule, with the across-sample step"].to_numpy(),
                  "across_sample_step":[(k.split("|")[1] in resc[{v:kk for kk,v in SAMPLES.items()}[k.split("|")[0]]]) for k in key]}).to_csv(f,index=False); print("wrote",f)
    if CATS:      # clone label by singletCode's own category: one barcode -> that barcode; recurring combination (within a sample or across samples) -> the combination;
        # one dominant barcode (the others are ambient by that criterion) -> the dominant barcode alone
        O=os.environ["OUT"]; rd=lambda s,k: {l.strip() for l in open(f"{O}/endo2__{s}__{k}.txt") if l.strip()}
        dom={s:rd(s,"dominant_umi_singlets") for s in SAMPLES}; one={s:rd(s,"single_barcode_singlets") for s in SAMPLES}; multi={s:rd(s,"multi_barcode_singlets") for s in SAMPLES}
        assert all(not (dom[s]&one[s]) and not (dom[s]&multi[s]) and (dom[s]|one[s]|multi[s]|resc[s])==sing_cells[s] for s in SAMPLES), "singletCode's category files do not add up to the singlets"
        inv={v:kk for kk,v in SAMPLES.items()}; isdom=np.array([k.split("|")[1] in dom[inv[k.split("|")[0]]] for k in key])
        T=pd.read_csv(f,keep_default_na=False); T["singlet_category"]=np.where(T.fatemap_clone_singletcode_union=="","",np.where(isdom,"dominant barcode",np.where(T.across_sample_step,"combination across samples",np.where(T.fatemap_clone_singletcode_union.str.len()>T.clone_c5_union.str.len(),"combination in a sample","one barcode"))))
        T["clone_by_singlet_category"]=np.where(isdom,T.clone_c5_union,T.fatemap_clone_singletcode_union); T.to_csv(f,index=False)
        print("QC cells by singlet category:",T[T.singlet_category!=""].groupby(["timepoint","singlet_category"]).size().to_dict()); print("clone label by category:",stats(pd.Series(T.clone_by_singlet_category.to_numpy(),index=key)))
        for s in SAMPLES: print(s,open(f"{O}/endo2__{s}_singlets_stats.csv").read().strip().split("\n")[-1])

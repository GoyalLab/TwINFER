"""Build the ChIP-restricted candidate set: max per-experiment score >= 100 over the system's cell class,
TSS +/- 5 kb. Prints the section-A8 table. ARG: fm06|larry24|hpsc. Writes candidates_{DS}.tsv."""
import os,sys,glob,csv,collections,pickle,numpy as np,pandas as pd,scipy.sparse as sp
sys.path.insert(0,"/gpfs/projects/b1255/yscher/Transcriptomic Distance/exports/_probe_tmp/fanout_delta"); import pp_data
ROOT="/gpfs/projects/b1255/yscher/Transcriptomic Distance"; os.chdir(ROOT)
DS=sys.argv[1]; LO=int(os.environ.get("BASE_LO","2")); TAG=(("_"+os.environ["BASE_T"]) if os.environ.get("BASE_T") else "")+{1:"_all",0:"_qc"}.get(LO,""); THR=float(os.environ.get("CHIP_THR","100")); DET=0.05
GEN={"endo2":"hg38","fm06":"hg38","fm01":"hg38","fm08":"hg38","hs054":"hg38","wmnaive":"hg38","wmlag":"hg38","wmlate":"hg38","gendo":"hg38","glarry24":"mm10","glarry46":"mm10","hpsc":"hg38","endo":"hg38","larry24":"mm10"}[DS]
CLASS={"endo2":"Pluripotent stem cell","fm06":"Epidermis","fm01":"Epidermis","fm08":"Epidermis","hs054":"Pancreas","wmnaive":"Breast","wmlag":"Breast","wmlate":"Breast","gendo":"Pluripotent stem cell","glarry24":"Blood","glarry46":"Blood","hpsc":"Pluripotent stem cell","endo":"Pluripotent stem cell","larry24":"Blood"}[DS]   # ChIP-Atlas files hESC-derived endoderm under Pluripotent stem cell
mouse = DS in ("larry24","glarry24","glarry46"); case=(lambda g:g.capitalize()) if mouse else (lambda g:g.upper())
CH="resources/reference/chipatlas5"
# --- SRX -> cell class
# env CHIP_CELLS=hpsc_endoderm (endoderm datasets: hPSCs in endoderm differentiation medium): inside the class keep only undifferentiated hESC / iPSC
# lines and hESC-derived endoderm or mesendoderm; env CAND_SUFFIX is appended to the output file name.
import re as _re
ANY=os.environ.get("CHIP_CELLS","")=="any"      # CHIP_CELLS=any: ChIP experiments of every cell class (no cell-type restriction)
CELLS={"":None,"any":None,"hpsc_endoderm":(lambda c: bool(_re.search(r"endoderm",c,_re.I)) or (bool(_re.match(r"(hESC|hES |ES cells|iPS cells|KhES)",c)) and not _re.search(r"derived|differentiated",c,_re.I)))}[os.environ.get("CHIP_CELLS","")]
TAG+=os.environ.get("CAND_SUFFIX",""); kept_types=collections.Counter()
keep_srx=set(); n_meta=0
with open("resources/reference/chipatlas/experimentList.tab",encoding="utf-8",errors="replace") as f:
    for line in f:
        p=line.rstrip("\n").split("\t")
        if len(p)<6: continue
        n_meta+=1
        if p[1]==GEN and p[2]=="TFs and others" and (ANY or p[4]==CLASS) and (CELLS is None or CELLS(p[5])): keep_srx.add(p[0]); kept_types[p[5]]+=1
print(f"{DS}: genome {GEN}, cell class {CLASS!r}; {len(keep_srx):,} in-class TF experiments of {n_meta:,} metadata rows",flush=True)
if CELLS is not None:
    print(f"  cell types kept ({os.environ['CHIP_CELLS']}): "+"; ".join(f"{k} {v}" for k,v in kept_types.most_common()),flush=True)
    assert {"hESC derived endodermal cells","hESC derived mesendodermal cells","hESC H1","iPS cells"}<=set(kept_types) and not any(_re.search(r"neural|cardiac|hepat|pancrea|PGCLC|NT2|NCCIT|NTERA",k) for k in kept_types), "cell-type filter"
# --- detected genes
def detected():
    if DS in ("endo","endo2"):
        import h5py
        h=h5py.File({"endo":os.environ.get("ENDO_H5","datasets/twinfer_diff_endo/endo_kbnac_spliced_unspliced.h5ad"),"endo2":("datasets/twinfer_2way_endo/endo2_counts_mito20_min200genes.h5ad" if os.environ.get("PP_COUNTS","standard")=="standard" else "datasets/twinfer_2way_endo/endo2_kbnac_spliced_unspliced.h5ad")}[DS],"r"); STD=(DS=="endo2" and os.environ.get("PP_COUNTS","standard")=="standard")      # endo2: the standard count matrix unless PP_COUNTS=spliced
        def ix(g):
            G=h[g]; k=G.attrs.get("_index","_index"); return np.array(G[k]).astype(str)
        def col(c):
            G=h["obs"][c]
            if isinstance(G,h5py.Group):
                cats=np.array(G["categories"]).astype(str); codes=np.array(G["codes"])
                return np.where(codes<0,"nan",cats[np.clip(codes,0,len(cats)-1)])
            return np.array(G).astype(str)
        VN=list(ix("var")); tp=col("timepoint"); cl=col("clone_c5")
        # base = the sample with more within-sample twin pairs (sum of C(n,2) over clones of size 2-50), as in the spec
        best=None
        for t in sorted(set(tp)):
            vc=pd.Series(cl[(tp==t)&(cl!="nan")]).value_counts(); vc=vc[vc>=2]
            npairs=int((vc*(vc-1)//2).sum()); print(f"  endo {t}: within-sample twin pairs {npairs}",flush=True)
            if best is None or npairs>best[1]: best=(t,npairs)
        t=os.environ.get("BASE_T") or best[0]; print(f"  endo base sample for detection: {t}{' (forced)' if os.environ.get('BASE_T') else ''}",flush=True)
        sel=(tp==t)&(cl!="nan"); c=pd.Series(cl[sel]).value_counts(); ok=set(c[c>=LO].index)
        rr=np.where(tp==t)[0] if LO==0 else np.where(sel&np.isin(cl,list(ok)))[0]   # LO=0: every QC cell of the sample
        L=h["X"] if STD else h["layers"]["spliced"]; ip=np.array(L["indptr"]); ind=L["indices"]; cnt=np.zeros(len(VN),np.int64)
        for r_ in rr:
            a_,b_=int(ip[r_]),int(ip[r_+1]); cnt[np.unique(ind[a_:b_])]+=1
        return [g for g,v in zip(VN,cnt/len(rr)) if v>=DET], len(rr), len(ok)
    if DS in ("glarry24","glarry46"):                    # gzu's LARRY build: every cell of the scored time point with a clone barcode
        import anndata as ad
        A=ad.read_h5ad("/projects/b1255/hzhang/TwINFER_KA/finalized_data/LARRY_data/annotated/filtered_annotated_k15.h5ad",backed="r"); VN=list(A.var_names)
        t=A.obs["Time point"].astype(str).to_numpy(); k=A.obs["larry_clone_singletcode"].astype(str).to_numpy(); rr=np.where((t==("4" if DS=="glarry24" else "6"))&(k!="nan"))[0]
        det=np.asarray((sp.csr_matrix(A[rr].X)>0).mean(0)).ravel()
        return [g for g,v in zip(VN,det) if v>=DET], len(rr), len(set(k[rr]))
    if DS in pp_data.MTX:                                  # gzu's qc_filtered matrices; two-sample datasets detect on the scored sample
        import scipy.io as sio
        dd,mtx,h5,labcol,samp=pp_data.MTX[DS]; qc=f"{pp_data.FD}/{dd}/qc_filtered"
        X=sio.mmread(f"{qc}/{mtx}").tocsr(); gn=np.array(open(f"{qc}/genes.txt").read().split())
        obs=pd.read_csv(f"{qc}/obs_metadata.csv",index_col=0)
        if X.shape[0]!=len(obs): X=X.T.tocsr()
        assert X.shape==(len(obs),len(gn))
        cl=obs["fatemap_clone_singletcode"].astype(str); keep=(cl.str.len()>0)&(cl!="nan")
        if samp is not None: keep&=obs[samp[0]].astype(str)==samp[1][pp_data.SYS[DS]["B"]]
        d=pd.DataFrame(dict(cell_id=obs.index.to_numpy(),clone_id=cl.to_numpy()))[keep.to_numpy()]
        c=d.clone_id.value_counts(); d=d[d.clone_id.isin(c[(c>=2)&(c<=50)].index if LO==2 else c.index)].reset_index(drop=True)   # LO=1: every cell with a clone barcode
        det=np.asarray((X[obs.index.get_indexer(d.cell_id)]>0).mean(0)).ravel()
        return [g for g,v in zip(gn,det) if v>=DET], len(d), d.clone_id.nunique()
    if DS=="larry24" and LO==1:                      # every day-4 cell with a clone barcode
        import anndata as ad
        A=ad.read_h5ad("datasets/larry/larry_unscrubbed_mito20_hamming3_singletcode_min200genes.h5ad",backed="r"); VN=list(A.var_names)
        t=A.obs["Time point"].astype(str).to_numpy(); k=A.obs["clone_id"].astype(str).to_numpy(); rr=np.where((t=="4")&(k!="nan"))[0]
        det=np.asarray((sp.csr_matrix(A[rr].X)>0).mean(0)).ravel()
        return [g for g,v in zip(VN,det) if v>=DET], len(rr), len(set(k[rr]))
    if DS=="larry24":
        import anndata as ad
        ck=pickle.load(open(glob.glob("exports/*/larry_log1pPF_stable24_det5_p4a24_corrhigh_24/stage_inputs_checkpoint.pkl")[0],"rb"))
        A=ad.read_h5ad("datasets/larry/larry_unscrubbed_mito20_hamming3_singletcode_min200genes.h5ad",backed="r"); VN=list(A.var_names)
        m=ck["all_t2_measurements"].reset_index(drop=True).copy()
        m["clone_id"]=m.clone_id.astype(str).str.replace(r"_p\d+_t\d+$","",regex=True)
        b=np.where(m.cell_id.isin(A.obs_names),m.cell_id,m.cell_id.str.split(":").str[-1]); rr=A.obs_names.get_indexer(b); o=np.argsort(rr)
        det=np.asarray((sp.csr_matrix(A[rr[o]].X)[np.argsort(o)]>0).mean(0)).ravel()
        return [g for g,v in zip(VN,det) if v>=DET], len(m), m.clone_id.nunique()
    import h5py
    h=h5py.File("datasets/twinfer2026_run1plus2/twinfer2026_run1plus2_kbnac_spliced_unspliced.h5ad","r")
    def ix(g):
        G=h[g]; k=G.attrs.get("_index","_index"); return np.array(G[k]).astype(str)
    def col(c):
        G=h["obs"][c]
        if isinstance(G,h5py.Group):
            cats=np.array(G["categories"]).astype(str); codes=np.array(G["codes"])
            return np.where(codes<0,"nan",cats[np.clip(codes,0,len(cats)-1)])   # code -1 = missing
        return np.array(G).astype(str)
    VN=list(ix("var")); tp=col("timepoint"); cl=col("clone_c5")
    sel=(tp=="T15")&(cl!="nan"); c=pd.Series(cl[sel]).value_counts(); ok=set(c[c>=LO].index)
    rr=np.where(tp=="T15")[0] if LO==0 else np.where(sel&np.isin(cl,list(ok)))[0]   # LO=0: every QC cell of the sample
    L=h["layers"]["spliced"]; ip=np.array(L["indptr"]); ind=L["indices"]; cnt=np.zeros(len(VN),np.int64)
    for r_ in rr:
        a_,b_=int(ip[r_]),int(ip[r_+1]); cnt[np.unique(ind[a_:b_])]+=1
    return [g for g,v in zip(VN,cnt/len(rr)) if v>=DET], len(rr), len(ok)
seen_l,ncell,nclone = detected(); seen=set(seen_l)
TFS={case(l.strip()) for l in open("resources/reference/tf_catalogues/Lambert2018_TF_names_v_1.01.txt") if l.strip()}
TECH={case(g) for g in ("MALAT1","NEAT1","XIST","FIRRE")}
_mt=lambda g: g.upper().startswith(("MT-","MT.","MTRNR"))
print(f"  cells {ncell:,}; clones {nclone:,}; genes past the {DET:.0%} floor {len(seen):,}; catalogue TFs {len(TFS):,}, detected {len(TFS&seen):,}",flush=True)
# --- candidates
cand=collections.defaultdict(set); ntf_file=0; ntf_inclass=0
for f in sorted(glob.glob(f"{CH}/{GEN}_*.tsv")):
    tf=os.path.basename(f)[len(GEN)+1:-4]
    if tf not in seen or tf not in TFS: continue
    ntf_file+=1
    with open(f,encoding="utf-8",errors="replace") as fh:
        hdr=fh.readline().rstrip("\n").split("\t")
        cols=[i for i,h in enumerate(hdr) if i>=2 and h.split("|")[0] in keep_srx]
        if not cols: continue
        ntf_inclass+=1
        for line in fh:
            p=line.rstrip("\n").split("\t")
            y=p[0]
            if y not in seen or y==tf or y in TECH or _mt(y): continue
            m=0.0
            for i in cols:
                if i<len(p) and p[i]:
                    try: v=float(p[i])
                    except ValueError: continue
                    if v>m: m=v
            if m>=THR: cand[tf].add(y)
npair=sum(len(v) for v in cand.values())
print(f"  TF files present and detected: {ntf_file}; with >=1 in-class experiment: {ntf_inclass}; with >=1 candidate: {len(cand)}",flush=True)
print(f"  CANDIDATE PAIRS: {npair:,}   (max per-experiment score >= {THR:.0f}, TSS +/- 5 kb, class {CLASS!r})",flush=True)
with open(f"exports/_probe_tmp/fanout_delta/candidates_{DS}{TAG}.tsv","w") as o:
    for t in sorted(cand):
        for y in sorted(cand[t]): o.write(f"{t}\t{y}\n")
# --- DoRothEA A coverage
dor=pd.read_csv("resources/reference/dorothea/dorothea_mm.csv" if mouse else "resources/reference/dorothea/dorothea_hs.csv")
A=dor[dor.confidence=="A"]
A=A[A.tf.isin(seen&TFS) & A.target.isin(seen)]
A=A[A.tf!=A.target]
inside=sum(1 for t,y in zip(A.tf,A.target) if y in cand.get(t,()))
print(f"  DoRothEA (v1.7.4) confidence-A edges among detected catalogue TFs and detected targets: {len(A):,}; inside the candidate set: {inside:,} ({100*inside/max(len(A),1):.1f}%)",flush=True)
# --- per-gene TF counts
probe=[case(g) for g in ("GAPDH","ACTB","RPL19","FN1","MLANA")]
print("  TFs with a candidate pair at each named gene:")
for g in probe:
    if g not in seen: print(f"    {g:8s} not detected in this system"); continue
    print(f"    {g:8s} {sum(1 for t in cand if g in cand[t]):4d} of {len(cand)} TFs with candidates")

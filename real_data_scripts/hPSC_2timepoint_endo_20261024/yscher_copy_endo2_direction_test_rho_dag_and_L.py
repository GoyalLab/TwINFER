"""Direction test of the 2-way endoderm dataset on the pairs whose two genes have a significant h_hat at 0 h:
  rho_dag(X -> Y) = (1/m) sum_c z_c(X) z'_c(Y) over the m cross-sample clones (z, z' = standardised clone means of the ranks at 0 h, at 15 h)
  L(X -> Y) = rho_dag(X -> Y) - k rho_dag(Y -> Y), k = rho_s(X,Y) / h_Y at 0 h  (= mean over clones of e_c z'_c(Y), e_c = z_c(X) - k z_c(Y))
  p of rho_dag: two-sided, re-pairing of the 0 h and 15 h clones (env DRAWS, default 20000)
  p of L: the larger of its re-pairing p (k fixed) and the normal p with sigma_L^2 = V_e V'/(m-1) + rho_dag(Y -> Y)^2 sigma_k^2
  p of the direction: the larger of the two, 1 when rho_dag and L have opposite signs
  Benjamini-Hochberg over both directions of all tested pairs, TF and control together, q <= 0.05.
Genes tested for h_hat: the genes of the co-expressed TF pairs and co-expressed control pairs (one-sided, BH q <= 0.05, sigma_h^2 = (1/N_t^2) sum_c 1/P_c).
rho_s and h at 0 h come from the module (clone_twin_stats_matrix) on the 0 h cells with a clone label. sigma_k is printed three ways: 0, the
delta method with the module's sigma_rho_s and sigma_h, and a delete-one-clone jackknife over the 0 h clones with sisters.
Cells, values, clone weights, ranks and cross pairs as in helpers/endo2_fig_permutations.py.
usage: endo2_direction_test_rho_dag_and_L.py <tag of the standard-count chain> <clone csv> <out.csv>      (env PP_CAND)"""
import os,sys,numpy as np,pandas as pd,scipy.sparse as sp
from scipy.stats import norm
ROOT="/gpfs/projects/b1255/yscher/Transcriptomic Distance"; os.chdir(ROOT); sys.path.insert(0,"/projects/b1255/hzhang/TwINFER_KA/code/TwINFER/package"); sys.path.insert(0,f"{ROOT}/exports/_probe_tmp/fanout_delta")
from twinfer.inference.correlation_functions import weighted_rank,get_clone_weights,_build_cross_time_twins,get_unit_weights,get_number_of_units
from twinfer.inference.covariance_decomposition_z_scores import clone_twin_stats_matrix
T,CLONES,OUT=sys.argv[1],sys.argv[2],sys.argv[3]; os.environ["PP_CLONE_CSV"]=CLONES; import pp_data
BASE="exports/twinfer_2way_endo/merged_sidereaction"; FD="exports/_probe_tmp/fanout_delta"; DRAWS=int(os.environ.get("DRAWS","20000")); rng=np.random.default_rng(20261119); Q=0.05
TFS={l.strip().upper() for l in open("resources/reference/tf_catalogues/Lambert2018_TF_names_v_1.01.txt") if l.strip()}
def bh(p):
    p=np.asarray(p,float); o=np.argsort(p); q=np.empty(len(p)); q[o]=np.minimum.accumulate((len(p)*p[o]/np.arange(1,len(p)+1))[::-1])[::-1]; return np.minimum(q,1)
GV=pd.read_csv(f"{BASE}/gamma_clone_variance_TF_{T}.csv",usecols=["x","y"]); GV=GV[~GV.y.isin(TFS)].reset_index(drop=True); GC=pd.read_csv(f"{BASE}/gamma_clone_variance_control_{T}.csv",usecols=["x","y"])
Cq=pd.read_csv(f"{FD}/pairproc_endo2_{T}_hmatched_stage1.csv",low_memory=False,usecols=["x","y","q_rho","why"]).drop_duplicates(["x","y"]); GC=GC.merge(Cq,on=["x","y"],how="left"); GC=GC[(GC.q_rho<=0.05)&(GC.why.fillna("")=="")][["x","y"]].reset_index(drop=True)
cl=pd.read_csv(CLONES,keep_default_na=False)
for tp,lab in (("T0","0 h"),("T15","15 h")):
    v=cl[(cl.timepoint==tp)&(cl.clone!="")].clone.value_counts(); print(f"{lab}: cells with a clone {int(v.sum()):,}; clones {len(v):,}; clones with two or more cells {int((v>=2).sum()):,}; sister pairs {int((v*(v-1)//2).sum()):,}")
v=cl[(cl.timepoint=="T0")&(cl.clone!="")].clone.value_counts(); n2=v[v>=2].to_numpy(float); sig_h=float(np.sqrt((1/(n2*(n2-1)/2)).sum())/len(n2))
U=sorted(set(GV.x)|set(GV.y)|set(GC.x)|set(GC.y)); h0=pd.read_csv(f"{BASE}/genes_h_hat_{T}_0h.csv").set_index("gene").h_hat.reindex(U); assert h0.notna().all(); her=set(h0.index[bh(norm.sf(h0/sig_h))<=Q])
print(f"co-expressed TF pairs {len(GV):,}; genes {len(U):,}; with a significant h at 0 h {len(her)} ({len(her&TFS)} TFs)")
GV=GV[GV.x.isin(her)&GV.y.isin(her)].assign(set="TF with its target"); GC=GC[GC.x.isin(her)&GC.y.isin(her)].assign(set="non-TF control"); P=pd.concat([GV,GC],ignore_index=True); n=len(P)
print(f"tested: {len(GV):,} TF pairs ({GV.x.nunique()} TFs) and {len(GC):,} control pairs; tests {2*n:,}",flush=True)
D_=pp_data.load("endo2"); CFG=D_["cfg"]; genes=D_["genes"]; values=D_["values"]; gi={g:i for i,g in enumerate(genes)}; lg=sorted(set(P.x)|set(P.y)); li=np.array([gi[g] for g in lg]); lp={g:k for k,g in enumerate(lg)}; xx=P.x.map(lp).to_numpy(); yy=P.y.map(lp).to_numpy()
def ranks(V,w): return np.column_stack([weighted_rank(V[:,j],w) for j in range(V.shape[1])])
VB,clB,idB=values(CFG["B"]); R=ranks(VB[:,li],get_clone_weights(pd.DataFrame({"clone_id":clB,"cell_id":idB}))); del VB
VA,clA,idA=values(CFG["A"]); VA=np.asarray(VA[:,li],float); RA=ranks(VA,get_clone_weights(pd.DataFrame({"clone_id":clA,"cell_id":idA})))
# ---- rho_s and h at 0 h from the module; k for both directions and its standard deviation
S0=clone_twin_stats_matrix(VA,VA,clA,chunk_x=64); print("module keys:",sorted(S0)); kC="rho_s" if "rho_s" in S0 else "C"; ksC="sigma_rho_s" if "sigma_rho_s" in S0 else "sigma_C"
C=S0[kC][xx,yy]; hx=S0["h_x"][xx,yy]; hy=S0["h_y"][xx,yy]; sC=S0[ksC][xx,yy]; hg=pd.Series(np.diag(S0[kC]),index=lg); print(f"h at 0 h, module against the gene table: max |difference| {np.abs(hg-h0.reindex(lg)).max():.2e}; module h_x against the diagonal {np.abs(hx-hg.to_numpy()[xx]).max():.2e}",flush=True)
kf=C/hy; kr=C/hx; sk_delta_f=np.sqrt((sC/hy)**2+(C*sig_h/hy**2)**2); sk_delta_r=np.sqrt((sC/hx)**2+(C*sig_h/hx**2)**2)
vc=pd.Series(clA).value_counts(); sis=vc.index[vc>=2].to_numpy(); J=len(sis); KF=np.empty((J,n)); KR=np.empty((J,n)); ux=np.unique(xx); uy=np.unique(yy); ax=np.searchsorted(ux,xx); ay=np.searchsorted(uy,yy)
for j,c in enumerate(sis):
    k_=clA!=c; r_=clone_twin_stats_matrix(VA[k_][:,ux],VA[k_][:,uy],clA[k_],chunk_x=64,keys=[kC,"h_x","h_y"]); c_=r_[kC][ax,ay]; KF[j]=c_/r_["h_y"][ax,ay]; KR[j]=c_/r_["h_x"][ax,ay]
    if j%100==0: print(f"  jackknife clone {j}/{J}",flush=True)
bad=~(np.isfinite(KF)&np.isfinite(KR)); gb=sorted(set(P.x[bad.any(0)])|set(P.y[bad.any(0)])); print(f"jackknife: a leave-one-clone-out k is not finite in {int(bad.any(0).sum())} pairs ({int(bad.any(1).sum())} of the {J} deleted clones); genes of those pairs: {len(gb)}",flush=True)
def jk(A): A=np.where(np.isfinite(A),A,np.nan); c=np.isfinite(A).sum(0); return np.sqrt((c-1)/c*np.nansum((A-np.nanmean(A,0))**2,0))      # over the deletions that leave k defined
P["k_undefined_in_a_deletion"]=bad.any(0); sk_jk_f=jk(KF); sk_jk_r=jk(KR); print(f"sigma_k (X -> Y), median: delta method {np.median(sk_delta_f):.3f}, clone jackknife {np.median(sk_jk_f):.3f}; |k| median {np.median(np.abs(kf)):.3f}",flush=True)
# ---- cross-sample clone means
fa=pd.DataFrame({"clone_id":clA,"cell_id":idA,"row":np.arange(len(clA))}); fb=pd.DataFrame({"clone_id":clB,"cell_id":idB,"row":np.arange(len(clB))}); shared=set(clA)&set(clB)
q1,q2=_build_cross_time_twins(fa[fa.clone_id.isin(shared)],fb[fb.clone_id.isin(shared)]); qa=q1.row.to_numpy(); qb=q2.row.to_numpy(); wq=get_unit_weights(q1,unit="clone"); m=int(get_number_of_units(q1,unit="clone")); cu,ci=np.unique(q1.clone_id.to_numpy(),return_inverse=True); assert len(cu)==m
I=sp.csr_matrix((wq,(ci,np.arange(len(qa)))),shape=(m,len(qa))); Wc=np.asarray(I.sum(1)).ravel(); assert np.allclose(Wc,Wc[0]); I=I.multiply(1/Wc[:,None]).tocsr(); XA=RA[qa]; XB=R[qb]
def std(Sm,Sq): mu=Sm.mean(0); return (Sm-mu)/np.sqrt(Sq.mean(0)-mu*mu)
Z0=std(I@XA,I@(XA*XA)); Z1=std(I@XB,I@(XB*XB)); print(f"cross-sample clones m = {m}; cross-sample cell pairs {len(qa):,}",flush=True)
Ef=Z0[:,xx]-kf*Z0[:,yy]; Er=Z0[:,yy]-kr*Z0[:,xx]      # e_c of X -> Y and of Y -> X
f=(Z0[:,xx]*Z1[:,yy]).mean(0); r=(Z0[:,yy]*Z1[:,xx]).mean(0); sx=(Z0[:,xx]*Z1[:,xx]).mean(0); sy=(Z0[:,yy]*Z1[:,yy]).mean(0); Lf=(Ef*Z1[:,yy]).mean(0); Lr=(Er*Z1[:,xx]).mean(0); assert np.allclose(Lf,f-kf*sy) and np.allclose(Lr,r-kr*sx)
ge={k:np.zeros(n,np.int64) for k in ("f","r","Lf","Lr")}
for d in range(DRAWS):
    Zp=Z1[rng.permutation(m)]; zy=Zp[:,yy]; zx=Zp[:,xx]; ge["f"]+=np.abs((Z0[:,xx]*zy).mean(0))>=np.abs(f); ge["r"]+=np.abs((Z0[:,yy]*zx).mean(0))>=np.abs(r); ge["Lf"]+=np.abs((Ef*zy).mean(0))>=np.abs(Lf); ge["Lr"]+=np.abs((Er*zx).mean(0))>=np.abs(Lr)
var=lambda A: (A*A).mean(0)-A.mean(0)**2; Vy=var(Z1[:,yy]); Vx=var(Z1[:,xx]); Vef=var(Ef); Ver=var(Er)
P=P.assign(rho_dag_xy=f,rho_dag_yx=r,rho_dag_xx=sx,rho_dag_yy=sy,k_xy=kf,k_yx=kr,L_xy=Lf,L_yx=Lr,sigma_k_xy_jackknife=sk_jk_f,sigma_k_yx_jackknife=sk_jk_r,sigma_k_xy_delta=sk_delta_f,sigma_k_yx_delta=sk_delta_r)
def run(lab,skf,skr,plus1=True,show=False):
    pp={k:((1+v_)/(DRAWS+1) if plus1 else v_/DRAWS) for k,v_ in ge.items()}; sLf=np.sqrt(Vef*Vy/(m-1)+sy**2*skf**2); sLr=np.sqrt(Ver*Vx/(m-1)+sx**2*skr**2)
    pLf=np.maximum(pp["Lf"],2*norm.sf(np.abs(Lf)/sLf)); pLr=np.maximum(pp["Lr"],2*norm.sf(np.abs(Lr)/sLr)); pdf_=np.where(np.sign(f)==np.sign(Lf),np.maximum(pp["f"],pLf),1.0); pdr=np.where(np.sign(r)==np.sign(Lr),np.maximum(pp["r"],pLr),1.0)
    q=bh(np.concatenate([pdf_,pdr])); cf=q[:n]<=Q; cr=q[n:]<=Q; tf=(P.set=="TF with its target").to_numpy()
    print(f"{lab}: TF pairs: first gene -> target {int((cf&tf).sum())}, target -> first gene {int((cr&tf).sum())}, both {int((cf&cr&tf).sum())} | control pairs: {int((cf&~tf).sum())}, {int((cr&~tf).sum())}, both {int((cf&cr&~tf).sum())}",flush=True)
    if show:
        t=P[tf].assign(fwd=cf[tf],rev=cr[tf]).groupby("x").agg(pairs=("y","size"),fwd=("fwd","sum"),rev=("rev","sum")).sort_values(["fwd","pairs"],ascending=False); print("   per TF (pairs tested, TF -> target, target -> TF): "+", ".join(f"{i} {a.pairs}, {a.fwd}, {a.rev}" for i,a in t.iterrows()))
        print(f"   called pairs whose k is undefined in a deletion: {int(((cf|cr)&P.k_undefined_in_a_deletion.to_numpy()).sum())}")
        print("   target -> TF calls: "+", ".join(f"{a}-{b}" for a,b in zip(P.x[cr&tf],P.y[cr&tf])))
        P.assign(p_rho_dag_xy=pp["f"],p_rho_dag_yx=pp["r"],p_L_xy=pLf,p_L_yx=pLr,p_direction_xy=pdf_,p_direction_yx=pdr,q_xy=q[:n],q_yx=q[n:],call_xy=cf,call_yx=cr).to_csv(OUT,index=False); print("   wrote",OUT)
run("sigma_k from the clone jackknife",sk_jk_f,sk_jk_r,show=True); run("sigma_k from the delta method",sk_delta_f,sk_delta_r); run("sigma_k = 0",0*kf,0*kr); run("sigma_k from the clone jackknife, p = count / draws",sk_jk_f,sk_jk_r,plus1=False)

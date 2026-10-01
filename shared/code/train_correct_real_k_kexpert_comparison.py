from __future__ import annotations

import copy
import csv
import json
import math
import random
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_true_closed_loop_kspace_fano_pca as physics
import train_fixed_three_modality_closed_loop as viz


SEED = 20260714
PROJECT = next(p for p in Path(__file__).resolve().parents if (p / '.fftbic-root').is_file())
OUT = PROJECT / "03_DeepLearning/01_BIC_Window/09_Correct_Real_K_and_Real_plus_KPeak_Comparison"
FIG = OUT / "figures"; TAB = OUT / "tables"; MODEL = OUT / "models"; AUDIT = OUT / "audit"
STRUCTURES = ["AC", "AD", "CSR", "DAN", "PX", "SR", "TY"]
VARIANTS = ["realspace_only", "kspace_only", "realspace_plus_kspace_peak", "kspace_plus_kspace_peak"]
COLORS = {"realspace_only": "#D55E00", "kspace_only": "#0072B2", "realspace_plus_kspace_peak": "#009E73", "kspace_plus_kspace_peak": "#CC79A7"}
N_WAVE = 160; ANCHOR = 80

# Make imported plotting/inverse helpers write into the corrected output folder.
viz.OUT = OUT; viz.FIG = FIG; viz.TAB = TAB; viz.MODEL = MODEL; viz.AUDIT = AUDIT
viz.VARIANTS = VARIANTS; viz.COLORS = COLORS; viz.STRUCTURES = STRUCTURES


def seed_all(seed=SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))


def ensure_dirs():
    for p in (OUT, FIG, TAB, MODEL, AUDIT): p.mkdir(parents=True, exist_ok=True)


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def align_spectra(y, center_idx):
    grid = np.arange(y.shape[1], dtype=np.float64); out = np.empty_like(y, np.float32)
    for i in range(len(y)):
        out[i] = np.interp(grid + (float(center_idx[i]) - ANCHOR), grid, y[i], left=float(y[i,0]), right=float(y[i,-1]))
    return out


def pca_fit(x, n_components=48):
    mean = x.mean(0, keepdims=True).astype(np.float32)
    _, _, vt = np.linalg.svd((x - mean).astype(np.float64), full_matrices=False)
    basis = vt[:n_components].astype(np.float32); coeff = ((x - mean) @ basis.T).astype(np.float32)
    cm = coeff.mean(0, keepdims=True).astype(np.float32); cs = np.maximum(coeff.std(0, keepdims=True), 1e-5).astype(np.float32)
    return mean, basis, cm, cs


def pca_transform(x, pack):
    mean, basis, cm, cs = pack
    return (((x - mean) @ basis.T - cm) / cs).astype(np.float32)


def center_index(d):
    return np.argmin(np.abs(d["bic_wavelength_nm"] - d["center_nm"][:, None]), axis=1).astype(np.float32)


def normalize(x, train_idx):
    mean = x[train_idx].mean(axis=(0,2,3), keepdims=True).astype(np.float32)
    std = np.maximum(x[train_idx].std(axis=(0,2,3), keepdims=True), 1e-6).astype(np.float32)
    return np.clip((x - mean) / std, -8, 8).astype(np.float32), mean, std


def make_inputs(raw, d, train_idx):
    idx = d["raw_index"].astype(int)
    real, rm, rs = normalize(raw["eps2d"][idx, None].astype(np.float32), train_idx)
    kspace, km, ks = physics.make_inputs(raw, d, train_idx)
    return real, kspace, {"real_mean": rm, "real_std": rs, "k_mean": km, "k_std": ks}


class DirectDataset(torch.utils.data.Dataset):
    def __init__(self, x, d, aligned, coeff, indices):
        self.x=x; self.sid=d["structure_label"].astype(np.int64); self.wl=d["bic_wavelength_nm"].astype(np.float32)
        self.y=d["bic_spectrum"].astype(np.float32); self.weight=d["spectrum_weight"].astype(np.float32)
        self.aligned=aligned.astype(np.float32); self.coeff=coeff.astype(np.float32); self.center=center_index(d); self.indices=indices.astype(np.int64)

    def __len__(self): return len(self.indices)

    def __getitem__(self,j):
        i=int(self.indices[j]); return (torch.from_numpy(self.x[i]),torch.tensor(self.sid[i]),torch.from_numpy(self.wl[i]),torch.from_numpy(self.y[i]),torch.from_numpy(self.weight[i]),torch.from_numpy(self.aligned[i]),torch.from_numpy(self.coeff[i]),torch.tensor(self.center[i]),torch.tensor(i))


def restore_torch(aligned, center):
    b, n = aligned.shape; target = torch.arange(n, device=aligned.device, dtype=aligned.dtype)[None].expand(b,-1)
    source = target - (center[:,None] - ANCHOR); x = 2.0 * source / (n - 1) - 1.0
    grid = torch.stack([x, torch.zeros_like(x)], dim=-1)[:,None]
    return F.grid_sample(aligned[:,None,None], grid, mode="bilinear", padding_mode="border", align_corners=True)[:,0,0]


class DirectSpectrumModel(nn.Module):
    """Normal single-stream spectrum model. It has no separate peak expert."""
    def __init__(self, in_channels, center_mean, center_std, pca_pack):
        super().__init__(); mean,basis,cm,cs=pca_pack
        self.encoder=viz.FixedEncoder(in_channels)
        self.center_head=nn.Sequential(nn.Linear(256,128),nn.GELU(),nn.Linear(128,1))
        self.decoder=nn.Sequential(nn.Linear(256,256),nn.GELU(),nn.Dropout(.08),nn.Linear(256,192),nn.GELU(),nn.Linear(192,basis.shape[0]))
        self.register_buffer("center_mean",torch.tensor(center_mean)); self.register_buffer("center_std",torch.tensor(center_std))
        self.register_buffer("pca_mean",torch.tensor(mean.squeeze(0))); self.register_buffer("pca_basis",torch.tensor(basis)); self.register_buffer("coeff_mean",torch.tensor(cm.squeeze(0))); self.register_buffer("coeff_std",torch.tensor(cs.squeeze(0)))

    def forward(self,x,sid):
        h=self.encoder(x,sid); center_z=3*torch.tanh(self.center_head(h).squeeze(1)/3); center=self.center_mean[sid]+self.center_std[sid]*center_z
        z=self.decoder(h); coeff=z*self.coeff_std+self.coeff_mean; aligned=(coeff@self.pca_basis+self.pca_mean).clamp(0,1.2); spectrum=restore_torch(aligned,center)
        return {"features":h,"center_index":center,"coeff_z":z,"aligned":aligned,"spectrum_raw":spectrum,"spectrum":spectrum.clamp(0,1.2)}


def direct_loss(out,sid,y,weight,coeff,center,model):
    pred=out["spectrum_raw"]; local=torch.exp(-.5*((torch.arange(N_WAVE,device=y.device)[None]-center[:,None])/6).square()); w=1+.35*weight+1.8*local
    spectral=((pred-y).abs()*w).mean()+.4*((pred-y).square()*w).mean(); derivative=F.l1_loss(pred[:,1:]-pred[:,:-1],y[:,1:]-y[:,:-1])
    center_t=(center-model.center_mean[sid])/model.center_std[sid]; center_p=(out["center_index"]-model.center_mean[sid])/model.center_std[sid]
    return spectral+.10*derivative+.06*F.mse_loss(out["coeff_z"],coeff)+.35*F.smooth_l1_loss(center_p,center_t)


def run_direct_epoch(model,loader,opt,device):
    training=opt is not None; model.train(training); total=count=0
    for x,sid,_,y,w,_,coeff,center,_ in loader:
        x,sid,y,w,coeff,center=x.to(device),sid.to(device),y.to(device),w.to(device),coeff.to(device),center.to(device)
        if training: opt.zero_grad(set_to_none=True)
        out=model(x,sid); loss=direct_loss(out,sid,y,w,coeff,center,model)
        if training: loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),2); opt.step()
        total+=float(loss.detach())*len(x); count+=len(x)
    return total/count


def train_direct(name,x,d,aligned,coeff,center_stats,pca_pack,train_idx,val_idx,device):
    seed_all(SEED+(0 if name=="realspace_only" else 1)); model=DirectSpectrumModel(x.shape[1],*center_stats,pca_pack).to(device)
    tr=torch.utils.data.DataLoader(DirectDataset(x,d,aligned,coeff,train_idx),batch_size=48,shuffle=True); va=torch.utils.data.DataLoader(DirectDataset(x,d,aligned,coeff,val_idx),batch_size=96)
    opt=torch.optim.AdamW(model.parameters(),lr=8e-4,weight_decay=1e-4); sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,factor=.65,patience=18)
    best=math.inf; state=None; patience=0; history=[]
    for epoch in range(1,361):
        tl=run_direct_epoch(model,tr,opt,device)
        with torch.no_grad(): vl=run_direct_epoch(model,va,None,device)
        history.append({"stage":"direct","epoch":epoch,"train_loss":tl,"val_loss":vl,"lr":opt.param_groups[0]["lr"]}); sched.step(vl)
        if vl<best-1e-5: best=vl; state=copy.deepcopy(model.state_dict()); patience=0
        else: patience+=1
        if epoch==1 or epoch%25==0: print(f"{name} epoch {epoch:03d}: val={vl:.5f}",flush=True)
        if epoch>=180 and patience>=90: break
    model.load_state_dict(state); save_csv(TAB/f"{name}_training_history.csv",history); torch.save({"state_dict":state,"in_channels":x.shape[1]},MODEL/f"{name}.pt")
    return model,history


def predict_direct(model,x,d,device):
    loader=torch.utils.data.DataLoader(DirectDataset(x,d,np.zeros_like(d["bic_spectrum"]),np.zeros((len(x),48),np.float32),np.arange(len(x))),batch_size=96); spectrum=np.zeros_like(d["bic_spectrum"],np.float32); center_idx=np.zeros(len(x),np.float32)
    model.eval()
    with torch.no_grad():
        for xb,sid,wl,_,_,_,_,_,idx in loader:
            out=model(xb.to(device),sid.to(device)); ii=idx.numpy(); spectrum[ii]=out["spectrum"].cpu().numpy(); center_idx[ii]=out["center_index"].cpu().numpy()
    step=(d["bic_wavelength_nm"][:,-1]-d["bic_wavelength_nm"][:,0])/(N_WAVE-1); center_nm=d["bic_wavelength_nm"][:,0]+center_idx*step
    logq,depth=extract_q_depth(spectrum,d["bic_wavelength_nm"],center_nm)
    return {"spectrum":spectrum,"center_nm":center_nm.astype(np.float32),"center_index":center_idx,"logq":logq,"q":10**logq,"depth":depth}


def extract_q_depth(spectra,wl,center_nm):
    logq=np.zeros(len(spectra),np.float32); depth=np.zeros(len(spectra),np.float32)
    for i in range(len(spectra)):
        c=int(np.argmin(np.abs(wl[i]-center_nm[i]))); lo=max(0,c-12); hi=min(N_WAVE,c+13); local=spectra[i,lo:hi]; mi=lo+int(np.argmin(local)); bg=float(max(np.mean(local[:3]),np.mean(local[-3:]))); dep=max(bg-float(spectra[i,mi]),1e-4); half=bg-dep/2
        left=mi; right=mi
        while left>lo and spectra[i,left]<half: left-=1
        while right<hi-1 and spectra[i,right]<half: right+=1
        width=max(float(wl[i,right]-wl[i,left]),float(np.median(np.diff(wl[i])))); q=max(float(wl[i,mi]/width),1)
        logq[i]=math.log10(q); depth[i]=dep
    return logq,depth


class KPeakExpert(nn.Module):
    def __init__(self,center_stats,logq_stats,depth_stats):
        super().__init__(); self.encoder=viz.FixedNineByNineExpert(5)
        self.center_head=nn.Linear(128,1); self.logq_head=nn.Linear(128,1); self.depth_head=nn.Linear(128,1); self.fano_q_head=nn.Linear(128,1); self.gate_head=nn.Linear(128,1)
        for n,v in [("center_mean",center_stats[0]),("center_std",center_stats[1]),("logq_mean",logq_stats[0]),("logq_std",logq_stats[1]),("depth_mean",depth_stats[0]),("depth_std",depth_stats[1])]: self.register_buffer(n,torch.tensor(v))

    def forward(self,k,sid):
        h=self.encoder(k,sid); cz=3*torch.tanh(self.center_head(h).squeeze(1)/3); qz=3*torch.tanh(self.logq_head(h).squeeze(1)/3); dz=3*torch.tanh(self.depth_head(h).squeeze(1)/3)
        return {"center_nm":self.center_mean[sid]+self.center_std[sid]*cz,"logq":self.logq_mean[sid]+self.logq_std[sid]*qz,"depth":(self.depth_mean[sid]+self.depth_std[sid]*dz).clamp(.05,1.1),"fano_q":4*torch.tanh(self.fano_q_head(h).squeeze(1)),"gate":torch.sigmoid(self.gate_head(h).squeeze(1))}


class RealPlusKPeakModel(nn.Module):
    def __init__(self,real_model,expert): super().__init__(); self.real_model=real_model; self.expert=expert
    def forward(self,real,k,sid,wl):
        base_out=self.real_model(real,sid); baseline=base_out["spectrum_raw"]; p=self.expert(k,sid); q=torch.pow(10.,p["logq"]).clamp(5,6000); step=(wl[:,1:]-wl[:,:-1]).abs().median(1).values; fwhm=torch.sqrt((p["center_nm"].abs()/q).square()+(.42*step).square()); gamma=.5*fwhm
        u=(wl-p["center_nm"][:,None])/gamma[:,None].clamp_min(1e-4)-p["fano_q"][:,None]; shape=(u+p["fano_q"][:,None]).square()/(1+u.square())-1
        smooth=F.avg_pool1d(F.pad(baseline[:,None],(10,10),mode="reflect"),21,stride=1).squeeze(1); fano_curve=smooth+p["depth"][:,None]*shape
        sigma=torch.maximum((p["fano_q"].abs()+3)*gamma,2.5*step); mask=torch.exp(-.5*((wl-p["center_nm"][:,None])/sigma[:,None].clamp_min(1e-3)).square())
        final=baseline+p["gate"][:,None]*mask*(fano_curve-baseline); return {**p,"baseline":baseline,"spectrum_raw":final,"spectrum":final.clamp(0,1.2)}


class FusionDataset(torch.utils.data.Dataset):
    def __init__(self,real,k,d,fano_q,indices): self.real=real; self.k=k; self.d=d; self.fq=fano_q; self.idx=indices.astype(int)
    def __len__(self): return len(self.idx)
    def __getitem__(self,j):
        i=int(self.idx[j]); return (torch.from_numpy(self.real[i]),torch.from_numpy(self.k[i]),torch.tensor(self.d["structure_label"][i]),torch.from_numpy(self.d["bic_wavelength_nm"][i].astype(np.float32)),torch.from_numpy(self.d["bic_spectrum"][i].astype(np.float32)),torch.from_numpy(self.d["spectrum_weight"][i].astype(np.float32)),torch.tensor(self.d["center_nm"][i]),torch.tensor(np.log10(max(self.d["q_factor"][i],1))),torch.tensor(self.d["dip_depth"][i]),torch.tensor(self.fq[i]),torch.tensor(i))


def fusion_loss(out,sid,wl,y,w,center,logq,depth,fq,expert,joint):
    pred=out["spectrum_raw"]; local=torch.exp(-.5*((wl-center[:,None])/8).square()); ww=1+.3*w+2*local; spectral=((pred-y).abs()*ww).mean()+.45*((pred-y).square()*ww).mean()+.1*F.l1_loss(pred[:,1:]-pred[:,:-1],y[:,1:]-y[:,:-1])
    cp=(out["center_nm"]-expert.center_mean[sid])/expert.center_std[sid]; ct=(center-expert.center_mean[sid])/expert.center_std[sid]; qp=(out["logq"]-expert.logq_mean[sid])/expert.logq_std[sid]; qt=(logq-expert.logq_mean[sid])/expert.logq_std[sid]; dp=(out["depth"]-expert.depth_mean[sid])/expert.depth_std[sid]; dt=(depth-expert.depth_mean[sid])/expert.depth_std[sid]
    params=.9*F.smooth_l1_loss(cp,ct)+.3*F.smooth_l1_loss(qp,qt)+.4*F.smooth_l1_loss(dp,dt)+.12*F.smooth_l1_loss(out["fano_q"]/4,fq/4)
    return spectral+(.75 if joint else 1.0)*params


def run_fusion_epoch(model,loader,opt,device,joint):
    training=opt is not None; model.train(training); total=count=0
    if training and not joint: model.real_model.eval()
    for real,k,sid,wl,y,w,c,lq,d,fq,_ in loader:
        real,k,sid,wl,y,w,c,lq,d,fq=[v.to(device) for v in (real,k,sid,wl,y,w,c,lq,d,fq)]
        if training: opt.zero_grad(set_to_none=True)
        out=model(real,k,sid,wl); loss=fusion_loss(out,sid,wl,y,w,c,lq,d,fq,model.expert,joint)
        if training: loss.backward(); nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],2); opt.step()
        total+=float(loss.detach())*len(real); count+=len(real)
    return total/count


def train_fusion(main_model,main_input,k,d,fq,stats,train_idx,val_idx,device,variant_name="realspace_plus_kspace_peak"):
    expert=KPeakExpert(*stats).to(device); model=RealPlusKPeakModel(copy.deepcopy(main_model).to(device),expert).to(device)
    # Initialize the K expert from the final K-only closed-loop expert where shapes match.
    ck=torch.load(PROJECT/"03_DeepLearning/01_BIC_Window/08_True_Closed_Loop_Kspace_Fano_PCA/models/true_closed_loop_kspace_fano.pt",map_location=device,weights_only=False)["state_dict"]
    model.expert.encoder.load_state_dict({k.removeprefix("peak_expert."):v for k,v in ck.items() if k.startswith("peak_expert.")});
    for head in ("center_head","logq_head","depth_head","fano_q_head"):
        getattr(model.expert,head).load_state_dict({k.split(".",1)[1]:v for k,v in ck.items() if k.startswith(head+".")})
    tr=torch.utils.data.DataLoader(FusionDataset(main_input,k,d,fq,train_idx),batch_size=40,shuffle=True); va=torch.utils.data.DataLoader(FusionDataset(main_input,k,d,fq,val_idx),batch_size=96); history=[]
    for p in model.real_model.parameters(): p.requires_grad=False
    stages=[("k_peak_expert",320,7e-4,180,90,False),("joint",320,1.2e-4,180,100,True)]
    for stage,epochs,lr,min_ep,pat_lim,joint in stages:
        if joint:
            for p in model.parameters(): p.requires_grad=True
        opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=lr,weight_decay=1e-4); sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,factor=.65,patience=18); best=math.inf; state=None; patience=0
        for epoch in range(1,epochs+1):
            tl=run_fusion_epoch(model,tr,opt,device,joint)
            with torch.no_grad(): vl=run_fusion_epoch(model,va,None,device,joint)
            history.append({"stage":stage,"epoch":epoch,"train_loss":tl,"val_loss":vl,"lr":opt.param_groups[0]["lr"]}); sched.step(vl)
            if vl<best-1e-5: best=vl; state=copy.deepcopy(model.state_dict()); patience=0
            else: patience+=1
            if epoch==1 or epoch%25==0: print(f"{variant_name} {stage} {epoch:03d}: val={vl:.5f}",flush=True)
            if epoch>=min_ep and patience>=pat_lim: break
        model.load_state_dict(state)
    save_csv(TAB/f"{variant_name}_training_history.csv",history); torch.save({"state_dict":model.state_dict(),"variant":variant_name},MODEL/f"{variant_name}.pt"); return model,history


def predict_fusion(model,real,k,d,device):
    loader=torch.utils.data.DataLoader(FusionDataset(real,k,d,np.zeros(len(real),np.float32),np.arange(len(real))),batch_size=96); outall={"spectrum":np.zeros_like(d["bic_spectrum"],np.float32),"center_nm":np.zeros(len(real),np.float32),"logq":np.zeros(len(real),np.float32),"depth":np.zeros(len(real),np.float32),"fano_q":np.zeros(len(real),np.float32),"gate":np.zeros(len(real),np.float32)}; model.eval()
    with torch.no_grad():
        for rb,kb,sid,wl,*rest in loader:
            idx=rest[-1].numpy(); o=model(rb.to(device),kb.to(device),sid.to(device),wl.to(device))
            for key in outall: outall[key][idx]=o[key].cpu().numpy()
    outall["q"]=10**outall["logq"]; return outall


def metrics(d,idx,p):
    y=d["bic_spectrum"][idx]; pred=p["spectrum"][idx]; tc=d["center_nm"][idx]; tq=np.log10(np.maximum(d["q_factor"][idx],1)); td=d["dip_depth"][idx]; corr=[np.corrcoef(a,b)[0,1] if np.std(a)>1e-8 and np.std(b)>1e-8 else np.nan for a,b in zip(y,pred)]
    return {"spectral_mae":float(np.mean(np.abs(pred-y))),"spectral_rmse":float(np.sqrt(np.mean((pred-y)**2))),"median_spectral_correlation":float(np.nanmedian(corr)),"center_mae_nm":float(np.mean(np.abs(p["center_nm"][idx]-tc))),"center_hit_5nm":float(np.mean(np.abs(p["center_nm"][idx]-tc)<=5)),"logq_rmse":float(np.sqrt(np.mean((p["logq"][idx]-tq)**2))),"logq_mae":float(np.mean(np.abs(p["logq"][idx]-tq))),"q_log_correlation":float(np.corrcoef(p["logq"][idx],tq)[0,1]),"depth_rmse":float(np.sqrt(np.mean((p["depth"][idx]-td)**2))),"depth_mae":float(np.mean(np.abs(p["depth"][idx]-td))),"depth_correlation":float(np.corrcoef(p["depth"][idx],td)[0,1])}


def plot_losses(histories,inverse_history):
    fig,axes=plt.subplots(1,4,figsize=(11,3),constrained_layout=True)
    for ax,name in zip(axes[:3],VARIANTS):
        for stage in sorted(set(r["stage"] for r in histories[name])):
            rows=[r for r in histories[name] if r["stage"]==stage]; ax.plot([r["epoch"] for r in rows],[r["train_loss"] for r in rows],lw=.7,label=f"{stage} train"); ax.plot([r["epoch"] for r in rows],[r["val_loss"] for r in rows],lw=1,label=f"{stage} val")
        ax.set_title(name.replace("_"," ")); ax.set_xlabel("Epoch"); ax.set_ylabel("Loss"); ax.set_yscale("log"); ax.legend(frameon=False,fontsize=5)
    axes[3].plot([r["epoch"] for r in inverse_history],[r["train_loss"] for r in inverse_history],label="train"); axes[3].plot([r["epoch"] for r in inverse_history],[r["val_loss"] for r in inverse_history],label="val"); axes[3].set_title("inverse structure"); axes[3].set_yscale("log"); axes[3].legend(frameon=False,fontsize=6)
    for ext,dpi in [("svg",None),("png",300)]: fig.savefig(FIG/f"loss_comparison.{ext}",dpi=dpi)
    plt.close(fig)


def plot_metrics(results,inverse_results):
    keys=[("spectral_mae","Spectrum MAE"),("spectral_rmse","Spectrum RMSE"),("median_spectral_correlation","Median r"),("center_mae_nm","Center MAE nm"),("logq_rmse","logQ RMSE"),("depth_rmse","Depth RMSE")]
    fig,axes=plt.subplots(2,3,figsize=(8,5),constrained_layout=True)
    for ax,(key,title) in zip(axes.ravel(),keys):
        vals=[results[n]["test"][key] for n in VARIANTS]; ax.bar(range(3),vals,color=[COLORS[n] for n in VARIANTS]); ax.set_xticks(range(3),["Real","K","Real+Kpeak"],rotation=20); ax.set_title(title)
        for i,v in enumerate(vals): ax.text(i,v,f"{v:.3f}",ha="center",va="bottom",fontsize=6)
    for ext,dpi in [("svg",None),("png",300)]: fig.savefig(FIG/f"forward_metric_comparison.{ext}",dpi=dpi)
    plt.close(fig)


def main():
    seed_all(); ensure_dirs(); device=torch.device("cuda" if torch.cuda.is_available() else "cpu"); d=dict(np.load(physics.DATASET,allow_pickle=True)); raw=dict(np.load(physics.RAW,allow_pickle=True)); split=d["split"].astype(str); tr=np.where(split=="train")[0]; va=np.where(split=="val")[0]; te=np.where(split=="test")[0]; labels=d["structure_label"].astype(int)
    real,kspace,preprocess=make_inputs(raw,d,tr); centers=center_index(d); aligned=align_spectra(d["bic_spectrum"],centers); pca_pack=pca_fit(aligned[tr],48); coeff=pca_transform(aligned,pca_pack); cstats=physics.structure_stats(centers,labels,tr)
    real_model,rh=train_direct("realspace_only",real,d,aligned,coeff,cstats,pca_pack,tr,va,device); k_model,kh=train_direct("kspace_only",kspace,d,aligned,coeff,cstats,pca_pack,tr,va,device)
    logq=np.log10(np.maximum(d["q_factor"],1)); nmstats=physics.structure_stats(d["center_nm"],labels,tr); qstats=physics.structure_stats(logq,labels,tr); dstats=physics.structure_stats(d["dip_depth"],labels,tr); bg=physics.resonance_removed_background(d["bic_spectrum"],d["bic_wavelength_nm"],d["center_nm"]); fq=physics.fit_fano_q_labels(d["bic_spectrum"],bg,d["bic_wavelength_nm"],d["center_nm"],d["q_factor"],d["dip_depth"])
    fusion,fh=train_fusion(real_model,real,kspace,d,fq,(nmstats,qstats,dstats),tr,va,device)
    predictions={"realspace_only":predict_direct(real_model,real,d,device),"kspace_only":predict_direct(k_model,kspace,d,device),"realspace_plus_kspace_peak":predict_fusion(fusion,real,kspace,d,device)}; histories={"realspace_only":rh,"kspace_only":kh,"realspace_plus_kspace_peak":fh}
    for n,p in predictions.items(): np.savez_compressed(AUDIT/f"{n}_predictions.npz",split=split,sample_id=d["sample_id"],**p)
    results={n:{"validation":metrics(d,va,p),"test":metrics(d,te,p)} for n,p in predictions.items()}

    inverse,ih=viz.train_inverse(d,tr,va,device); sources={"FDTD_test":d["bic_spectrum"],**{n:p["spectrum"] for n,p in predictions.items()}}; inverse_results={}; confusions={}; inv_rows=[]
    from sklearn.metrics import accuracy_score,confusion_matrix,f1_score
    for n,spec in sources.items():
        pl=viz.inverse_predict(inverse,spec,d,te,device); tl=labels[te]; confusions[n]=confusion_matrix(tl,pl,labels=np.arange(7)); inverse_results[n]={"accuracy":float(accuracy_score(tl,pl)),"macro_f1":float(f1_score(tl,pl,average="macro"))}; inv_rows.append({"source":n,**inverse_results[n]}); np.savetxt(TAB/f"confusion_matrix_{n}.csv",confusions[n],fmt="%d",delimiter=",")
    overall={"architecture":{"realspace_only":"normal direct aligned-PCA spectrum model; no peak expert","kspace_only":"normal direct aligned-PCA spectrum model; no peak expert","realspace_plus_kspace_peak":"normal real-space spectrum model plus central 9x9 K-space peak expert and differentiable local Fano replacement","pca_components":48,"split":{"train":len(tr),"validation":len(va),"test":len(te)}},"forward":results,"inverse":inverse_results}; (TAB/"complete_metrics.json").write_text(json.dumps(overall,indent=2,ensure_ascii=False),encoding="utf-8")
    rows=[{"variant":n,**results[n]["test"],"inverse_accuracy":inverse_results[n]["accuracy"],"inverse_macro_f1":inverse_results[n]["macro_f1"]} for n in VARIANTS]; save_csv(TAB/"complete_test_metric_comparison.csv",rows); save_csv(TAB/"inverse_metrics.csv",inv_rows)
    ps=[]
    for n in VARIANTS:
        for sid,s in enumerate(STRUCTURES): q=te[labels[te]==sid]; ps.append({"variant":n,"structure":s,"n_test":len(q),**metrics(d,q,predictions[n])})
    save_csv(TAB/"per_structure_metrics.csv",ps); torch.save({"aligned_pca":pca_pack,"preprocessing":preprocess},MODEL/"shared_preprocessing.pt")
    config={"fixed_backbone":"67x67 dual-scale CNN -> 256 features -> 48 aligned-spectrum PCA coefficients","normal_baselines_have_peak_expert":False,"fusion_main":"realspace","fusion_peak_expert":"central 9x9 five-channel K-space","fusion_outputs":["center_nm","log10Q","depth","Fano_q","gate"],"inverse":"two-channel spectrum+wavelength 1D CNN"}; (OUT/"fixed_architecture_config.json").write_text(json.dumps(config,indent=2,ensure_ascii=False),encoding="utf-8")
    plot_losses(histories,ih); plot_metrics(results,inverse_results); viz.plot_confusions(confusions,inverse_results); viz.plot_spectrum_overlay(d,predictions,te)
    for n in VARIANTS:
        for vary in ("p1","p2"): viz.plot_variable_maps(d,predictions[n],n,vary)
    print(json.dumps(overall,indent=2,ensure_ascii=False)); print(OUT)


if __name__=="__main__": main()

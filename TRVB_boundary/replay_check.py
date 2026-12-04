"""Read-only independent replay and paired loss decomposition, no controller re-solving."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import sys,json,csv,hashlib,types
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
S,AB,OUT=map(Path,sys.argv[1:4]);ROOT=S/'source/TRVB_P0_Research_Audit/input/CG01G_R3'
sys.path.insert(0,str(ROOT))
try:import clarabel
except ImportError:
 class Disabled:
  def __init__(self,*a,**k):pass
  def solve(self,*a,**k):raise RuntimeError('no solver')
  def update(self,*a,**k):raise RuntimeError('no solver')
 sys.modules['clarabel']=types.SimpleNamespace(DefaultSettings=types.SimpleNamespace,DefaultSolver=Disabled,NonnegativeConeT=lambda x:x)
import rc_complete as rc

def read(p):return json.loads(p.read_text())
def dump(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False,default=lambda a:a.item() if isinstance(a,np.generic) else a.tolist())+'\n')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def corr(a,b):
 if len(a)<3 or np.ptp(a)<1e-14 or np.ptp(b)<1e-14:return None
 return float(spearmanr(a,b).statistic)
proto=read(OUT/'protocol.json');tasks=read(OUT/'tasks.json');prev={r['task']:r for r in read(AB/'rows.json')};T=proto['T'];tol=proto['physical_tolerance'];P,Q,R=rc.P,rc.Q,rc.R;models={r:rc.model('RR',r) for r in (.3,.5,.75)}
for name,hh in proto['hashes'].items():assert sha(ROOT/name)==hh,name
for name,hh in proto['AB_hashes'].items():assert sha(AB/name)==hh,name
assert sha(OUT.parent/'run.py')==proto['runner_sha']
rows=[];pairs=[];audits=[];maxes={k:0. for k in ('dynamics','disturbance','constraint','plan','applied','score','increment_identity','stored_arrays','first_action_static_H')};statuses={};nsteps=0
for t in tasks:
 c=models[t['rho']];ref=c.ref;H=R+ref.B.T@P@ref.B;K=c.K;expected=['PROJECTION','RC','ORIGINAL']+(['HYBRID'] if t['cohort']=='material' else [])
 for profile in proto['profiles']:
  dd={};ss={};co=np.zeros((T,10)) if profile=='zero' else np.array(t['switch']);allw=(co*ref.w)@ref.D.T
  for pol in expected:
   base=OUT/'episodes'/t['id']/profile/pol;f=base/'summary.json'
   if not f.exists():rows.append(dict(task=t['id'],rho=t['rho'],cohort=t['cohort'],profile=profile,policy=pol,status='MISSING_OR_TECHNICAL',complete=False,steps=0));continue
   r=read(f);rows.append(r);statuses[r['status']]=statuses.get(r['status'],0)+1
   d=np.load(base/'trajectory.npz');X,U,W,plans=(d[k] for k in ('x','u','w','plan'));n=len(U);nsteps+=n;assert len(X)==n+1 and n==r['steps'] and len(plans)==n;assert np.array_equal(X[0],np.asarray(t['x']));assert n<=T
   a={k:0. for k in maxes};attempts=read(base/'attempts.json');assert len(attempts)>=n
   if n:
    def mx(v):return float(np.max(np.abs(v)))
    a['dynamics']=mx(X[1:]-X[:-1]@ref.A.T-U@ref.B.T-W);a['disturbance']=mx(W-allw[:n]);a['constraint']=max(0.,float(np.max(abs(X)-ref.hx)),float(np.max(U@ref.input_normals.T-ref.hu)));a['plan']=0.;a['applied']=0.
    for k,(x,u,p) in enumerate(zip(X,U,plans)):
     z,v,alpha=c.decode(x,p);err,nxt=c.check_plan(x,z,v,alpha);a['plan']=max(a['plan'],max(err.values()),float(max(0,np.max(c.G@p-(c.rhs-c.C@x)))));a['applied']=max(a['applied'],mx(v[0]-u),float(max(0,np.max(ref.F@X[k+1]-nxt))));assert attempts[k]['accepted']
    stage=np.einsum('ti,ij,tj->t',X[:-1],Q,X[:-1])+np.einsum('ti,ij,tj->t',U,R,U);V=np.einsum('ti,ij,tj->t',X,P,X);inc=stage+np.diff(V);e=U-X[:-1]@K.T;g=np.einsum('ti,ij,tj->t',e,H,e);qn=X[:-1]@ref.A.T+U@ref.B.T;cross=2*np.einsum('ti,ij,tj->t',W,P,qn)+np.einsum('ti,ij,tj->t',W,P,W)
    # The Riccati identity is rounded; directly score actual stage and terminal costs.
    a['increment_identity']=mx(inc-g-cross);a['stored_arrays']=max(mx(inc-d['increment']),mx(g-d['g']),mx(cross-d['cross']),mx(stage-d['stage']),mx(V-d['V']));a['score']=max(abs(stage[:int(h)].sum()+V[int(h)]-s) for h,s in r['scores'].items());a['first_action_static_H']=r['first_action_error'];assert a['plan']<=tol and a['constraint']<=tol and a['applied']<=tol and a['dynamics']<=1e-12 and a['disturbance']<=1e-12 and a['stored_arrays']<=1e-10 and a['score']<=1e-10
    if r['complete']:assert n==T;dd[pol]=dict(inc=inc,g=g,cross=cross,V=V,stage=stage,U=U);ss[pol]=r
   for k,v in a.items():maxes[k]=max(maxes[k],v)
   audits.append(dict(task=t['id'],profile=profile,policy=pol,steps=n,complete=r['complete'],**a))
  if not {'RC','PROJECTION'}<=dd.keys():pairs.append(dict(task=t['id'],rho=t['rho'],cohort=t['cohort'],profile=profile,paired=False));continue
  c1,p=dd['RC'],dd['PROJECTION'];r,pr=ss['RC'],ss['PROJECTION'];C=float(c1['inc'][0]-p['inc'][0]);B=float(sum(p['inc'][1:]-c1['inc'][1:]));G=float(pr['cost']-r['cost']);assert abs(G-(B-C))<1e-9
  old=prev[t['id']];dg=float(c1['g'][0]-p['g'][0]);pred=float(old['projection_conditional']['value']-old['rc']['value']+old['first_loss_rc']-old['first_loss_proj']);row=dict(task=t['id'],rho=t['rho'],cohort=t['cohort'],source=t['source'],profile=profile,paired=True,static_H=t['static_norm'],first_g_penalty=dg,first_cross_delta=float(c1['cross'][0]-p['cross'][0]),first_realized_increment_penalty=C,tail_realized_benefit=B,net_gain=G,gain_pct=100*G/pr['cost'],RMS_gain_pct=100*(1-r['rms']/pr['rms']),rc_cost=r['cost'],projection_cost=pr['cost'],rc_rms=r['rms'],projection_rms=pr['rms'],tail_g_benefit=float(sum(p['g'][1:]-c1['g'][1:])),tail_cross_benefit=float(sum(p['cross'][1:]-c1['cross'][1:])),predicted_tail_reduction=pred,projection_tail_g=float(sum(p['g'][1:])),headroom_after_first_pct=100*(float(sum(p['g'][1:]))-dg)/pr['cost'],scores_gain_pct={h:100*(1-r['scores'][h]/pr['scores'][h]) for h in ('1','10','20','40')})
  if 'ORIGINAL' in ss:row.update(original_cost=ss['ORIGINAL']['cost'],original_rms=ss['ORIGINAL']['rms'],rc_vs_original_gain_pct=100*(1-r['cost']/ss['ORIGINAL']['cost']))
  if 'HYBRID' in dd:
   h=dd['HYBRID'];hr=ss['HYBRID'];assert np.max(abs(h['U'][0]-c1['U'][0]))<=1e-12
   row.update(hybrid_cost=hr['cost'],hybrid_gain_pct=100*(pr['cost']-hr['cost'])/pr['cost'],hybrid_tail_benefit=float(sum(p['inc'][1:]-h['inc'][1:])),hybrid_net_gain=pr['cost']-hr['cost'],continuing_RC_gain=hr['cost']-r['cost'])
  pairs.append(row)

def group(rr):
 n=len(rr);v=[r for r in rr if r['paired']];d=dict(planned_pairs=n,complete_pairs=len(v));
 if not v:return d
 def mean(k):return float(np.mean([r[k] for r in v]))
 def count(f):return sum(bool(f(r)) for r in v)
 d.update(mean_gain_pct=mean('gain_pct'),median_gain_pct=float(np.median([r['gain_pct'] for r in v])),min_gain_pct=min(r['gain_pct'] for r in v),max_gain_pct=max(r['gain_pct'] for r in v),aggregate_gain_pct=100*(1-sum(r['rc_cost'] for r in v)/sum(r['projection_cost'] for r in v)),mean_rms_gain_pct=mean('RMS_gain_pct'),aggregate_rms_gain_pct=100*(1-sum(r['rc_rms'] for r in v)/sum(r['projection_rms'] for r in v)),wins=count(lambda r:r['gain_pct']>.1),ties=count(lambda r:abs(r['gain_pct'])<=.1),losses=count(lambda r:r['gain_pct']<-.1),first_g_positive=count(lambda r:r['first_g_penalty']>1e-9),first_realized_positive=count(lambda r:r['first_realized_increment_penalty']>1e-9),tail_positive=count(lambda r:r['tail_realized_benefit']>1e-9),tail_exceeds_penalty=count(lambda r:r['net_gain']>1e-9),mean_first_g=mean('first_g_penalty'),mean_first_realized=mean('first_realized_increment_penalty'),mean_tail_benefit=mean('tail_realized_benefit'),mean_net_gain=mean('net_gain'),mean_prediction_tail_reduction=mean('predicted_tail_reduction'),predicted_tail_positive=count(lambda r:r['predicted_tail_reduction']>1e-9),predicted_tail_vs_actual_spearman=corr([r['predicted_tail_reduction'] for r in v],[r['tail_realized_benefit'] for r in v]),first_g_vs_tail_spearman=corr([r['first_g_penalty'] for r in v],[r['tail_realized_benefit'] for r in v]),nominal_tail_budget_insufficient=count(lambda r:r['first_g_penalty']>r['projection_tail_g']+1e-8),headroom_after_first_max_pct=max(r['headroom_after_first_pct'] for r in v),headroom_after_first_mean_pct=mean('headroom_after_first_pct'),mean_tail_g=mean('tail_g_benefit'),mean_tail_cross=mean('tail_cross_benefit'),horizon_mean_gain={h:float(np.mean([r['scores_gain_pct'][h] for r in v])) for h in ('1','10','20','40')},gate=bool(len(v)==n and 1-sum(r['rc_cost'] for r in v)/sum(r['projection_cost'] for r in v)>=.05 and 1-sum(r['rc_rms'] for r in v)/sum(r['projection_rms'] for r in v)>=-.05 and min(min(r['gain_pct'],r['RMS_gain_pct']) for r in v)>=-10))
 hy=[r for r in v if 'hybrid_cost' in r];o=[r for r in v if 'original_cost' in r]
 if hy:d.update(hybrid_count=len(hy),hybrid_wins=sum(r['hybrid_gain_pct']>.1 for r in hy),hybrid_ties=sum(abs(r['hybrid_gain_pct'])<=.1 for r in hy),hybrid_losses=sum(r['hybrid_gain_pct']<-.1 for r in hy),hybrid_mean_gain_pct=float(np.mean([r['hybrid_gain_pct'] for r in hy])),hybrid_aggregate_gain_pct=100*(1-sum(r['hybrid_cost'] for r in hy)/sum(r['projection_cost'] for r in hy)),hybrid_tail_exceeds_penalty=sum(r['hybrid_net_gain']>1e-9 for r in hy))
 if o:d.update(original_count=len(o),rc_vs_original_mean_gain_pct=float(np.mean([r['rc_vs_original_gain_pct'] for r in o])),rc_vs_original_aggregate_gain_pct=100*(1-sum(r['rc_cost'] for r in o)/sum(r['original_cost'] for r in o)))
 return d
summary=dict(expected_episodes=132,recorded_episodes=len(rows),complete_episodes=sum(r['complete'] for r in rows),applied_steps=nsteps,statuses=statuses,independent_replay_max=maxes,groups={f'{c}_{p}':group([r for r in pairs if r['cohort']==c and r['profile']==p]) for c in ('material','control') for p in ('zero','switch')},per_rho={f'{rho}_{p}':group([r for r in pairs if r['cohort']=='material' and r['rho']==rho and r['profile']==p]) for rho in (.3,.5,.75) for p in ('zero','switch')})
dump(OUT/'audit.json',audits);dump(OUT/'paired_results.json',pairs);dump(OUT/'summary.json',summary);dump(OUT/'all_episodes.json',rows)
with open(OUT/'paired_results.csv','w') as f:
 keys=sorted(set().union(*(r.keys() for r in pairs)));w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(pairs)
print(json.dumps(summary,indent=2))

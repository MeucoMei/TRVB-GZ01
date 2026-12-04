"""Explicit alternate preflight: ProxQP with exact algebraic decomposition of
matrix sparsity and numerical primal/dual objective gap. Original QPs and
physical feasibility audits are unchanged. This is NOT Clarabel or a hard-real-
time experiment. Fraction replaces GMP rational arithmetic when unavailable.
"""
import sys,types
from fractions import Fraction
from types import SimpleNamespace
import numpy as np
from scipy import sparse,linalg
from scipy.sparse.csgraph import connected_components

def install():
    import casadi as ca
    mod=types.ModuleType('clarabel'); mod.__version__='CG01F-CasADi-ProxQP-block-'+ca.__version__
    class Settings: pass
    class NonnegativeConeT:
        def __init__(self,n): self.n=n
    class Solver:
        def __init__(self,H,q,A,b,cones,settings):
            self.H=(H+H.T-sparse.diags(H.diagonal())).tocsc();self.A=A.tocsr();self.q=np.asarray(q);self.b=np.asarray(b)
            self.n=self.H.shape[0];self.m=self.A.shape[0]
            graph=self.H.copy();graph.data=np.ones_like(graph.data);AA=self.A.copy();AA.eliminate_zeros();AA.data=np.ones_like(AA.data)
            _,labels=connected_components(graph+AA.T@AA,directed=False);self.parts=[]
            self.zero_rows=np.where(AA.getnnz(axis=1)==0)[0]
            for k in np.unique(labels):
                ids=np.where(labels==k)[0]; rows=np.where(AA[:,ids].getnnz(axis=1)>0)[0]
                if np.any(AA[rows,:][:,labels!=k].getnnz(axis=1)):raise RuntimeError('Invalid decomposition')
                h=self.H[ids,:][:,ids].tocsc();a=self.A[rows,:][:,ids].tocsc();ch=linalg.cho_factor(h.toarray(),lower=True)
                dm_h=ca.DM(h);dm_a=ca.DM(a)
                solver=ca.conic('cg01f_qp','proxqp',{'h':dm_h.sparsity(),'a':dm_a.sparsity()},
                  {'error_on_fail':False,'print_time':False,'verbose':False,'warm_start_primal':False,'warm_start_dual':False,'proxqp':{'eps_abs':1e-10,'eps_rel':1e-10,'max_iter':10000,'verbose':False}})
                self.parts.append((ids,rows,h,a,ch,solver,dm_h,dm_a,ca.DM(np.full(len(rows),-np.inf)),ca.DM.zeros(len(ids))))
        def update(self,**kwargs):
            if 'b' in kwargs:self.b=np.asarray(kwargs['b'])
            if 'q' in kwargs:self.q=np.asarray(kwargs['q'])
        def solve(self):
            x=np.zeros(self.n);z=np.zeros(self.m);gap=0.;status=True;gaps=[]
            if len(self.zero_rows) and np.min(self.b[self.zero_rows]) < -1e-7:status=False
            for ids,rows,h,a,ch,solver,dh,da,lb,zero in self.parts:
                q=self.q[ids]; b=self.b[rows]
                r=solver(h=dh,g=ca.DM(q),a=da,lba=lb,uba=ca.DM(b),x0=zero);s=solver.stats()
                xx=np.asarray(r['x']).ravel(); mu=np.maximum(np.asarray(r['lam_a']).ravel(),0.)
                x[ids]=xx;z[rows]=mu
                res=h@xx+q+a.T@mu
                # Exact-arithmetic identity for the convex QP Lagrangian lower bound,
                # evaluated numerically; not an exact certificate.
                gd=float(-mu@(a@xx-b)+.5*res@linalg.cho_solve(ch,res));obj=float(.5*xx@h@xx+q@xx)
                gaps.append((gd,obj));gap+=max(0.,gd)
                status=bool(status and s.get('success') and np.isfinite(xx).all() and np.isfinite(mu).all())
            primal=max(0.,float(np.max(self.A@x-self.b))); objective=float(.5*x@self.H@x+self.q@x)
            ok=bool(status and primal<=1e-7 and gap<=1e-6*(1.+abs(objective)))
            self.last_audit={'primal':primal,'gap':gap,'objective':objective,'component_gaps':gaps,'components':len(self.parts)}
            return SimpleNamespace(status='Solved' if ok else 'PROXQP_GAP_REJECTED',x=x,z=z,iterations=-1)
    mod.DefaultSettings=Settings;mod.NonnegativeConeT=NonnegativeConeT;mod.DefaultSolver=Solver
    sys.modules['clarabel']=mod
    try:import gmpy2
    except ImportError:
        m=types.ModuleType('gmpy2');m.mpq=Fraction;sys.modules['gmpy2']=m

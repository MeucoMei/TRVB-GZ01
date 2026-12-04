"""Three online scales, retaining CG01C's physical problem and vertex objective.

This is a structural restriction of existing elastic/configuration-constrained
tube approaches, not a claim of a new family of MPC algorithms. All references
are the unchanged, exactly audited CG01C product references.
"""
from __future__ import annotations
import os, sys
for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'
sys.dont_write_bytecode = True
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy import sparse
import clarabel

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / 'upstream' / 'CG01C'
sys.path.insert(0, str(UPSTREAM))
from closed_loop.tube_mpc import Reference, HomotheticTubeMPC, positive_max

BLOCKS = ((0, 3, 6, 8), (1, 4, 7, 9), (2, 5))
STATE_BLOCK = np.empty(10, dtype=int)
for b, ids in enumerate(BLOCKS):
    STATE_BLOCK[list(ids)] = b
FACET_BLOCK = np.tile(np.repeat(np.arange(3), [4, 4, 2]), 2)
INPUT_BLOCK = np.tile(np.arange(3), 2)


def moments(ref, Q, R, P):
    # Use all original product vertices, preserving full Q/R/P cross terms.
    S = np.zeros((ref.nv, ref.n, 3))
    U = np.zeros((ref.nv, ref.nu, 3))
    for b, ids in enumerate(BLOCKS):
        S[:, list(ids), b] = ref.vertices[:, list(ids)]
        U[:, b, b] = ref.vertex_inputs[:, b]
    def second(V, M):
        return np.einsum('vib,ij,vjc->bc', V, M, V, optimize=True) / ref.nv
    return dict(S=S, U=U, sx=S.mean(axis=0), su=U.mean(axis=0),
                MQ=second(S,Q), MR=second(U,R), MP=second(S,P))


def physical_objective(controller, result):
    """Full mean-vertex objective including the terminal constant, all methods."""
    if not hasattr(controller, '_moments'):
        controller._moments = moments(controller.ref, controller.Q, controller.R, controller.P)
    d = controller._moments
    z, v, a = result['z'], result['v'], result['alpha']
    if a.ndim == 1:
        a = np.repeat(a[:, None], 3, axis=1)
    stage = np.einsum('ti,ij,tj->',z,controller.Q,z)
    stage += np.einsum('ti,ij,tj->',v,controller.R,v)
    stage += np.einsum('tb,bc,tc->',a,d['MQ']+d['MR'],a)
    stage += 2*np.einsum('ti,ij,jb,tb->',z,controller.Q,d['sx'],a)
    stage += 2*np.einsum('ti,ij,jb,tb->',v,controller.R,d['su'],a)
    zt=controller.gamma*z[-1]; at=controller.gamma*a[-1]+1-controller.gamma
    terminal = zt@controller.P@zt + 2*zt@controller.P@d['sx']@at + at@d['MP']@at
    return float(stage+terminal)


class BlockTubeMPC(HomotheticTubeMPC):
    """Joint convex QP with alpha_X, alpha_Y, alpha_Z, no tuning changes."""
    def _build(self):
        m=self.ref; n=m.n; nu=m.nu; N=self.N; gamma=self.gamma
        if (n,nu)!=(10,3):
            raise ValueError('Only the frozen 4+4+2 CG01C product is supported')
        # These identities make facet-wise scale coefficients exact for this model.
        for b, ids in enumerate(BLOCKS):
            other=[i for i in range(n) if i not in ids]
            if np.any(m.A[np.ix_(ids,other)]) or np.any(m.B[np.ix_(ids,[i for i in range(nu) if i!=b])]):
                raise ValueError('Physical dynamics are not block separated')
        for i,b in enumerate(FACET_BLOCK):
            if np.any(m.F[i,STATE_BLOCK!=b]):
                raise ValueError('Facets are not block separated')
        self.k=k=n+nu+3
        rows=[];rhs=[];labels=[];FA=m.F@m.A;FB=m.F@m.B
        for t in range(N):
            s=t*k
            for i,f in enumerate(m.state_normals):
                r=np.zeros(N*k);r[s:s+n]=f
                r[s+n+nu+STATE_BLOCK[i%n]]=m.state_support[i]
                rows.append(r);rhs.append(m.hx[i%n]);labels.append(('state',t,i))
            for i,f in enumerate(m.input_normals):
                r=np.zeros(N*k);r[s+n:s+n+nu]=f
                r[s+n+nu+INPUT_BLOCK[i]]=m.input_support[i]
                rows.append(r);rhs.append(m.hu[i]);labels.append(('input',t,i))
            for b in range(3):
                r=np.zeros(N*k);r[s+n+nu+b]=-1
                rows.append(r);rhs.append(0.);labels.append(('scale_nonnegative',t,b))
            for i,b in enumerate(FACET_BLOCK):
                r=np.zeros(N*k);r[s:s+n]=FA[i];r[s+n:s+n+nu]=FB[i]
                r[s+n+nu+b]=m.propagation_support[i];bound=-m.disturbance_support[i]
                if t<N-1:
                    r[s+k:s+k+n]-=m.F[i];r[s+k+n+nu+b]-=m.y[i]
                else:
                    r[s:s+n]-=gamma*m.F[i];r[s+n+nu+b]-=gamma*m.y[i]
                    bound+=(1-gamma)*m.y[i]
                rows.append(r);rhs.append(bound);labels.append(('propagation',t,i))
        full=np.asarray(rows);self.rhs=np.asarray(rhs);self.labels=labels
        self.fixed=np.arange(n);self.free=np.r_[np.arange(n,n+nu),np.arange(k,N*k)]
        self.full_G=full;self.G=sparse.csc_matrix(full[:,self.free]);self.C=full[:,self.fixed]
        self._moments=d=moments(m,self.Q,self.R,self.P)
        HS=np.zeros((k,k));HS[:n,:n]=self.Q;HS[n:n+nu,n:n+nu]=self.R
        HS[:n,-3:]=self.Q@d['sx'];HS[-3:,:n]=d['sx'].T@self.Q
        HS[n:n+nu,-3:]=self.R@d['su'];HS[-3:,n:n+nu]=d['su'].T@self.R
        HS[-3:,-3:]=d['MQ']+d['MR']
        HT=np.zeros((k,k));HT[:n,:n]=self.P
        HT[:n,-3:]=self.P@d['sx'];HT[-3:,:n]=d['sx'].T@self.P;HT[-3:,-3:]=d['MP']
        H=sparse.block_diag([2*HS]*N,format='lil');linear=np.zeros(N*k);last=(N-1)*k
        H[last:last+k,last:last+k]+=2*gamma**2*HT
        linear[last:last+n]+=2*gamma*(1-gamma)*self.P@d['sx']@np.ones(3)
        linear[last+k-3:last+k]+=2*gamma*(1-gamma)*d['MP']@np.ones(3)
        self.terminal_constant=float((1-gamma)**2*np.ones(3)@d['MP']@np.ones(3))
        H=H.tocsc();self.H=H[self.free,:][:,self.free].tocsc();self.H=(self.H+self.H.T)*.5
        self.linear_fixed=H[self.free,:][:,self.fixed].toarray();self.linear_offset=linear[self.free]
        self.row_scale=np.max(abs(self.G.toarray()),axis=1);self.row_scale[self.row_scale==0]=1
        settings=clarabel.DefaultSettings();settings.verbose=False;settings.max_threads=1
        settings.presolve_enable=False;settings.chordal_decomposition_enable=False
        settings.tol_gap_abs=settings.tol_gap_rel=settings.tol_feas=1e-9;settings.max_iter=200
        self.workspace=clarabel.DefaultSolver(sparse.triu(self.H,format='csc'),self.linear_offset,
            (sparse.diags(1/self.row_scale)@self.G).tocsc(),self.rhs/self.row_scale,
            [clarabel.NonnegativeConeT(len(self.rhs))],settings)
        self.variables=len(self.free);self.inequalities=len(self.rhs)

    def check_plan(self,state,z,v,alpha,direct=False):
        m=self.ref;g=self.gamma
        offsets=z@m.F.T+alpha[:,FACET_BLOCK]*m.y
        after=np.vstack((offsets[1:],g*offsets[-1]+(1-g)*m.y))
        errors=dict(singleton_center=float(np.max(abs(z[0]-state))),
            singleton_scale=float(np.max(abs(alpha[0]))),scale_nonnegative=positive_max(-alpha),
            state=positive_max(z@m.state_normals.T+alpha[:,np.tile(STATE_BLOCK,2)]*m.state_support-np.tile(m.hx,2)),
            input=positive_max(v@m.input_normals.T+alpha[:,INPUT_BLOCK]*m.input_support-m.hu),
            propagation=positive_max((z@m.A.T+v@m.B.T)@m.F.T+alpha[:,FACET_BLOCK]*m.propagation_support+m.disturbance_support-after),
            applied_first_input=positive_max(m.input_normals@v[0]-m.hu),
            applied_successor=positive_max(m.F@(m.A@state+m.B@v[0])+m.disturbance_support-after[0]))
        if direct:
            X=z[:,None,:]+alpha[:,None,STATE_BLOCK]*m.vertices[None,:,:]
            U=v[:,None,:]+alpha[:,None,:]*m.vertex_inputs[None,:,:]
            errors['direct_vertices']=max(positive_max(abs(X)-m.hx),positive_max(U@m.input_normals.T-m.hu),
                positive_max((X@m.A.T+U@m.B.T)@m.F.T+m.disturbance_support-after[:,None,:]))
        return errors,after[0].copy()

    def solve(self,state,*,direct=False):
        tick=perf_counter();x=np.asarray(state,float).copy();m=self.ref
        if x.shape!=(m.n,) or not np.isfinite(x).all():raise ValueError('Invalid state')
        b=self.rhs-self.C@x;linear=self.linear_offset+self.linear_fixed@x
        self.workspace.update(b=b/self.row_scale,q=linear)
        sol=self.workspace.solve();status=str(sol.status)
        result=dict(accepted=False,status=status,u=None,reference_id=m.reference_id)
        if status not in ('Solved','AlmostSolved'):
            result['seconds']=perf_counter()-tick;return result
        candidate=np.asarray(sol.x)
        if candidate.shape!=(self.variables,) or not np.isfinite(candidate).all():
            result.update(status='REJECTED_NONFINITE_SOLUTION',seconds=perf_counter()-tick);return result
        full=np.zeros(self.N*self.k);full[self.fixed]=x;full[self.free]=candidate
        stages=full.reshape(self.N,self.k);z=stages[:,:m.n];v=stages[:,m.n:m.n+m.nu];a=stages[:,-3:]
        errors,next_offset=self.check_plan(x,z,v,a,direct=direct)
        errors['qp_rows']=positive_max(self.G@candidate-b)
        residual=max(errors.values());accepted=np.isfinite(residual) and residual<=self.tolerance
        result.update(accepted=bool(accepted),status=status if accepted else 'REJECTED_NUMERICAL_AUDIT',
            u=v[0].copy() if accepted else None,numerical_residual=residual,residuals=errors,
            next_offset=next_offset,z=z.copy(),v=v.copy(),alpha=a.copy(),
            seconds=perf_counter()-tick,iterations=int(sol.iterations))
        return result


def embedding_matrix(shared,block):
    """Map original free variables to block free variables with equal scales."""
    E=np.zeros((block.N*block.k,shared.N*shared.k))
    for t in range(shared.N):
        a=t*block.k;b=t*shared.k
        E[a:a+13,b:b+13]=np.eye(13);E[a+13:a+16,b+13]=1
    return E[np.ix_(block.free,shared.free)]


def embedding_audit(shared,block):
    E=embedding_matrix(shared,block);index={label:i for i,label in enumerate(block.labels)}
    keep=[index[label] for label in shared.labels]
    def err(a,b):return float(np.max(abs(np.asarray(a)-np.asarray(b)))/(1+np.max(abs(np.asarray(b)))))
    errors=dict(constraints=err(block.G[keep]@E,shared.G.toarray()),
        state_coefficients=err(block.C[keep],shared.C),rhs=err(block.rhs[keep],shared.rhs),
        hessian=err(E.T@block.H@E,shared.H.toarray()),
        linear_offset=err(E.T@block.linear_offset,shared.linear_offset),
        linear_fixed=err(E.T@block.linear_fixed,shared.linear_fixed))
    return dict(passed=max(errors.values())<=1e-10,normalized_errors=errors,
        shared_variables=shared.variables,block_variables=block.variables,
        shared_inequalities=shared.inequalities,block_inequalities=block.inequalities,
        redundant_nonnegative_rows_when_tied=2*shared.N)

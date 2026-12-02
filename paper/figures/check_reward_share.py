# Reward direct term = (beta/2)(Var V_t1 - Var V_t2); per-noise price of entropy per unit of direct reward, on the two-mode mixture and the unit Gaussian.
import numpy as np
def run(name,p0fn,Rfn):
    x0=np.linspace(-7,7,801); dx0=x0[1]-x0[0]
    p0=p0fn(x0); p0=p0/(p0.sum()*dx0); R=Rfn(x0)
    ER=(p0*R).sum()*dx0; VarR=(p0*(R-ER)**2).sum()*dx0
    ts=(np.arange(400)+.5)/400; X=np.linspace(-10,10,1401); dX=X[1]-X[0]
    def at(t):
        K=np.exp(-(X[:,None]-(1-t)*x0[None,:])**2/(2*t*t))*p0
        N=K.sum(1)+1e-300; px=N*dx0/np.sqrt(2*np.pi*t*t)
        V=(K*R).sum(1)/N
        m=px>1e-10
        g=np.gradient(V,dX); L=np.gradient(g,dX)
        Eg2=(px[m]*g[m]**2).sum()*dX; EL=(px[m]*L[m]).sum()*dX
        EV=(px[m]*V[m]).sum()*dX; VarV=(px[m]*(V[m]-EV)**2).sum()*dX
        return (t,t/(1-t)*Eg2,t/(1-t)*EL,VarV)
    a=np.array([at(t) for t in ts])
    direct=a[:,1].mean()
    print(f"{name}: VarR {VarR:.4f} direct reward {direct:.4f} (VarR/2 {VarR/2:.4f}) VarV(.5) {np.interp(.5,a[:,0],a[:,3]):.4f}")
    # Var V_t must fall from VarR to 0, and the direct reward above tau equals (Var V_tau)/2
    for tau in (.5,.85,.93,.96,.98):
        idx=a[:,0]>=tau
        ab=a[idx,1].sum()/400
        print(f"  tau {tau}: direct reward above {ab:.4f} = VarV/2 {np.interp(tau,a[:,0],a[:,3])/2:.4f}; share {ab/direct:.3f}; price -dH/dR at tau {-at(tau)[2]/at(tau)[1]:.3f}")
g=lambda m,s: (lambda x: np.exp(-(x-m)**2/(2*s*s))/np.sqrt(2*np.pi*s*s))
run("Gaussian -x^2/2",g(0,1),lambda x:-x**2/2)
run("mixture -x^2/2",lambda x:.5*g(-1.5,.5)(x)+.5*g(1.5,.5)(x),lambda x:-x**2/2)
run("mixture tanh(x-1.5)",lambda x:.5*g(-1.5,.5)(x)+.5*g(1.5,.5)(x),lambda x:np.tanh(x-1.5))

# Entropy budget on a 1-d two-mode mixture with a sigmoid reward: direct + transport should equal dH/dbeta = -Cov(R, log p0).
import numpy as np
m=[-1.5,1.5]; s0=.5
x0=np.linspace(-6,6,1501); dx0=x0[1]-x0[0]
p0=sum(.5*np.exp(-(x0-mi)**2/(2*s0**2))/np.sqrt(2*np.pi*s0**2) for mi in m)
for name,R in (("tanh",np.tanh(x0)),("tanh shifted",np.tanh(x0-1.5)),("quadratic",-x0**2/2),("linear",x0)):
    ER=(p0*R).sum()*dx0
    exact=-(p0*(R-ER)*np.log(p0+1e-300)).sum()*dx0
    ts=(np.arange(800)+.5)/800; X=np.linspace(-9,9,2401); dX=X[1]-X[0]
    direct,transport=[],[]
    for t in ts:
        a=1-t
        K=np.exp(-(X[:,None]-a*x0[None,:])**2/(2*t*t))*p0
        N=K.sum(1)+1e-300
        px=N*dx0/np.sqrt(2*np.pi*t*t)
        V=(K*R).sum(1)/N; mx=(K*x0).sum(1)/N
        v=(X-mx)/t
        mask=px>1e-10
        V2=np.gradient(np.gradient(V,dX),dX); dv=np.gradient(v,dX)
        EV=(px[mask]*V[mask]).sum()*dX
        direct.append(t/(1-t)*(px[mask]*V2[mask]).sum()*dX)
        transport.append(-(px[mask]*(V[mask]-EV)*dv[mask]).sum()*dX)
    D=np.mean(direct); T=np.mean(transport)
    print(f"{name:14s} direct {D:+.4f} transport {T:+.4f} sum {D+T:+.4f} exact {exact:+.4f}")

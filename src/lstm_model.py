"""Single-layer, 16-cell NumPy LSTM with full backpropagation through time."""
import numpy as np


def initialize(seed=42, m=16):
    rng = np.random.default_rng(seed)
    b = np.zeros(4*m)
    b[m:2*m] = 1  # Forget bias
    return [rng.normal(0,0.23,(m+2,4*m)),b,rng.normal(0,0.2,(m,24)),np.zeros(24)]


def forward(params, X):
    W,b,V,d = params
    h = c = np.zeros((len(X),len(V)))
    cache = []
    for x in X.transpose(1,0,2):
        z = np.hstack((x,h))
        a = z@W+b
        i,f,o = np.split(1/(1+np.exp(-a[:,:3*len(V)])),3,axis=1)
        g = np.tanh(a[:,3*len(V):])
        prev = c
        c = f*prev+i*g
        t = np.tanh(c)
        h = o*t
        cache.append((z,prev,i,f,o,g,t))
    return h@V+d,h,cache


def predict(params,X):
    return forward(params,X)[0]


def gradients(params,X,y):
    W,b,V,d = params
    pred,h,cache = forward(params,X)
    dy = 2*(pred-y)/y.size
    dh,dc = dy@V.T,0
    dw,db = np.zeros_like(W),np.zeros_like(b)
    for z,prev,i,f,o,g,t in reversed(cache):
        dc = dc+dh*o*(1-t*t)
        da = np.hstack((dc*g*i*(1-i),dc*prev*f*(1-f),dh*t*o*(1-o),dc*i*(1-g*g)))
        dw += z.T@da
        db += da.sum(0)
        dh,dc = (da@W.T)[:,2:],dc*f
    return [dw,db,h.T@dy,dy.sum(0)]


def train(X,y,xv,yv,epochs=55):
    p = initialize()
    rng = np.random.default_rng(42)
    m,v = [np.zeros_like(a) for a in p],[np.zeros_like(a) for a in p]
    best_loss,step,history = np.inf,0,[]
    for epoch in range(1,epochs+1):
        for idx in np.array_split(rng.permutation(len(X)),7):
            step += 1
            for j,grad in enumerate(gradients(p,X[idx],y[idx])):
                m[j] = .9*m[j]+.1*grad
                v[j] = .999*v[j]+.001*grad**2
                p[j] -= .009*(m[j]/(1-.9**step))/(np.sqrt(v[j]/(1-.999**step))+1e-8)
        loss = np.mean((predict(p,X)-y)**2)
        val = np.mean((predict(p,xv)-yv)**2)
        history.append((epoch,loss,val))
        if val < best_loss:
            best_loss,best_epoch,best = val,epoch,[a.copy() for a in p]
    return best,history,best_epoch

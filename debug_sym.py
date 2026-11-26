import numpy as np, math
from scipy.spatial import cKDTree
phi=(1+5**0.5)/2
dots=np.array([[0,1,phi],[0,1,-phi],[0,-1,phi],[0,-1,-phi],
               [1,phi,0],[1,-phi,0],[-1,phi,0],[-1,-phi,0],
               [phi,0,1],[-phi,0,1],[phi,0,-1],[-phi,0,-1]],float)
V=dots/math.sqrt(1+phi*phi)
faces=[[0,4,8],[1,4,10],[2,5,8],[3,5,10],[0,6,9],[1,6,11],[2,7,9],[3,7,11],
       [0,2,8],[0,2,9],[1,3,10],[1,3,11],[4,6,0],[4,6,1],[5,7,2],[5,7,3],
       [8,10,4],[8,10,5],[9,11,6],[9,11,7]]
def normalize(v):
    v=np.asarray(v,float); n=np.linalg.norm(v); return v/n if n>0 else v
def angle(a,b): return float(np.arccos(np.clip(np.dot(normalize(a),normalize(b)),-1,1)))
def slerp(a,b,t):
    a,b=normalize(a),normalize(b); th=angle(a,b)
    if th<1e-12: return a.copy()
    s=math.sin(th); return normalize(math.sin((1-t)*th)/s*a+math.sin(t*th)/s*b)
def gen_meta(n):
    pts=[]; fid=[]; isedge=[]
    for fi,f in enumerate(faces):
        a,b,c=V[f[0]],V[f[1]],V[f[2]]
        ab=[slerp(a,b,i/n) for i in range(n+1)]; bc=[slerp(b,c,i/n) for i in range(n+1)]; ca=[slerp(c,a,i/n) for i in range(n+1)]
        for i in range(n+1):
            for j in range(i+1):
                s1=slerp(ab[i],ca[n-i],0 if i==0 else j/i); s2=slerp(ca[n-j],bc[j],0 if n-j==0 else (i-j)/(n-j)); s3=slerp(bc[n-i+j],ab[i-j],0 if n-i+j==0 else (n-i)/(n-i+j))
                pts.append(normalize(s1+s2+s3)); fid.append(fi); isedge.append((i==0) or (j==0) or (j==i))
    seen={}; keep=[]
    for k,p in enumerate(pts):
        key=tuple(np.round(p,10))
        if key not in seen: seen[key]=k; keep.append(k)
    return np.array([pts[k] for k in keep]), np.array(fid)[keep], np.array(isedge)[keep]
def exp_map(p, ang_deg, u):
    th=math.radians(ang_deg); return normalize(math.cos(th)*p+math.sin(th)*u)
def rot_axis(k,theta):
    k=normalize(k); c=math.cos(theta); s=math.sin(theta)
    K=np.array([[0,-k[2],k[1]],[k[2],0,-k[0]],[-k[1],k[0],0]]); return np.eye(3)*c+s*K+(1-c)*np.outer(k,k)
axis_v=normalize(V[1]); axis_f=normalize(V[0]+V[4]+V[8])
gens=[rot_axis(axis_v,2*math.pi/5),rot_axis(axis_v,-2*math.pi/5),rot_axis(axis_f,2*math.pi/3),rot_axis(axis_f,-2*math.pi/3)]
G=set(); Mlist=[]
def keyof(M): return tuple(np.round(M.ravel(),8))
todo=[np.eye(3)]
while todo:
    M=todo.pop(); kk=keyof(M)
    if kk in G: continue
    G.add(kk); Mlist.append(M)
    for g in gens: todo.append(g@M)
print('群元数',len(Mlist))
def max_sym_dev(P):
    tree=cKDTree(P); worst=0.0
    for M in Mlist:
        d,_=tree.query((M@P.T).T); worst=max(worst,d.max())
    return math.degrees(worst)
n=27; P0,fi,isedge=gen_meta(n)
print('P0 对称偏差 =', max_sym_dev(P0))
Cs=np.array([normalize(V[faces[k][0]]+V[faces[k][1]]+V[faces[k][2]]) for k in range(20)])
is_vertex=np.zeros(len(P0),bool)
for v in V:
    is_vertex|=(np.array([angle(P0[k],v) for k in range(len(P0))])<1e-6)
distC=np.array([[angle(P0[k],Cs[c]) for c in range(20)] for k in range(len(P0))])
order=distC.argsort(axis=1); assigned=order[:,0]; gap=distC[np.arange(len(P0)),order[:,1]]-distC[np.arange(len(P0)),order[:,0]]
TOL=1e-4; uniq=np.zeros(len(P0),bool)
for k in range(len(P0)):
    if is_vertex[k] or isedge[k]: continue
    if gap[k]>TOL: uniq[k]=True
print('唯一内部',uniq.sum(),'固定',len(P0)-uniq.sum())
Ptriv=np.empty_like(P0)
for k in range(len(P0)):
    if not uniq[k]: Ptriv[k]=P0[k]; continue
    cc=Cs[assigned[k]]; ur=normalize(cc-np.dot(cc,P0[k])*P0[k]); Ptriv[k]=exp_map(P0[k],0.05,ur)
print('平凡常数径向场 对称偏差 =', max_sym_dev(Ptriv))
# 诊断：对 Ptriv 找最不一致的点与群元
treeT=cKDTree(Ptriv)
worst=0.0; wk=None; wg=None; wq=None
for gi,M in enumerate(Mlist):
    gP=(M@Ptriv.T).T
    d,idx=treeT.query(gP)
    md=d.max()
    if md>worst:
        worst=md; wk=int(np.argmax(d)); wg=gi; wq=int(idx[wk])
print('Ptriv 最不一致: 偏差=',math.degrees(worst),'点k=',wk,'群元g=',wg,'匹配q=',wq)
print('  p=',np.round(P0[wk],6),' g*p=',np.round((Mlist[wg]@P0[wk]),6))
print('  assigned[k]=',assigned[wk],' assigned[q]=',assigned[wq])
print('  Ptriv[k]=',np.round(Ptriv[wk],6))
print('  Ptriv[q]=',np.round(Ptriv[wq],6),' g*Ptriv[k]=',np.round((Mlist[wg]@Ptriv[wk]),6))
def h_of(g):
    h=np.zeros(20,int)
    for j in range(20):
        dd=[angle(Mlist[g]@Cs[j],Cs[c]) for c in range(20)]; h[j]=int(np.argmin(dd))
    return h
hk=h_of(wg)
print('  h(assigned[k])=',hk[assigned[wk]],' assigned[q]=',assigned[wq])
print('  uniq[k]=',bool(uniq[wk]),' uniq[q]=',bool(uniq[wq]),' gap[k]=',gap[wk])


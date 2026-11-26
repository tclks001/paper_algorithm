"""
验证用户假设：当前 leg 版（短边已锁径向）下，斜边(AG, b==c 中线)上的点是否偏离斜边。
1) 重建 leg 版 Popt（用上次存的 m0,a 精确重建），画出 face0 斜边点的位移并分解 沿斜边/偏离斜边。
2) 拟合 hypp 变体（短边+斜边都锁径向）和 edge 变体（原棱 c==0 锁径向），测对称性+rho。
"""
import numpy as np, math, json, time
from scipy.spatial import ConvexHull, cKDTree
from scipy.optimize import minimize

phi=(1+5**0.5)/2
dots=np.array([[0,1,phi],[0,1,-phi],[0,-1,phi],[0,-1,-phi],
               [1,phi,0],[1,-phi,0],[-1,phi,0],[-1,-phi,0],
               [phi,0,1],[-phi,0,1],[phi,0,-1],[-phi,0,-1]],float)
V=dots/math.sqrt(1+phi*phi)
faces=[[0,4,8],[1,4,10],[2,5,8],[3,5,10],
       [0,6,9],[1,6,11],[2,7,9],[3,7,11],
       [0,2,8],[0,2,9],[1,3,10],[1,3,11],
       [4,6,0],[4,6,1],[5,7,2],[5,7,3],
       [8,10,4],[8,10,5],[9,11,6],[9,11,7]]
def normalize(v):
    v=np.asarray(v,float); n=np.linalg.norm(v); return v/n if n>0 else v
def angle(a,b): return float(np.arccos(np.clip(np.dot(normalize(a),normalize(b)),-1,1)))
def slerp(a,b,t):
    a,b=normalize(a),normalize(b); th=angle(a,b)
    if th<1e-12: return a.copy()
    s=math.sin(th); return normalize(math.sin((1-t)*th)/s*a+math.sin(t*th)/s*b)
def gen_meta(n):
    pts=[]; fid=[]; Ii=[]; Jj=[]; isedge=[]
    for fi,f in enumerate(faces):
        a,b,c=V[f[0]],V[f[1]],V[f[2]]
        ab=[slerp(a,b,i/n) for i in range(n+1)]; bc=[slerp(b,c,i/n) for i in range(n+1)]; ca=[slerp(c,a,i/n) for i in range(n+1)]
        for i in range(n+1):
            for j in range(i+1):
                s1=slerp(ab[i],ca[n-i],0 if i==0 else j/i); s2=slerp(ca[n-j],bc[j],0 if n-j==0 else (i-j)/(n-j)); s3=slerp(bc[n-i+j],ab[i-j],0 if n-i+j==0 else (n-i)/(n-i+j))
                pts.append(normalize(s1+s2+s3)); fid.append(fi); Ii.append(i); Jj.append(j)
                isedge.append((i==0) or (j==0) or (j==i))
    seen={}; keep=[]
    for k,p in enumerate(pts):
        key=tuple(np.round(p,10))
        if key not in seen: seen[key]=k; keep.append(k)
    return (np.array([pts[k] for k in keep]), np.array(fid)[keep],
            np.array(Ii)[keep], np.array(Jj)[keep], np.array(isedge)[keep])
def sph_circumradius(a,b,c):
    aa,bb,cc=angle(a,b),angle(b,c),angle(c,a); s=(aa+bb+cc)/2
    val=math.sin(s-aa)*math.sin(s-bb)*math.sin(s-cc)/math.sin(s)
    return 0.0 if val<=0 else 2*math.atan(math.sqrt(val))
def rho(P):
    h=ConvexHull(P); mx=0.0
    for t in h.simplices:
        r=sph_circumradius(P[t[0]],P[t[1]],P[t[2]]); mx=max(mx,r)
    return math.degrees(mx)
def exp_map(p, ang_deg, u):
    th=math.radians(ang_deg); return normalize(math.cos(th)*p + math.sin(th)*u)
def build_fields(P0, fi):
    Cs=np.array([normalize(V[faces[k][0]]+V[faces[k][1]]+V[faces[k][2]]) for k in range(20)])
    N=len(P0); C=np.array([Cs[fi[k]] for k in range(N)])
    dev=np.array([math.degrees(angle(P0[k],C[k])) for k in range(N)])
    is_vertex=np.zeros(N,bool)
    for v in V:
        d=np.array([angle(P0[k],v) for k in range(N)]); is_vertex|=(d<1e-6)
    u_edge=np.zeros((N,3))
    for k in range(N):
        f=faces[fi[k]]; A,B,Cc=V[f[0]],V[f[1]],V[f[2]]
        edges=[(A,B),(B,Cc),(Cc,A)]; best=None; best_err=1e9
        for (X,Y) in edges:
            err=abs(angle(P0[k],X)+angle(P0[k],Y)-angle(X,Y))
            if err<best_err: best_err=err; best=(X,Y)
        X,Y=best; n_e=normalize(np.cross(X,Y)); u_edge[k]=normalize(np.cross(P0[k],n_e))
    min_bary=np.zeros(N)
    for k in range(N):
        f=faces[fi[k]]; A,B,Cc=V[f[0]],V[f[1]],V[f[2]]
        n_plane=normalize(np.cross(B-A,Cc-A)); pp=P0[k]-np.dot(P0[k],n_plane)*n_plane
        v0=B-A; v1=Cc-A; v2=pp-A
        d00=np.dot(v0,v0); d01=np.dot(v0,v1); d11=np.dot(v1,v1); d20=np.dot(v2,v0); d21=np.dot(v2,v1)
        denom=d00*d11-d01*d01
        if abs(denom)>1e-20:
            al=(d11*d20-d01*d21)/denom; be=(d00*d21-d01*d20)/denom; ga=1-al-be
            min_bary[k]=max(0.0,min(al,be,ga))
    return C,dev,is_vertex,u_edge,min_bary,Cs

# 旋转群
def rot_axis(k, theta):
    k=normalize(k); c=math.cos(theta); s=math.sin(theta)
    K=np.array([[0,-k[2],k[1]],[k[2],0,-k[0]],[-k[1],k[0],0]])
    return np.eye(3)*c + s*K + (1-c)*np.outer(k,k)
axis_v=normalize(V[1]); axis_f=normalize(V[0]+V[4]+V[8])
gens=[rot_axis(axis_v,2*math.pi/5),rot_axis(axis_v,-2*math.pi/5),
      rot_axis(axis_f,2*math.pi/3),rot_axis(axis_f,-2*math.pi/3)]
G=set(); Mlist=[]
def keyof(M): return tuple(np.round(M.ravel(),8))
todo=[np.eye(3)]
while todo:
    M=todo.pop(); kk=keyof(M)
    if kk in G: continue
    G.add(kk); Mlist.append(M)
treeV=cKDTree(V)
for M in Mlist:
    d,_=treeV.query((M@V.T).T); assert d.max()<1e-6
def max_sym_dev(P):
    tree=cKDTree(P); worst=0.0
    for M in Mlist:
        d,_=tree.query((M@P.T).T); worst=max(worst,d.max())
    return math.degrees(worst)

def make_corrector(P0,fi,I,J,isedge,mode,band=0.08):
    C,dev,is_vertex,u_edge,min_bary,Cs=build_fields(P0,fi)
    n=27; a=I.astype(int); b=J.astype(int); c=n-a-b
    n3,nh=n//3,n//2
    is_leg=((a==b)&(a>=n3)&(a<=nh))
    is_hyp=(b==c)                       # 斜边 AG（中线，从顶点A到面心G）
    is_edgelock=(c==0)|(b==0)          # 原棱 AB / CA（face0 半面内的两条原棱）
    N=len(P0)
    u_rad=np.array([normalize(C[k]-np.dot(C[k],P0[k])*P0[k]) for k in range(N)])
    class Corr:
        def __init__(self):
            self.N=N; self.dev=dev; self.is_vertex=is_vertex
            self.u_rad=u_rad; self.u_edge=u_edge; self.min_bary=min_bary
            self.mode=mode; self.is_leg=is_leg; self.is_hyp=is_hyp
            self.is_edgelock=is_edgelock; self.band=band; self.P0=P0
        def dir_of(self,k):
            if self.is_vertex[k]: return self.u_rad[k]
            if self.mode=='leg' and self.is_leg[k]: return self.u_rad[k]
            if self.mode=='hypp' and (self.is_leg[k] or self.is_hyp[k]): return self.u_rad[k]
            if self.mode=='edge' and self.is_edgelock[k]: return self.u_rad[k]
            wb=min(1.0,max(0.0,(self.band-self.min_bary[k])/self.band))
            if wb<=1e-6: return self.u_rad[k]
            if wb>=1-1e-6: return self.u_edge[k]
            return normalize((1-wb)*self.u_rad[k]+wb*self.u_edge[k])
        def apply(self,raw):
            m0,a=raw; m=m0+a*self.dev
            P=np.empty_like(self.P0)
            for k in range(self.N):
                if self.is_vertex[k] or abs(m[k])<1e-9: P[k]=self.P0[k]; continue
                P[k]=exp_map(self.P0[k],m[k],self.dir_of(k))
            return P
        def objective(self,raw): return rho(self.apply(raw))
    return Corr()
def fit(mode,P0,fi,I,J,isedge,x0):
    corr=make_corrector(P0,fi,I,J,isedge,mode)
    t0=time.time()
    res=minimize(corr.objective,x0,method='Nelder-Mead',
                 options={'maxiter':600,'initial_simplex':np.array([x0,[x0[0]+2e-4,x0[1]],[x0[0],x0[1]+2e-4]]),
                          'xatol':1e-9,'fatol':1e-10})
    raw=list(res.x); Popt=corr.apply(raw); r=rho(Popt); sd=max_sym_dev(Popt)
    print(f"[{mode:6s}] rho_max={r:.6f}°  sym_dev={sd:.6e}°  <=1.5:{'YES' if r<=1.5 else 'NO'}  m0={raw[0]:.6f} a={raw[1]:.6f}  ({time.time()-t0:.0f}s)")
    return dict(mode=mode,rho=r,sym_dev=sd,raw=raw,Popt=Popt)

# ========== 主流程 ==========
n=27; M=10*n*n+2
P0,fi,I,J,isedge=gen_meta(n)
print(f"=== n={n} M={M}  基线 rho_max={rho(P0):.6f}° ===")

# 1) 重建 leg 版 Popt（用已存系数，精确重建，无需重拟合）
leg_m0,leg_a=0.09881825170235156,-0.0029352947096165554
corr_leg=make_corrector(P0,fi,I,J,isedge,'leg')
Popt_leg=corr_leg.apply([leg_m0,leg_a])

# 2) 画 face0 斜边(AG, b==c) 上的点位移并分解
A,B,Cc=V[faces[0][0]],V[faces[0][1]],V[faces[0][2]]
n_plane=normalize(np.cross(B-A,Cc-A))
e1=normalize(B-A); e2=normalize(np.cross(n_plane,e1))
def to2d(X):
    v=X-A; return np.array([np.dot(v,e1),np.dot(v,e2)])
A2,F2,G2=to2d(A),to2d((A+B)/2),to2d((A+B+Cc)/3)
# face0 点的索引
face0idx=np.where(fi==0)[0]
a=I[face0idx].astype(int); b=J[face0idx].astype(int); c=n-a-b
hyp_mask=(b==c)   # 斜边 AG
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,ax=plt.subplots(figsize=(7.5,7.5))
ax.plot([A2[0],F2[0]],[A2[1],F2[1]],'k-',lw=1.5)
ax.plot([F2[0],G2[0]],[F2[1],G2[1]],'k--',lw=1.5,label='short edge F->G (locked radial)')
ax.plot([A2[0],G2[0]],[A2[1],G2[1]],'k:',lw=1.8,label='hypotenuse A->G (test)')
ax.scatter(to2d(P0[face0idx])[:,0],to2d(P0[face0idx])[:,1],s=14,c='lightgray',edgecolors='gray',linewidths=.3,label='P0')
ax.scatter(to2d(Popt_leg[face0idx])[:,0],to2d(Popt_leg[face0idx])[:,1],s=8,c='blue',label='Popt (leg)')
# 斜边点高亮 + 箭头
Ph0=P0[face0idx][hyp_mask]; Ph= Popt_leg[face0idx][hyp_mask]
hi=face0idx[hyp_mask]
for kk in range(len(hi)):
    p0=to2d(Ph0[kk]); p1=to2d(Ph[kk])
    ax.annotate('',xy=p1,xytext=p0,arrowprops=dict(arrowstyle='->',color='red',lw=.9,alpha=.85))
ax.scatter(to2d(Ph0)[:,0],to2d(Ph0)[:,1],s=70,facecolors='none',edgecolors='red',linewidths=1.3,label='hypotenuse pts')
ax.annotate('A (30, vertex, fixed)',A2,textcoords='offset points',xytext=(4,2),fontsize=9)
ax.annotate('F (90, edge-mid)',F2,textcoords='offset points',xytext=(6,-4),fontsize=9)
ax.annotate('G (60, face-center)',G2,textcoords='offset points',xytext=(6,2),fontsize=9)
ax.set_aspect('equal'); ax.set_title('N=27 face0: displacement of HYPOTENUSE points (leg algo)\nred arrows=P0->Popt on hypotenuse A->G')
ax.legend(loc='upper right',fontsize=8)
fig.tight_layout(); fig.savefig("E:/毕业论文/算法/fig_hypotenuse_disp.png",dpi=140)
print("\n[出图] fig_hypotenuse_disp.png")

# 分解斜边点位移：沿斜边(朝面心=ur) vs 偏离斜边(垂直ur)
uarad=np.array([normalize((A+B+Cc)/3 - np.dot((A+B+Cc)/3,P0[k])*P0[k]) for k in hi])
disp=Ph-Ph0
along=[]; perp=[]
for kk in range(len(hi)):
    d=disp[kk]-np.dot(disp[kk],Ph0[kk])*Ph0[kk]   # 切平面分量
    al=np.dot(d,uarad[kk]); pp=d-al*uarad[kk]
    along.append(al); perp.append(np.linalg.norm(pp))
along=np.degrees(np.array(along)); perp=np.degrees(np.array(perp))
tot=np.degrees(np.arccos(np.clip(np.sum(Ph0*Ph,axis=1),-1,1)))
order=np.argsort(-tot)
print("\n  斜边点(b==c)位移分解 (单位:度):")
print("  {:>6s} {:>10s} {:>12s} {:>12s} {:>8s}".format("idx","|disp|","along_hyp","off_hyp","b(=c)"))
for kk in order:
    print("  {:6d} {:10.5f} {:12.5f} {:12.5f} {:8d}".format(hi[kk],tot[kk],along[kk],perp[kk],int(b[hyp_mask][kk])))
print("  斜边点最大偏离斜边分量 = {:.5f} deg".format(perp.max()))

# 3) 拟合 hypp 与 edge
x0=[0.0011,0.00413]
res_hypp=fit('hypp',P0,fi,I,J,isedge,x0)
res_edge=fit('edge',P0,fi,I,J,isedge,x0)

print("\n================ 汇总 ================")
print(f"{'leg (recon)':12s}: rho={rho(Popt_leg):.6f}°  sym_dev={max_sym_dev(Popt_leg):.6e}°  (已存系数重建)")
print(f"{'hypp':12s}: rho={res_hypp['rho']:.6f}°  sym_dev={res_hypp['sym_dev']:.6e}°")
print(f"{'edge':12s}: rho={res_edge['rho']:.6f}°  sym_dev={res_edge['sym_dev']:.6e}°")
print(f"{'median(旧)':12s}: rho=1.494609°  sym_dev=0.159990°  (锁全部三条中线)")

json.dump({
  'leg_recon':{'rho':rho(Popt_leg),'sym_dev':max_sym_dev(Popt_leg)},
  'hypp':res_hypp,'edge':res_edge
}, open("E:/毕业论文/算法/hypotenuse_result.json","w"),indent=2,default=str)
print("\n[保存] hypotenuse_result.json")

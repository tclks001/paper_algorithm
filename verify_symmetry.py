"""
独立验证 + 真正可证明对称的修正方案
=========================================================================
A) 复现 improve_corrected.py 的修正点集，用 60 个旋转对称检验其是否对称。
B) 提出"真正对称径向方案"：
   - 每个点取 20 个面心中"唯一最近"的那个面心；若最近与次近之差 < tol（即位于棱附近/并列），则固定不动；
   - 唯一最近的内部点沿"朝该面心"的切向位移 m(dev)=m0+a*dev；棱/顶点/并列点固定。
   该定义只用对称数据（点位置 + 20 面心 + 12 顶点），故平移协变 ⇒ 整体 120 阶对称，且棱点原地不动 ⇒ 无裂缝。
C) Nelder-Mead 拟合 m0,a，检验对称性与 rho_max。
"""
import numpy as np, math, json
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

# ---------- 旋转二十面体群（60） ----------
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
    for g in gens: todo.append(g@M)
Gmats=Mlist
treeV=cKDTree(V)
for M in Gmats:
    d,_=treeV.query((M@V.T).T); assert d.max()<1e-6
print(f"旋转群元素数 = {len(Gmats)}（应 60），校验通过")

def max_sym_dev(P):
    tree=cKDTree(P); worst=0.0
    for M in Gmats:
        d,_=tree.query((M@P.T).T); worst=max(worst,d.max())
    return math.degrees(worst)

# ---------- A) 当前边界感知修正复现 ----------
n=27; P0,fi,I,J,isedge=gen_meta(n)
cache="E:/毕业论文/算法/corrected_coef_n27.json"; raw=json.load(open(cache))['raw']
Cs=np.array([normalize(V[faces[k][0]]+V[faces[k][1]]+V[faces[k][2]]) for k in range(20)])
N=len(P0)
C=np.array([Cs[fi[k]] for k in range(N)])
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
u0,u1,u2=raw; p,q,r=u0*u0,u1*u1,u2*u2
m=np.array([p+q*dev[k]+r*dev[k]**2 for k in range(N)])
u_rad=np.array([normalize(C[k]-np.dot(C[k],P0[k])*P0[k]) for k in range(N)])
Popt=np.empty_like(P0)
for k in range(N):
    if is_vertex[k] or abs(m[k])<1e-9: Popt[k]=P0[k]; continue
    wb=min(1.0,max(0.0,(0.08-min_bary[k])/0.08))
    if wb<=1e-6: uu=u_rad[k]
    elif wb>=1-1e-6: uu=u_edge[k]
    else: uu=normalize((1-wb)*u_rad[k]+wb*u_edge[k])
    Popt[k]=exp_map(P0[k],m[k],uu)
print("\n===== A) 当前边界感知修正（improve_corrected.py） =====")
print(f"rho_max = {rho(Popt):.6f}°")
print(f"最大对称偏差 = {max_sym_dev(Popt):.6f}° -> {'对称✓' if max_sym_dev(Popt)<1e-4 else '不对称✗（Kimi 成立）'}")

# ---------- B) 真正对称径向方案 ----------
TOL_DEG=1e-4   # 最近与次近面心角距差小于此值 ⇒ 视为并列，固定不动
distC=np.array([[angle(P0[k],Cs[c]) for c in range(20)] for k in range(N)])
order=distC.argsort(axis=1)
assigned=order[:,0]; gap=distC[np.arange(N),order[:,1]]-distC[np.arange(N),order[:,0]]
unique_int=np.zeros(N,bool)
for k in range(N):
    if is_vertex[k] or isedge[k]: continue
    if gap[k]>TOL_DEG: unique_int[k]=True
print(f"\n[对称径向] 唯一内部点数 = {unique_int.sum()}，固定点数 = {N-unique_int.sum()}")
dev_s=distC[np.arange(N),assigned]
def sym_radial_rho(coef):
    m0,a=coef; mm=m0+a*dev_s
    P=np.empty_like(P0)
    for k in range(N):
        if not unique_int[k] or abs(mm[k])<1e-12: P[k]=P0[k]; continue
        cc=Cs[assigned[k]]; ur=normalize(cc-np.dot(cc,P0[k])*P0[k]); P[k]=exp_map(P0[k],mm[k],ur)
    return rho(P), P
res=minimize(lambda c: sym_radial_rho(c)[0], x0=[0,0], method='Nelder-Mead',
             options={'maxiter':800,'initial_simplex':np.array([[0,0],[5e-4,0],[0,5e-4]]),'xatol':1e-10,'fatol':1e-11})
rho_sym,P_sym=sym_radial_rho(res.x)
print(f"\n===== B) 真正对称径向修正 =====")
print(f"最优 rho_max = {rho_sym:.6f}°  系数 m0={res.x[0]:.6f}, a={res.x[1]:.6f}")
print(f"最大对称偏差 = {max_sym_dev(P_sym):.6e}° -> {'对称✓' if max_sym_dev(P_sym)<1e-4 else '不对称✗'}")
print(f"≤1.5°? {'YES' if rho_sym<=1.5 else 'NO'}")

print("\n================ 汇总 ================")
print(f"基线 P0              rho_max={rho(P0):.6f}°")
print(f"当前边界感知修正      rho_max={rho(Popt):.6f}°  对称偏差={max_sym_dev(Popt):.6f}°")
print(f"真正对称径向修正      rho_max={rho_sym:.6f}°  对称偏差={max_sym_dev(P_sym):.6e}°")
# 保存对称方案结果
json.dump({'m0':float(res.x[0]),'a':float(res.x[1]),'rho':rho_sym,
           'sym_dev':max_sym_dev(P_sym),'n_unique':int(unique_int.sum())},
          open("E:/毕业论文/算法/sym_radial_result.json","w"),indent=2)
np.savetxt("E:/毕业论文/算法/sym_radial_points_n27.csv", P_sym, delimiter=",")

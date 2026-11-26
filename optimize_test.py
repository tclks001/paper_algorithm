"""
优化器对比测试（保持二十面体对称）：哪种方法真正降低 ρ_max。
生成带元数据(face,i,j)；三种更新均作用于完整对称点集（初值对称→更新等变→自动保持对称）。
目标：min 全局最大外接圆 ρ_max。
"""
import numpy as np, math, time
from scipy.spatial import ConvexHull, cKDTree
phi=(1+5**0.5)/2
dots=np.array([[0,1,phi],[0,1,-phi],[0,-1,phi],[0,-1,-phi],
               [1,phi,0],[1,-phi,0],[-1,phi,0],[-1,-phi,0],
               [phi,0,1],[-phi,0,1],[phi,0,-1],[-phi,0,-1]],float)
Rc=math.sqrt(1+phi*phi); V=dots/Rc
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
    pts=[]; fid=[]; Ii=[]; Jj=[]
    for fi,f in enumerate(faces):
        a,b,c=V[f[0]],V[f[1]],V[f[2]]
        ab=[slerp(a,b,i/n) for i in range(n+1)]; bc=[slerp(b,c,i/n) for i in range(n+1)]; ca=[slerp(c,a,i/n) for i in range(n+1)]
        for i in range(n+1):
            for j in range(i+1):
                s1=slerp(ab[i],ca[n-i],0 if i==0 else j/i); s2=slerp(ca[n-j],bc[j],0 if n-j==0 else (i-j)/(n-j)); s3=slerp(bc[n-i+j],ab[i-j],0 if n-i+j==0 else (n-i)/(n-i+j))
                pts.append(normalize(s1+s2+s3)); fid.append(fi); Ii.append(i); Jj.append(j)
    seen={}; keep=[]
    for k,p in enumerate(pts):
        key=tuple(np.round(p,10))
        if key not in seen: seen[key]=k; keep.append(k)
    P=np.array([pts[k] for k in keep])
    return P, np.array(fid)[keep], np.array(Ii)[keep], np.array(Jj)[keep]
def sph_circumradius(a,b,c):
    aa,bb,cc=angle(a,b),angle(b,c),angle(c,a); s=(aa+bb+cc)/2
    val=math.sin(s-aa)*math.sin(s-bb)*math.sin(s-cc)/math.sin(s)
    return 0.0 if val<=0 else 2*math.atan(math.sqrt(val))
def sph_circumcenter(a,b,c):
    n1=np.cross(a-b,a-c); nn=np.linalg.norm(n1)
    if nn<1e-12: return normalize(a+b+c)
    p=n1/nn
    return p if np.dot(p,a+b+c)>=0 else -p
def rho(P):
    h=ConvexHull(P); mx=0
    for t in h.simplices:
        r=sph_circumradius(P[t[0]],P[t[1]],P[t[2]]); mx=max(mx,r)
    return math.degrees(mx)

def opt_laplacian(P, iters=60, alpha=0.3):
    P=P.copy()
    for _ in range(iters):
        h=ConvexHull(P)
        N=len(P); acc=np.zeros((N,3)); cnt=np.zeros(N)
        for t in h.simplices:
            for e in t:
                for o in t:
                    if e!=o: acc[e]+=P[o]; cnt[e]+=1
        for k in range(N):
            if cnt[k]>0: P[k]=normalize((1-alpha)*P[k]+alpha*acc[k]/cnt[k])
    return P

def opt_lloyd_cc(P, iters=80):
    P=P.copy()
    for _ in range(iters):
        h=ConvexHull(P); N=len(P); acc=np.zeros((N,3)); cnt=np.zeros(N)
        for t in h.simplices:
            cc=sph_circumcenter(P[t[0]],P[t[1]],P[t[2]])
            for e in t: acc[e]+=cc; cnt[e]+=1
        for k in range(N):
            if cnt[k]>0: P[k]=normalize(acc[k])
    return P

def opt_maxdescent(P, face_idx,I,J, iters=40, beta=0.04):
    P=P.copy()
    for _ in range(iters):
        h=ConvexHull(P)
        # 找全局最差三角形
        worst=None; wr=0
        for t in h.simplices:
            r=sph_circumradius(P[t[0]],P[t[1]],P[t[2]])
            if r>wr: wr=r; worst=t
        cc=sph_circumcenter(P[worst[0]],P[worst[1]],P[worst[2]])
        # 取这三个顶点的 (face,i,j) 模式，按20面对称复制移动
        targets=set()
        for e in worst: targets.add((int(face_idx[e]),int(I[e]),int(J[e])))
        # 对每对 (face,i,j)，移动所有相同 (i,j) 的点
        for (fi,ii,jj) in targets:
            sel=(face_idx==fi)&(I==ii)&(J==jj)
            for k in np.where(sel)[0]:
                P[k]=slerp(P[k], cc, beta)
    return P

def sym_check(P, face_idx):
    # 20 面各自 ρ_max 极差
    rs=[]
    for fi in range(20):
        rs.append(rho(P[face_idx==fi]))
    return max(rs)-min(rs)

if __name__=='__main__':
    n=27; P0,fi,I,J=gen_meta(n)
    print(f"基线 ρ_max = {rho(P0):.6f}°")
    t0=time.time()
    Plap=opt_laplacian(P0,60,0.3); print(f"[拉普拉斯 α=0.3 ×60] ρ_max={rho(Plap):.6f}°  对称极差={sym_check(Plap,fi):.2e}  用时{time.time()-t0:.1f}s")
    t0=time.time()
    Plloy=opt_lloyd_cc(P0,80); print(f"[Lloyd圆心平均 ×80] ρ_max={rho(Plloy):.6f}°  对称极差={sym_check(Plloy,fi):.2e}  用时{time.time()-t0:.1f}s")
    t0=time.time()
    Pmd=opt_maxdescent(P0,fi,I,J,40,0.04); print(f"[对称最坏内推 β=0.04 ×40] ρ_max={rho(Pmd):.6f}°  对称极差={sym_check(Pmd,fi):.2e}  用时{time.time()-t0:.1f}s")

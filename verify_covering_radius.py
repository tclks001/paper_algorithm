"""
独立验证脚本：用凸包求球面 Delaunay 最大外接圆，覆盖两类小三角。
复刻 all_face.py 的真实点生成（normalize(s1+s2+s3)），按 icosa_spherical_radius_check.py
的球面外接圆公式计算，逐字核对 Kimi 提出的 n=27/28 真值。
"""
import numpy as np
import math
from scipy.spatial import ConvexHull, cKDTree

phi = (1 + 5**0.5) / 2
dots = np.array([[0,1,phi],[0,1,-phi],[0,-1,phi],[0,-1,-phi],
                 [1,phi,0],[1,-phi,0],[-1,phi,0],[-1,-phi,0],
                 [phi,0,1],[-phi,0,1],[phi,0,-1],[-phi,0,-1]], dtype=float)
Rc = math.sqrt(1 + phi*phi)
V = dots / Rc
faces = [[0,4,8],[1,4,10],[2,5,8],[3,5,10],
         [0,6,9],[1,6,11],[2,7,9],[3,7,11],
         [0,2,8],[0,2,9],[1,3,10],[1,3,11],
         [4,6,0],[4,6,1],[5,7,2],[5,7,3],
         [8,10,4],[8,10,5],[9,11,6],[9,11,7]]

def normalize(v): return v / np.linalg.norm(v)
def angle(a, b): return float(np.arccos(np.clip(np.dot(a,b), -1.0, 1.0)))
def slerp(a, b, t):
    a, b = normalize(a), normalize(b); th = angle(a, b)
    if th < 1e-12: return a
    s = math.sin(th)
    return normalize(math.sin((1-t)*th)/s*a + math.sin(t*th)/s*b)

def gen_points(n):
    """复刻 all_face.py 的真实生成：每个面 (i,j) 点 = normalize(s1+s2+s3)"""
    pts = []
    for f in faces:
        a, b, c = V[f[0]], V[f[1]], V[f[2]]
        ab = [slerp(a,b,i/n) for i in range(n+1)]
        bc = [slerp(b,c,i/n) for i in range(n+1)]
        ca = [slerp(c,a,i/n) for i in range(n+1)]
        for i in range(0, n+1):
            for j in range(0, i+1):
                s1 = slerp(ab[i], ca[n-i], 0 if i==0 else j/i)
                s2 = slerp(ca[n-j], bc[j], 0 if n-j==0 else (i-j)/(n-j))
                s3 = slerp(bc[n-i+j], ab[i-j], 0 if n-i+j==0 else (n-i)/(n-i+j))
                pts.append(normalize(s1+s2+s3))
    # 去重（高精度，避免误并）
    seen = {}
    for p in pts:
        key = tuple(np.round(p, 9))
        seen.setdefault(key, p)
    return np.array(list(seen.values()))

def sph_circumradius(a, b, c):
    aa, bb, cc = angle(a,b), angle(b,c), angle(c,a)
    s = (aa+bb+cc)/2.0
    val = math.sin(s-aa)*math.sin(s-bb)*math.sin(s-cc)/math.sin(s)
    if val <= 0: return 0.0
    return 2.0*math.atan(math.sqrt(val))

def fejes_lower_bound(M):
    omega = M*math.pi/(6*M - 12)
    rho = math.acos((1.0/math.sqrt(3.0))*math.cos(omega)/math.sin(omega))  # cot = cos/sin
    return math.degrees(rho)

def analyze(n):
    M = 10*n*n + 2
    P = gen_points(n)
    print(f"\n=== n={n}  M={M}  生成去重后点数={len(P)} ===")
    hull = ConvexHull(P)                     # 球面点集的凸包面 = 球面 Delaunay 三角形
    facets = hull.simplices
    maxr = 0.0; maxf = None
    for tri in facets:
        r = sph_circumradius(P[tri[0]], P[tri[1]], P[tri[2]])
        if r > maxr:
            maxr = r; maxf = tri
    deg = math.degrees(maxr)
    lb = fejes_lower_bound(M)
    # mesh ratio γ = 覆盖半径 / 最小点对距离 (都用角量)
    tree = cKDTree(P)
    dd, _ = tree.query(P, k=2)          # 第 2 近 = 最近邻
    delta = float(np.radians(dd[:,1].min()))
    gamma = maxr / delta if delta > 0 else float('nan')
    print(f"凸包面数(=Delaunay三角形数)={len(facets)}")
    print(f"真实球面覆盖半径 ρ_max = {deg:.8f}°")
    print(f"Fejes Tóth 下界        = {lb:.8f}°")
    print(f"ρ_max - 下界(实际 optimality gap) = {deg-lb:.8f}°  ({(deg-lb)/lb*100:.4f}%)")
    print(f"最小点对角距 δ_min = {math.degrees(delta):.8f}°")
    print(f"实测 mesh ratio γ = ρ_max / δ_min = {gamma:.6f}  (Hardin[31] 径向投影构造报道 ≈0.86)")
    print(f"是否满足 ρ_max ≤ 1.5° ?  {'YES' if deg<=1.5 else 'NO'}")
    return deg, lb

if __name__ == '__main__':
    for n in (26,27,28,29):
        analyze(n)

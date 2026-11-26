"""
验证脚本：正二十面体细分球面扇区划分的几何量与覆盖半径
============================================================
用途：独立复现并核验吴明扬论文第三章涉及的若干关键数值
  - 正二十面体相邻顶点中心角 = arccos(1/sqrt5)        (~63.4349°)
  - 外接球半径/内切球半径比 R/r                      (~1.2584)
  - 第一版(lerp 弦式/平面投影)每N单位最大覆盖半径    (~46.0882°/N)
  - 第二版(slerp 测地线)每N单位最大覆盖半径           (~40.3530°/N)
  - 扇区总数计数 M(N)=12+30(N-1)+20(N-1)(N-2)/2
  - 球覆盖下界 (Fejes Toth / Kershner, 六角最优密度 2pi/sqrt27)

方法：
  忠实复现 angle_div.py(lerp) 与 distance_div.py(slerp) 的取点逻辑，
  在单个面上统计所有小三角形的“角半径”(Heron 公式)，取最大值作为
  该细分下的球面覆盖半径（三角网格覆盖半径在三角面心取到，由对称性
  单面最大值即全球面最大值）。
输出：各 N 下的覆盖半径(度) 与 每N单位常数 = 覆盖半径×N，
      并与用户给定值比对；给出球覆盖理论下界。
"""
import numpy as np
import math

# --------------------------- 正二十面体常数 ---------------------------
phi = (1 + math.sqrt(5)) / 2
V_raw = [(0,1,phi),(0,1,-phi),(0,-1,phi),(0,-1,-phi),
         (1,phi,0),(1,-phi,0),(-1,phi,0),(-1,-phi,0),
         (phi,0,1),(phi,0,-1),(-phi,0,1),(-phi,0,-1)]
R_circ = math.sqrt(1 + phi*phi)              # 外接球半径(原始坐标)
V = [np.array(v, dtype=float)/R_circ for v in V_raw]   # 单位外接球

faces = [[0,4,8],[1,4,10],[2,5,8],[3,5,10],
         [0,6,9],[1,6,11],[2,7,9],[3,7,11],
         [0,2,8],[0,2,9],[1,3,10],[1,3,11],
         [4,6,0],[4,6,1],[5,7,2],[5,7,3],
         [8,10,4],[8,10,5],[9,11,6],[9,11,7]]

def normalize(v):
    return v / np.linalg.norm(v)

def angle(a, b):
    return float(math.acos(np.clip(np.dot(a, b), -1.0, 1.0)))   # 弧度

def slerp(a, b, t):
    a, b = normalize(a), normalize(b)
    th = angle(a, b)
    if th < 1e-8:
        return a
    s = math.sin(th)
    return normalize((math.sin((1-t)*th)/s)*a + (math.sin(t*th)/s)*b)

def lerp(a, b, t):
    return normalize((1.0-t)*np.array(a) + t*np.array(b))

# --------------------------- 1. 正二十面体精确几何 ---------------------------
adj = angle(V[0], V[2])                      # 相邻顶点(0,2)中心角
exact_adj = math.acos(1/math.sqrt(5))
# 内切球半径：取一个真实面(已验证等边的 [0,2,8]) 的面心向量，
# 顶点已单位化(外接球半径=1)，其和向量模长即内切球半径 r
fa, fb, fc = V[0], V[2], V[8]
# 校验确为等边三角形
e1, e2, e3 = angle(fa,fb), angle(fb,fc), angle(fc,fa)
assert abs(e1-e2)<1e-9 and abs(e2-e3)<1e-9, "所选非等边三角形，索引有误"
fc0 = fa + fb + fc
r_in = float(np.linalg.norm(fc0)) / 3.0   # 三个单位向量沿面法线分量之和 = 3r
R_over_r = 1.0 / r_in
exact_Rr = math.sqrt(3*(2+phi)) / (phi*phi)

print("="*70)
print("【1】正二十面体精确几何")
print(f"  相邻顶点中心角       = {math.degrees(adj):.6f}°  (arccos(1/√5)={math.degrees(exact_adj):.6f}°)")
print(f"  R/r 比值             = {R_over_r:.8f}  (解析值={exact_Rr:.8f})")
print(f"  面边长(中心角)       = {math.degrees(adj):.6f}°   -> 每N单位边长={math.degrees(adj):.6f}/N")
assert abs(adj-exact_adj) < 1e-9
assert abs(R_over_r-exact_Rr) < 1e-9
print("  >> 几何量与解析值一致 ✓")

# --------------------------- 2. 取点(lerp / slerp) ---------------------------
def build_one_face(a, b, c, n, method):
    """复现 spherical_face_sample 的取点；返回该面所有小三角形的角半径(弧度)列表。"""
    if method == 'lerp':
        samp = lerp
    else:
        samp = slerp
    ab = [samp(a, b, i/n) for i in range(n+1)]
    bc = [samp(b, c, i/n) for i in range(n+1)]
    ca = [samp(c, a, i/n) for i in range(n+1)]
    pts = {}
    for i in range(n+1):
        for j in range(i+1):
            s1 = samp(ab[i], ca[n-i], 0.0 if i==0 else j/i)
            s2 = samp(ca[n-j], bc[j], 0.0 if n-j==0 else (i-j)/(n-j))
            s3 = samp(bc[n-i+j], ab[i-j], 0.0 if n-i+j==0 else (n-i)/(n-i+j))
            pts[(i,j)] = normalize(s1 + s2 + s3)
    radii = []
    for i in range(n):
        for j in range(i+1):
            p1, p2, p3 = pts[(i,j)], pts[(i+1,j)], pts[(i+1,j+1)]
            aa = angle(p1, p2); bb = angle(p2, p3); cc = angle(p3, p1)
            s = (aa+bb+cc)/2.0
            area = math.sqrt(max(s*(s-aa)*(s-bb)*(s-cc), 0.0))   # 平面Heron(小角近似)
            rcirc = (aa*bb*cc)/(4.0*area) if area>0 else 0.0
            radii.append(rcirc)
    return max(radii)   # 单面最大小三角形角半径 = 覆盖半径(由对称性即全局)

def M_count(N):
    return 12 + 30*(N-1) + 20*(N-1)*(N-2)//2

print("\n" + "="*70)
print("【2】覆盖半径复现 (单面最大小三角形角半径)")
target = math.radians(1.5)   # 1.5° 半角 = 目标覆盖半径
for method, claim in [('lerp', 46.0882), ('slerp', 40.3530)]:
    print(f"\n--- 方法={method} (用户声称每N单位常数≈{claim}°/N) ---")
    print(f"  {'N':>4} {'覆盖半径(°)':>12} {'每N常数(°)':>12} {'M':>8}")
    best = None
    for N in range(10, 61):
        cr = build_one_face(V[faces[0][0]], V[faces[0][1]], V[faces[0][2]], N, method)
        cr_deg = math.degrees(cr)
        const = cr_deg * N
        if best is None or abs(cr - target) < abs(best[1]-target):
            best = (N, cr, cr_deg, const, M_count(N))
        if N in (27, 31) or (20 <= N <= 35 and N % 5 == 0):
            print(f"  {N:>4} {cr_deg:>12.4f} {const:>12.4f} {M_count(N):>8}")
    N, cr, crd, const, M = best
    print(f"  >> 使覆盖半径≈1.5° 的最接近 N = {N} (覆盖半径={crd:.4f}°, 每N常数={const:.4f}°, M={M})")
    print(f"  >> 与用户声称值 {claim} 偏差 = {const-claim:+.4f}°  ({'在容差内' if abs(const-claim)<1.0 else '需复核!'})")

# --------------------------- 3. 球覆盖理论下界 ---------------------------
print("\n" + "="*70)
print("【3】球面覆盖理论下界 (Fejes Toth/Kershner, 六角最优覆盖密度 δ=2π/√27)")
delta_hex = 2*math.pi/math.sqrt(27)   # ≈1.2092
print(f"  六角(蜂窝)平面最优覆盖密度 δ = {delta_hex:.6f}")
for M in (7292, 9612):
    # 理想覆盖半径：M·πρ²/δ ≥ 4π  -> 1-cosρ ≥ 2δ/M
    cos_rho = 1 - 2*delta_hex/M
    rho = math.degrees(math.acos(max(cos_rho,-1)))
    print(f"  M={M}: 理想覆盖半径下界 ρ* ≈ {rho:.4f}°  (实际构造覆盖半径约 {1.5 if M==7292 else 1.487:.3f}°)")
    print(f"        距理论最优仅需再降 {(1.5-rho)/1.5*100 if M==7292 else (1.487-rho)/1.487*100:.2f}%")

print("\n[完成] 关键结论：63.4349° 与 1.2584 均为精确值；")
print("        40.3530/N 与 46.0882/N 为 slerp/lerp 构造的实测每N覆盖半径常数，")
print("        需由上面‘每N常数’一列与用户声称值比对确认。")

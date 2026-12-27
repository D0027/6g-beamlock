"""Channel simulator and beam methods, taken from the Kaggle notebook (channel maths ported to NumPy). Author: Deepak"""
import math
import numpy as np

CFG = {'FC': 28000000000.0, 'BW': 400000000.0, 'N_ANT': 32, 'N_BEAM': 64, 'N_PROBE': 8, 'N_SUB': 16, 'P_TX': 30.0, 'G_UE': 5.0, 'NF': 7.0, 'H_BS': 8.0, 'H_UE': 1.5, 'DT': 0.1, 'STEPS': 40, 'HIST': 8, 'AHEAD': 5, 'GPS_STD': 2.0, 'MEAS_STD': 1.0, 'N_VEH': 6, 'VEH_LOSS': 15.0, 'T_BEAM_MS': 0.125, 'T_FRAME_MS': 20.0, 'N_TRAIN': 9000, 'N_VAL': 800, 'N_TEST': 1500, 'N_NEW': 2000, 'EPOCHS': 25, 'BATCH': 512}
C = 3e8; LAM = C/CFG["FC"]
NOISE_DBM = -174 + 10*math.log10(CFG["BW"]) + CFG["NF"]
H, A_, NB = CFG["HIST"], CFG["AHEAD"], CFG["N_BEAM"]

SITES = {
 "A": dict(buildings=[(-70,24,-40,31), (-24,23,-6,30), (10,24,26,31), (44,23,68,30), (-78,48,-36,58), (-24,49,20,58), (34,47,78,58)],
           lanes_y=[10, 16, 37, 42], cross_x=[-32, 2, 34], veh_y=[13, 19, 35]),
 "B": dict(buildings=[(-62,22,-44,32), (-30,26,-14,33), (-2,21,12,27), (30,25,58,32), (-70,47,-20,57), (-6,46,40,58), (54,49,76,58)],
           lanes_y=[10, 16, 37, 42], cross_x=[-38, 20, 62], veh_y=[13, 19, 35])}

def scatterers(site):
    rng = np.random.default_rng(7 if site == "A" else 8)
    pts = []
    while len(pts) < 24:
        p = np.array([rng.uniform(-75, 75), rng.uniform(5, 60)])
        if not any(x0-1 < p[0] < x1+1 and y0-1 < p[1] < y1+1 for x0, y0, x1, y1 in SITES[site]["buildings"]):
            pts.append(p)
    return np.array(pts), rng.uniform(12, 24, len(pts)), rng.uniform(0, 2*np.pi, len(pts))

def seg_hits(a, b, boxes):
    """Does segment a->b cross each axis-aligned box? a,b: (...,2); boxes broadcastable (...,V,4)."""
    a, b = a[..., None, :], b[..., None, :]
    d = b - a; d = np.where(np.abs(d) < 1e-9, 1e-9, d)
    t1 = (boxes[..., :2] - a)/d; t2 = (boxes[..., 2:] - a)/d
    lo = np.minimum(t1, t2).max(-1); hi = np.maximum(t1, t2).min(-1)
    return (hi >= np.maximum(lo, 0)) & (lo <= 1)

def vehicle_hits(a, b, veh, f0, f1):
    """Like seg_hits for vehicles (x0,y0,x1,y1,height), but the ray must pass BELOW the vehicle roof.
    The ray drops from H_BS to H_UE; this leg covers fractions f0..f1 of that drop."""
    a, b = a[..., None, :], b[..., None, :]
    d = b - a; d = np.where(np.abs(d) < 1e-9, 1e-9, d)
    t1 = (veh[..., :2] - a)/d; t2 = (veh[..., 2:4] - a)/d
    lo = np.minimum(t1, t2).max(-1); hi = np.maximum(t1, t2).min(-1)
    cross = (hi >= np.maximum(lo, 0)) & (lo <= 1)
    lowest = f0[..., None] + (f1 - f0)[..., None]*np.clip(hi, 0, 1)
    return cross & (CFG["H_BS"] - (CFG["H_BS"] - CFG["H_UE"])*lowest < veh[..., 4])

def trajectories(site, n, rng):
    s = SITES[site]; T, dt = CFG["STEPS"], CFG["DT"]
    out = np.zeros((n, T, 2))
    for i in range(n):
        v = rng.uniform(1, 15); travel = v*dt*np.arange(T); L = travel[-1]
        y = rng.choice(s["lanes_y"]) + rng.uniform(-1, 1); sgn = rng.choice([-1, 1])
        if rng.random() < 0.35:                      # L-turn from a cross street into a lane
            x = rng.choice(s["cross_x"]) + rng.uniform(-1, 1)
            ys = rng.uniform(4, 44); to = y - ys; first = abs(to); up = np.sign(to)
            a = np.minimum(travel, first); b = np.maximum(travel-first, 0)
            out[i] = np.stack([x + sgn*b, ys + up*a], 1)
        else:
            x0 = rng.uniform(-70, 70 - L); xs = x0 + travel
            if sgn < 0: xs = xs[::-1]
            out[i] = np.stack([xs, np.full(T, y)], 1)
    return out

def vehicles(site, n, rng):
    ys = np.array(SITES[site]["veh_y"]); V, T = CFG["N_VEH"], CFG["STEPS"]
    lane = rng.integers(0, len(ys), (n, V))
    x = rng.uniform(-80, 80, (n, 1, V)); speed = rng.uniform(5, 14, (n, 1, V)) * np.where(lane[:, None] % 2 == 0, 1, -1)
    x = (x + speed*CFG["DT"]*np.arange(T)[None, :, None] + 80) % 160 - 80
    y = np.broadcast_to(ys[lane][:, None], x.shape)
    big = rng.random((n, 1, V)) < 0.35                               # trucks / buses
    length = np.broadcast_to(np.where(big, 10.0, 4.8), x.shape); height = np.broadcast_to(np.where(big, 3.8, 1.8), x.shape)
    return np.stack([x-length/2, y-1.1, x+length/2, y+1.1, height], -1)

BS = np.array([0.0, 0.0])

def paths(site, pos, veh):
    """pos (P,2), veh (P,V,5) -> amplitude(dB loss), length, departure sin(angle), phase; each (P,L)."""
    s = SITES[site]; B = np.array(s["buildings"], float); Bs = B + np.array([.05, .05, -.05, -.05]); P = len(pos)
    fspl1 = 20*math.log10(4*math.pi/LAM); dh = CFG["H_BS"] - CFG["H_UE"]
    loss, length, sinv, phase, los_blocked = [], [], [], [], None
    def add(via, legs_blocked, d2d, extra, ph):
        d = np.sqrt(d2d**2 + dh**2)
        first = via
        zero, one = np.zeros(P), np.ones(P)
        if first is pos:
            vhit = vehicle_hits(np.broadcast_to(BS, pos.shape), pos, veh, zero, one)
        else:
            l1 = np.linalg.norm(first-BS, axis=1); mid = l1/(l1 + np.linalg.norm(pos-first, axis=1) + 1e-9)
            vhit = vehicle_hits(np.broadcast_to(BS, pos.shape), first, veh, zero, mid) | vehicle_hits(first, pos, veh, mid, one)
        l = fspl1 + 20*np.log10(d) + extra + CFG["VEH_LOSS"]*vhit.sum(-1)
        loss.append(np.where(legs_blocked, 400.0, l)); length.append(d)
        sinv.append((first[:, 0]-BS[0])/np.maximum(np.linalg.norm(first-BS, axis=1), 1e-6)); phase.append(np.full(P, ph))
        return vhit.any(-1)
    bs = np.broadcast_to(BS, pos.shape)
    wall_blk = seg_hits(bs, pos, Bs).any(-1)
    vb = add(pos, wall_blk, np.linalg.norm(pos-BS, axis=1), 0.0, 0.0)
    los_blocked = wall_blk | vb
    for x0, y0, x1, y1 in B:                                    # first-order wall reflections
        for axis, c, lo, hi, sign in [(1, y0, x0, x1, -1), (1, y1, x0, x1, 1), (0, x0, y0, y1, -1), (0, x1, y0, y1, 1)]:
            if sign*(BS[axis]-c) <= 0: continue                 # wall does not face the BS
            img = BS.copy(); img[axis] = 2*c - BS[axis]
            den = pos[:, axis] - img[axis]; t = (c - img[axis])/np.where(np.abs(den) < 1e-9, 1e-9, den)
            q = img + t[:, None]*(pos - img); o = 1 - axis
            ok = (sign*(pos[:, axis]-c) > 0) & (q[:, o] >= lo) & (q[:, o] <= hi)
            if not ok.any(): continue
            q = q.copy(); q[:, axis] = c + sign*0.01
            blk = ~ok | seg_hits(bs, q, Bs).any(-1) | seg_hits(q, pos, Bs).any(-1)
            add(q, blk, np.linalg.norm(pos-img, axis=1), 9.0, np.pi)
    pts, sl, sph = scatterers(site)
    for p, extra, ph in zip(pts, sl, sph):                      # weak point scatterers
        q = np.broadcast_to(p, pos.shape)
        blk = seg_hits(bs, q, Bs).any(-1) | seg_hits(q, pos, Bs).any(-1)
        add(q, blk, np.linalg.norm(p-BS) + np.linalg.norm(pos-p, axis=1), extra, ph)
    f = lambda a: np.stack(a, 1).astype(np.float32)
    return f(loss), f(length), f(sinv), f(phase), los_blocked

def codebooks():
    n = np.arange(CFG["N_ANT"])
    nb = np.linspace(-1, 1, CFG["N_BEAM"], endpoint=False) + 1/CFG["N_BEAM"]
    W = np.exp(1j*np.pi*n[None, :]*nb[:, None])/math.sqrt(len(n))
    sub = CFG["N_ANT"]//4                                          # wide beams use 8 elements
    pb = np.linspace(-1, 1, CFG["N_PROBE"], endpoint=False) + 1/CFG["N_PROBE"]
    Wp = np.zeros((len(pb), len(n)), complex); Wp[:, :sub] = np.exp(1j*np.pi*n[None, :sub]*pb[:, None])/math.sqrt(sub)
    return np.concatenate([W, Wp]).astype(np.complex64), nb

WALL, BEAM_SIN = codebooks()

def beam_power(loss, length, sinv, phase):
    """Received power (dBm) on 64 narrow + 8 wide beams."""
    n = np.arange(CFG["N_ANT"])
    G = np.exp(1j*np.pi*sinv[..., None]*n).astype(np.complex64) @ WALL.conj().T
    f = np.linspace(-CFG["BW"]/2, CFG["BW"]/2, CFG["N_SUB"])
    amp = 10**((CFG["P_TX"] + CFG["G_UE"] - loss)/20)
    car = np.mod(length.astype(np.float64)/LAM, 1.0)*2*np.pi
    ang = phase[..., None] - car[..., None] - 2*np.pi*f*(length[..., None]/C)
    coef = (amp[..., None]*np.exp(1j*ang)).astype(np.complex64)
    Hc = G.transpose(0, 2, 1) @ coef
    return 10*np.log10((np.abs(Hc)**2).mean(-1) + 1e-20)

def simulate(site, n, seed, chunk=4096):
    rng = np.random.default_rng(seed)
    pos = trajectories(site, n, rng); veh = vehicles(site, n, rng)
    fp, fv = pos.reshape(-1, 2), veh.reshape(-1, CFG["N_VEH"], 5)
    P, blk = [], []
    for i in range(0, len(fp), chunk):
        *pt, b = paths(site, fp[i:i+chunk], fv[i:i+chunk]); P.append(beam_power(*pt)); blk.append(b)
    P = np.concatenate(P).reshape(n, CFG["STEPS"], -1).astype(np.float32)
    lin = 10**(P/10)
    noise = 10**(NOISE_DBM/10)
    def measure(x):   # what a receiver actually reports: signal+noise floor, with estimation error
        return (10*np.log10(x + noise) + rng.normal(0, CFG["MEAS_STD"], x.shape)).astype(np.float32)
    nb = CFG["N_BEAM"]
    return dict(pos=pos.astype(np.float32), gps=(pos + rng.normal(0, CFG["GPS_STD"], pos.shape)).astype(np.float32),
                power=P[..., :nb], meas=measure(lin[..., :nb]), probe=measure(lin[..., nb:]),
                blocked=np.concatenate(blk).reshape(n, CFG["STEPS"]))

def windows(d):
    n, T = d["gps"].shape[:2]
    ends = np.arange(H-1, T-A_)
    idx = ends[:, None] + np.arange(-H+1, 1)
    gps = d["gps"][:, idx].reshape(-1, H, 2) / np.array([80, 60], np.float32)
    pr = d["probe"][:, idx].reshape(-1, H, CFG["N_PROBE"])
    level = pr.max(-1, keepdims=True)
    probe = np.concatenate([(pr-level)/20, (level-NOISE_DBM)/40], -1)
    tgt = d["power"][:, ends+A_].reshape(-1, CFG["N_BEAM"])
    return dict(x=np.concatenate([gps, probe], -1).astype(np.float32), power=tgt,
                meas_now=d["meas"][:, ends].reshape(-1, CFG["N_BEAM"]), meas_fut=d["meas"][:, ends+A_].reshape(-1, CFG["N_BEAM"]),
                probe_fut=d["probe"][:, ends+A_].reshape(-1, CFG["N_PROBE"]),
                gps=d["gps"][:, idx].reshape(-1, H, 2), blocked=d["blocked"][:, ends+A_].reshape(-1))

def geo_order(xy):
    s = xy[:, 0]/np.maximum(np.linalg.norm(xy, axis=1), 1e-6)
    return np.argsort(np.abs(BEAM_SIN[None] - s[:, None]), 1)

def extrapolate(gps):
    t = np.arange(H) - (H-1)/2
    slope = (gps*t[None, :, None]).sum(1)/(t**2).sum()
    return gps.mean(1) + slope*((H-1)/2 + A_)

def measure_pick(cands, W):
    """Among candidate beams (N,k) pick the one that measures strongest at transmission time."""
    m = np.take_along_axis(W["meas_fut"], cands, 1)
    return cands[np.arange(len(cands)), m.argmax(1)]

def hierarchical(W):
    wide = W["probe_fut"].argmax(1)                               # 8 wide measurements ...
    per = NB//CFG["N_PROBE"]
    kids = np.clip(wide[:, None]*per + np.arange(-2, per+2), 0, NB-1)   # ... then 12 narrow
    return measure_pick(kids, W), CFG["N_PROBE"] + per + 4

def evaluate(choice, n_meas, W, mask=None):
    p = W["power"]; mask = np.ones(len(p), bool) if mask is None else mask
    got = p[np.arange(len(p)), choice]; loss = p.max(1) - got
    overhead = min(n_meas*CFG["T_BEAM_MS"]/CFG["T_FRAME_MS"], 1.0)
    se = (1-overhead)*np.log2(1 + 10**((got-NOISE_DBM)/10))
    return dict(top1=float((loss[mask] <= 1e-4).mean()), within_3db=float((loss[mask] <= 3).mean()),
                snr_loss_mean_db=float(loss[mask].mean()), snr_loss_p95_db=float(np.percentile(loss[mask], 95)),
                measurements=n_meas, throughput=float(se[mask].mean()))

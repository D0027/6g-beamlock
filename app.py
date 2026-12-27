"""BEAMLOCK: 28 GHz beam prediction for moving users. Author: Deepak"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from beamlock import engine as E
from beamlock.scene import scene_html

ROOT = Path(__file__).parent
RES = json.loads((ROOT / "data" / "results.json").read_text())
AI, PINK, LIME = "#00e5ff", "#ff3ea5", "#c6ff3d"

st.set_page_config(page_title="BEAMLOCK | 6G beam prediction", page_icon="🛰️", layout="wide")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Unbounded:wght@500;900&family=Space+Grotesk:wght@400;600&display=swap');
.stApp{background:radial-gradient(900px 500px at 12% -5%,#3b1a7a66,transparent),radial-gradient(800px 500px at 95% 8%,#00708c55,transparent),#07060f;font-family:'Space Grotesk',sans-serif}
h2,h3{font-family:'Unbounded',sans-serif!important;font-size:1.15rem!important}
.logo{font:900 clamp(2.3rem,8vw,4.6rem)/1 'Unbounded',sans-serif;background:linear-gradient(90deg,#00e5ff,#b14cff,#ff3ea5,#00e5ff);background-size:300%;-webkit-background-clip:text;color:transparent;animation:flow 7s linear infinite}
@keyframes flow{to{background-position:300%}}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:14px 0}
.card{background:#ffffff0a;border:1px solid #ffffff1c;border-radius:18px;padding:14px 16px;backdrop-filter:blur(10px);animation:up .7s both;transition:.25s}
.card:hover{transform:translateY(-4px);border-color:#00e5ff;box-shadow:0 0 28px #00e5ff33}
.card b{display:block;font:900 1.8rem 'Unbounded',sans-serif;color:#c6ff3d}.card span{color:#a7a2d8;font-size:.85rem}
@keyframes up{from{opacity:0;transform:translateY(16px)}}
[data-baseweb="tab-list"]{gap:6px;flex-wrap:wrap}button[data-baseweb="tab"]{background:#ffffff0c;border-radius:30px;padding:4px 16px}
@media(prefers-reduced-motion:reduce){.logo,.card{animation:none}}
</style>""", unsafe_allow_html=True)


def cards(items):
    st.markdown('<div class="cards">' + "".join(f'<div class="card"><b>{v}</b><span>{k}</span></div>' for v, k in items) + "</div>",
                unsafe_allow_html=True)


def show(fig, h=420):
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=h,
                      margin=dict(l=0, r=0, t=30, b=0), legend=dict(orientation="h", y=-.25))
    st.plotly_chart(fig, config={"displayModeBar": False}, theme=None)


@st.cache_resource
def model(kind):
    import onnxruntime as ort
    return ort.InferenceSession(str(ROOT / "models" / f"{kind}.onnx"), providers=["CPUExecutionProvider"])


@st.cache_data(max_entries=20, show_spinner="Tracking users…")
def tour(seed, gps_std, traffic, users=6):
    rng = np.random.default_rng(seed)
    pos, veh = E.trajectories("A", users, rng), E.vehicles("A", users, rng)
    veh[:, :, traffic:, 4] = 0
    T = E.CFG["STEPS"]
    *p, blk = E.paths("A", pos.reshape(-1, 2), veh.reshape(-1, veh.shape[2], 5))
    power = E.beam_power(*p).reshape(users, T, -1)
    noise = 10 ** (E.NOISE_DBM / 10)
    meas = lambda x: (10 * np.log10(10 ** (x / 10) + noise) + rng.normal(0, 1, x.shape)).astype(np.float32)
    d = dict(pos=pos, gps=(pos + rng.normal(0, gps_std, pos.shape)).astype(np.float32), power=power[..., :64],
             meas=meas(power[..., :64]), probe=meas(power[..., 64:]), blocked=blk.reshape(users, T))
    W = E.windows(d)
    order = np.argsort(-model("gru_fusion").run(None, {"x": W["x"]})[0], 1)[:, :3]
    ai = E.measure_pick(order, W)
    geo = E.geo_order(W["gps"][:, -1])[:, 0]
    best = W["power"].argmax(1)
    n = np.arange(len(ai))
    la, lg = W["power"].max(1) - W["power"][n, ai], W["power"].max(1) - W["power"][n, geo]
    per = len(ai) // users
    frames = []
    for i in range(len(ai)):
        u, step = i // per, E.H - 1 + i % per + E.A_
        frames.append(dict(run=u, u=pos[u, step].round(2).tolist(), g=W["gps"][i, -1].round(2).tolist(),
                           v=veh[u, step].round(2).tolist(), blk=int(W["blocked"][i]), p=W["power"][i].round(1).tolist(),
                           ai=float(E.BEAM_SIN[ai[i]]), geo=float(E.BEAM_SIN[geo[i]]), best=float(E.BEAM_SIN[best[i]]),
                           ib=int(ai[i]), ig=int(geo[i]), it=int(best[i]), la=float(la[i]), lg=float(lg[i])))
    score = [round(100 * float((x <= 3).mean()), 1) for x in (la, lg)]
    return dict(f=frames, b=E.SITES["A"]["buildings"], s=score)


res = {t["method"]: t for t in RES["test"]}
st.markdown('<div class="logo">BEAMLOCK</div>Predicting the best 28 GHz beam <b>0.5 s ahead</b> for moving users · by <b>Deepak</b>', unsafe_allow_html=True)
f3 = res["gru_fusion top-3"]
cards([(f"{100*f3['within_3db']:.1f}%", "AI fusion: within 3 dB of best beam"), (f"{f3['measurements']} / 64", "beams measured"),
       (f"{100*res['GPS geometry top-3']['within_3db']:.1f}%", "plain GPS pointing"), (f"{f3['snr_loss_p95_db']:.1f} dB", "95th-percentile SNR loss")])
live, arena, air, stress, truth = st.tabs(["Live lock", "Arena", "Airtime", "Stress test", "Truth"])

with live:
    a, b, c = st.columns(3)
    seed = a.number_input("Scenario seed", 100, 999999, 2027)
    gps = b.slider("GPS error (m)", 0.0, 8.0, 2.0, 0.5)
    traffic = c.slider("Vehicles", 0, 6, 6)
    st.iframe(scene_html(tour(int(seed), float(gps), int(traffic))), height=580)
    st.caption("Real model, fresh simulated users on the training street. Cyan: AI top-3 pick. Pink: GPS pointing. Dashed lime: true best. Playback is interpolated.")

with arena:
    df = pd.DataFrame(RES["test"])
    st.subheader("Accuracy against airtime")
    show(px.scatter(df, x="measurements", y="within_3db", color="method", size="throughput", log_x=True, size_max=24))
    st.dataframe(df, hide_index=True)

with air:
    st.subheader("Who wins depends on how expensive airtime is")
    d = pd.read_csv(ROOT / "data" / "airtime.csv")
    frame = st.select_slider("Frame length (ms)", sorted(d.frame_ms.unique()), 20)
    now = d[d.frame_ms == frame].sort_values("throughput")
    cards([(now.method.iloc[-1], f"highest throughput at {frame} ms")])
    show(px.bar(now, x="throughput", y="method", orientation="h", color="throughput", color_continuous_scale=["#3b1a7a", AI, LIME]))
    show(px.line(d, x="frame_ms", y="throughput", color="method", log_x=True, markers=True))

with stress:
    st.subheader("Worse GPS (no retraining)")
    d = pd.read_csv(ROOT / "data" / "gps_robustness.csv")
    show(px.line(d, x="gps_std_m", y="within_3db", color="method", markers=True))
    st.subheader("A new street")
    t = pd.read_csv(ROOT / "data" / "transfer.csv")
    show(px.bar(t[t.trajectories > 0], x="trajectories", y="within_3db", color="setting", barmode="group",
                color_discrete_sequence=[AI, PINK]).update_xaxes(type="category"), 340)
    cards([(f"{100*t.within_3db.iloc[0]:.1f}%", "site-A model, untouched, on site B"),
           (f"{100*t.within_3db.iloc[-1]:.1f}%", "hierarchical sweep on site B (no training)")])
    st.subheader("Adaptive k: measure more only when unsure")
    st.dataframe(pd.read_csv(ROOT / "data" / "adaptive_k.csv")[["target", "measurements", "within_3db", "throughput"]], hide_index=True)

with truth:
    st.markdown("""### What this does not claim
- At the default 20 ms frame, **GPS-history GRU has the highest throughput** (10.13), not the fusion model (10.03). Fusion buys accuracy and robustness.
- The **hierarchical sweep is more accurate** (98.9% vs 96.3%) and needs no training.
- The models are **site-specific**: 59.8% on a new street until fine-tuned.
- 2D geometric simulator. Not ray tracing, no measured data.""")

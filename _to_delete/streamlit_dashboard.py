"""ECHO dashboard.

    streamlit run app/dashboard.py

Page 1: overview - KPI tiles, the 2x2 coordination / authenticity map, cluster table.
Page 2: cluster detail - verdict and reasons, activity raster, interaction graph,
        evidence posts, account table, engine signal bars.
"""
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "training"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from echo.config import load_config, resolve  # noqa: E402
from echo.io import load_table  # noqa: E402
from echo.pipeline import EchoPipeline  # noqa: E402
from echo.scoring.fusion import classify  # noqa: E402
from echo.synth import text as T  # noqa: E402
from echo.synth.generator import PRESETS, make_dataset  # noqa: E402

warnings.simplefilter("ignore")
st.set_page_config(page_title="ECHO - CIB vs grassroots", layout="wide")

COLORS = {"CIB - escalate": "#B91C1C", "Grassroots movement": "#15803D",
          "Organic activity": "#64748B", "Isolated fakes / spam": "#B45309",
          "Needs human review": "#1F2A44"}


@st.cache_resource(show_spinner="Loading ECHO engines ...")
def get_pipeline():
    cfg = load_config()
    models = resolve(cfg["paths"]["models"])
    if not (models / "authenticity.json").exists():
        import train_all
        train_all.run(quick=True)
    return EchoPipeline.load(models, cfg)


pipe = get_pipeline()
cfg = pipe.cfg

# ----------------------------------------------------------------------- sidebar
st.sidebar.title("ECHO")
st.sidebar.caption("Coordinated inauthentic behaviour vs genuine grassroots activity")
source = st.sidebar.radio("Data source", ["Synthetic scenario", "Upload CSV files", "Saved dataset folder"])
if source == "Synthetic scenario":
    presets = sorted(PRESETS)
    preset = st.sidebar.selectbox("Scenario preset", presets, index=presets.index("demo"))
    topic = st.sidebar.selectbox("Topic", list(T.TOPICS))
    seed = int(st.sidebar.number_input("Random seed", value=42, step=1))
elif source == "Upload CSV files":
    up_posts = st.sidebar.file_uploader("posts.csv (unified schema)", type="csv")
    up_acc = st.sidebar.file_uploader("accounts.csv (optional)", type="csv")
else:
    folder = st.sidebar.text_input("Folder with accounts / posts tables", "data/processed/bsky")

st.sidebar.markdown("**Decision thresholds**")
tc = st.sidebar.slider("Coordination threshold (tc)", 0.1, 0.9, float(cfg["decision"]["tc"]), 0.05)
ta = st.sidebar.slider("Authenticity threshold (ta)", 0.1, 0.9, float(cfg["decision"]["ta"]), 0.05)
band = st.sidebar.slider("Human-review band", 0.0, 0.2, float(cfg["decision"]["review_band"]), 0.01)
run = st.sidebar.button("Run analysis", type="primary")
st.sidebar.markdown("**Engines**")
for k, v in pipe.modes().items():
    st.sidebar.caption(f"{k}: {v}")


def load_inputs():
    if source == "Synthetic scenario":
        acc, posts, info = make_dataset(preset, seed=seed, topic=topic)
        return acc, posts, info["t0"], info["t1"]
    if source == "Upload CSV files":
        if up_posts is None:
            st.warning("Upload a posts.csv file first.")
            st.stop()
        posts = pd.read_csv(up_posts)
        acc = pd.read_csv(up_acc) if up_acc is not None else \
            pd.DataFrame({"account_id": posts.account_id.unique()})
        return acc, posts, None, None
    d = resolve(folder)
    posts = load_table(d / "posts")
    try:
        acc = load_table(d / "accounts")
    except FileNotFoundError:
        acc = pd.DataFrame({"account_id": posts.account_id.unique()})
    return acc, posts, None, None


if run or "report" not in st.session_state:
    with st.spinner("Running ECHO ..."):
        acc, posts, t0, t1 = load_inputs()
        st.session_state["report"] = pipe.run(posts, acc, t0, t1, log=lambda *a: None)
report = st.session_state["report"]

# ----------------------------------------------------------------------- overview
st.title("ECHO: coordinated inauthentic behaviour vs grassroots movements")
st.caption(f"{report.meta['n_posts']} posts from {report.meta.get('n_accounts', 0)} accounts analysed "
           f"in {report.meta.get('seconds', 0)} s")
if not report.clusters:
    st.info("No candidate clusters were found in this window.")
    st.stop()

rows = []
for c in report.clusters:
    rows.append({"cluster": c.cluster_id, "accounts": c.n_accounts, "posts": c.metrics.get("n_posts"),
                 "coordination": round(c.C, 3), "authenticity": round(c.A, 3),
                 "verdict": classify(c.C, c.A, tc, ta, band), "truth": c.truth or "",
                 "top signal": c.signals[0] if c.signals else ""})
df = pd.DataFrame(rows)

k = st.columns(5)
k[0].metric("Posts in window", report.meta["n_posts"])
k[1].metric("Clusters analysed", len(df))
k[2].metric("CIB flagged", int((df.verdict == "CIB - escalate").sum()))
k[3].metric("Grassroots", int((df.verdict == "Grassroots movement").sum()))
k[4].metric("Needs review", int((df.verdict == "Needs human review").sum()))

left, right = st.columns([3, 2])
with left:
    fig = px.scatter(df, x="coordination", y="authenticity", size="accounts", color="verdict",
                     color_discrete_map=COLORS, hover_name="cluster", hover_data=["accounts", "truth"],
                     range_x=[-0.03, 1.03], range_y=[-0.03, 1.03], size_max=45)
    quads = [(tc, 1.03, ta, 1.03, "#15803D", "GRASSROOTS"), (tc, 1.03, -0.03, ta, "#B91C1C", "CIB"),
             (-0.03, tc, ta, 1.03, "#64748B", "ORGANIC"), (-0.03, tc, -0.03, ta, "#B45309", "ISOLATED FAKES")]
    for x0, x1, y0, y1, col, lab in quads:
        fig.add_shape(type="rect", x0=x0, x1=x1, y0=y0, y1=y1, fillcolor=col, opacity=0.07,
                      line_width=0, layer="below")
        fig.add_annotation(x=(x0 + x1) / 2, y=y1 - 0.04, text=lab, showarrow=False,
                           font=dict(color=col, size=12))
    fig.add_vline(x=tc, line_dash="dot", line_color="#1F2A44")
    fig.add_hline(y=ta, line_dash="dot", line_color="#1F2A44")
    fig.update_layout(height=480, margin=dict(l=10, r=10, t=30, b=10), legend_title_text="",
                      xaxis_title="Coordination score C", yaxis_title="Authenticity score A")
    st.plotly_chart(fig)
with right:
    st.dataframe(df.drop(columns=["top signal"]), hide_index=True)

# ----------------------------------------------------------------------- cluster detail
st.divider()
labels = {r.cluster: f"{r.cluster} - {r.verdict} ({r.accounts} accounts)" for r in df.itertuples()}
cid = st.selectbox("Inspect a cluster", list(labels), format_func=lambda x: labels[x])
c = report.cluster(cid)
verdict = classify(c.C, c.A, tc, ta, band)
msg = f"**{verdict}**  -  coordination {c.C:.2f}, authenticity {c.A:.2f}" + \
      (f"  -  ground truth: {c.truth}" if c.truth else "")
{"CIB - escalate": st.error, "Grassroots movement": st.success,
 "Needs human review": st.warning}.get(verdict, st.info)(msg)
st.markdown("**Why ECHO thinks so**\n" + "\n".join(f"- {s}" for s in c.signals))

a, b = st.columns(2)
with a:
    p = c.posts.copy()
    p["minute"] = (p.ts - report.meta["t0"]) / 60
    first = p.groupby("account_id").ts.min().sort_values()
    p["account #"] = p.account_id.map({acc: i for i, acc in enumerate(first.index)})
    p["kind"] = np.where(p.repost_of.notna(), "repost", "post")
    p["text"] = p.text.str.slice(0, 80)
    fig = px.scatter(p, x="minute", y="account #", color="kind", hover_data=["account_id", "text"],
                     color_discrete_map={"post": "#1D4ED8", "repost": "#F59E0B"},
                     title="Activity: each dot is a post (vertical stripes = accounts acting together)")
    fig.update_traces(marker=dict(size=6))
    fig.update_layout(height=400, margin=dict(l=10, r=10, t=50, b=10), legend_title_text="")
    st.plotly_chart(fig)
with b:
    G = report.graph.subgraph([x for x in c.accounts if x in report.graph])
    if G.number_of_nodes():
        pos = nx.spring_layout(G, seed=1, weight="weight")
        ex, ey = [], []
        for u, v in G.edges():
            ex += [pos[u][0], pos[v][0], None]
            ey += [pos[u][1], pos[v][1], None]
        nodes = list(G.nodes())
        anom = c.account_table.anomaly.reindex(nodes).fillna(0).clip(0, 3).to_numpy()
        names = [f"{n}<br>{c.account_table.username.get(n, '')}<br>anomaly {x:.2f}"
                 for n, x in zip(nodes, anom)]
        fig = go.Figure([
            go.Scatter(x=ex, y=ey, mode="lines", line=dict(width=0.4, color="#CBD5E1"), hoverinfo="none"),
            go.Scatter(x=[pos[n][0] for n in nodes], y=[pos[n][1] for n in nodes], mode="markers",
                       marker=dict(size=10, color=anom, colorscale="RdYlGn_r", cmin=0, cmax=2,
                                   colorbar=dict(title="anomaly"), line=dict(width=0.5, color="white")),
                       text=names, hoverinfo="text")])
        fig.update_layout(title="Interaction graph (colour = account anomaly, >1 = flagged)",
                          showlegend=False, height=400, margin=dict(l=10, r=10, t=50, b=10),
                          xaxis=dict(visible=False), yaxis=dict(visible=False))
        st.plotly_chart(fig)

c3, c4 = st.columns(2)
with c3:
    m = c.metrics
    coord = pd.DataFrame({"signal": ["synchrony z", "content z", "network z"],
                          "value": [float(np.clip(m[x], -5, 30)) for x in ("z_sync", "z_content", "z_net")]})
    fig = px.bar(coord, x="value", y="signal", orientation="h", title="Coordination signals (z vs random groups, capped at 30)",
                 color_discrete_sequence=["#6D28D9"])
    fig.update_layout(height=230, margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig)
    auth = pd.DataFrame({"signal": ["anomalous accounts", "profile anomalous", "rhythm anomalous", "homogeneity"],
                         "value": [m["frac_anomalous"], m["frac_profile_anomalous"],
                                   m["frac_rhythm_anomalous"], m["homogeneity"]]})
    fig = px.bar(auth, x="value", y="signal", orientation="h", range_x=[0, 1],
                 title="Authenticity signals (share of accounts, 0-1)", color_discrete_sequence=["#B45309"])
    fig.update_layout(height=250, margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig)
with c4:
    st.markdown("**Evidence posts** " + ("(highest attention weight)" if pipe.content.mode == "neural"
                                        else "(most typical of the cluster)"))
    if c.evidence_posts:
        st.dataframe(pd.DataFrame(c.evidence_posts)[["account_id", "text", "weight"]], hide_index=True)
    st.markdown("**Accounts** (sorted by anomaly; >1 = flagged)")
    t = c.account_table.reset_index().sort_values("anomaly", ascending=False)
    t["created_at"] = t.created_at.dt.date
    for col in ("profile_anomaly", "rhythm_anomaly", "anomaly"):
        t[col] = t[col].round(2)
    st.dataframe(t, hide_index=True, height=260)

with st.expander("All metrics for this cluster"):
    st.json(c.to_dict()["metrics"])
with st.expander("How ECHO decides"):
    st.markdown(
        "- **Coordination C** comes from synchrony on a shared clock, message similarity, tightness and "
        "network links, each compared with random groups of accounts posting on the same topic in the "
        "same window, combined by a trained sigmoid neuron.\n"
        "- **Authenticity A** comes from the profile autoencoder and the LSTM rhythm autoencoder "
        "(share of anomalous accounts) plus group homogeneity (accounts created together, username "
        "templates, missing avatars).\n"
        "- High C with high A is a **grassroots movement**; high C with low A is **CIB** and goes to a "
        "reviewer. Clusters near a threshold go to **human review** instead of getting a verdict.")

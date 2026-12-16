import json, itertools
import numpy as np
import pandas as pd
import joblib
import streamlit as st
import plotly.express as px

st.set_page_config(page_title="Soil Deficiency Explorer", page_icon="🌱", layout="wide")


@st.cache_data
def load_data():
    return pd.read_csv("clean_data.csv"), json.load(open("meta.json"))


@st.cache_resource
def load_model():
    return joblib.load("model.joblib")



def pchart(target, fig):
    try:
        target.plotly_chart(fig, width="stretch")
    except TypeError:                      # older Streamlit
        target.plotly_chart(fig, use_container_width=True)


def table(d, **kw):
    try:
        st.dataframe(d, width="stretch", **kw)
    except TypeError:
        st.dataframe(d, use_container_width=True, **kw)


df, meta = load_data()
NUT = meta["nutrients"]
FLAGS = [f"{n}_low" for n in NUT]
HAS_DISTRICT = "District" in df.columns

st.sidebar.title("🌱 Soil Deficiency Explorer")
page = st.sidebar.radio("Go to", ["Overview", "Co-occurrence", "Clusters", "Predict deficiency"])
st.sidebar.caption(f"{meta['n_samples']:,} cleaned soil samples • Karnataka")


def subset_by_district(frame, key):
    if not HAS_DISTRICT:
        return frame
    opts = ["All districts"] + sorted(frame["District"].dropna().unique().tolist())
    pick = st.selectbox("Filter by district", opts, key=key)
    return frame if pick == "All districts" else frame[frame["District"] == pick]


def pair_tables(frame):
    p = frame[FLAGS].mean()
    p.index = NUT
    lift = pd.DataFrame(1.0, index=NUT, columns=NUT)
    cond = pd.DataFrame(np.nan, index=NUT, columns=NUT)
    for a, b in itertools.permutations(NUT, 2):
        both = ((frame[f"{a}_low"] == 1) & (frame[f"{b}_low"] == 1)).mean()
        lift.loc[a, b] = both / (p[a] * p[b]) if p[a] * p[b] > 0 else np.nan
        cond.loc[a, b] = both / p[a] * 100 if p[a] > 0 else np.nan
    return p, lift, cond


def assoc_table(frame, min_support):
    N = len(frame)
    p = frame[FLAGS].mean()
    p.index = NUT
    rows = []
    for r in (2, 3):
        for combo in itertools.combinations(NUT, r):
            mask = np.ones(N, dtype=bool)
            for n in combo:
                mask &= frame[f"{n}_low"].values == 1
            sup = mask.mean()
            exp = np.prod([p[n] for n in combo])
            rows.append({"Combination": " + ".join(combo), "Samples": int(mask.sum()),
                         "Support %": round(sup * 100, 2), "Expected % (if independent)": round(exp * 100, 2),
                         "Lift": round(sup / exp, 2) if exp > 0 else np.nan})
    t = pd.DataFrame(rows)
    return t[t["Support %"] >= min_support].sort_values("Lift", ascending=False)


# ------------------------------------------------------------------ Overview
if page == "Overview":
    st.title("Soil Nutrient Deficiency Overview")
    st.write("A nutrient is marked **Low** when its soil-test value is below the critical limit.")
    d = subset_by_district(df, "ov_d")
    c1, c2, c3 = st.columns(3)
    c1.metric("Samples", f"{len(d):,}")
    c2.metric("Avg. deficiencies per sample", f"{d['n_deficient'].mean():.2f}")
    c3.metric("Samples low in 2+ nutrients", f"{(d['n_deficient'] >= 2).mean() * 100:.0f}%")

    prev = d[FLAGS].mean().mul(100)
    prev.index = NUT
    prev = prev.sort_values(ascending=False).round(1)
    pchart(st, px.bar(prev, text_auto=".1f", labels={"value": "% samples Low", "index": "Nutrient"},
                           title="Share of samples that are LOW", color_discrete_sequence=["#2e7d32"]))
    nd = d["n_deficient"].value_counts(normalize=True).sort_index().mul(100).round(1)
    pchart(st, px.bar(nd, text_auto=".1f", labels={"value": "% samples", "index": "Number of deficiencies at once"},
                           title="How many deficiencies does a sample have at the same time?",
                           color_discrete_sequence=["#66bb6a"]))
    with st.expander("Critical limits used (Low if below)"):
        st.json(meta["limits"])

# ------------------------------------------------------------ Co-occurrence
elif page == "Co-occurrence":
    st.title("Which deficiencies occur together?")
    st.write("**Lift > 1** means two deficiencies appear together *more often than chance*. "
             "**Lift ≈ 1** means no link.")
    d = subset_by_district(df, "co_d")
    p, lift, cond = pair_tables(d)
    c1, c2 = st.columns(2)
    pchart(c1, px.imshow(lift.round(2), text_auto=True, color_continuous_scale="YlGnBu",
                              title="Pairwise lift"))
    pchart(c2, px.imshow(cond.round(0), text_auto=True, color_continuous_scale="YlOrRd",
                              title="P(column low | row low), %"))

    st.subheader("Most frequent exact combinations")
    vc = d["combo"].value_counts(normalize=True).mul(100).head(12).round(1)
    pchart(st, px.bar(vc[::-1], orientation="h", text_auto=".1f",
                           labels={"value": "% of samples", "index": "Combination"},
                           color_discrete_sequence=["#2e7d32"]))

    st.subheader("Association table (pairs and triples)")
    ms = st.slider("Minimum support (% of samples)", 0.5, 20.0, 2.0, 0.5)
    table(assoc_table(d, ms).head(25), hide_index=True)

# ----------------------------------------------------------------- Clusters
elif page == "Clusters":
    st.title("Soil clusters")
    st.write("Samples are grouped by similarity (PCA + K-Means). Each cluster has its own deficiency pattern.")
    names = meta.get("cluster_names", {})
    s = df.sample(min(len(df), 8000), random_state=1).copy()
    s["Cluster"] = s["cluster"].astype(str) + " – " + s["cluster"].astype(str).map(names).fillna("")
    pchart(st, px.scatter(s, x="PC1", y="PC2", color="Cluster", opacity=0.6,
                               title="Clusters on the first two principal components"))
    prof = df.groupby("cluster")[FLAGS].mean().mul(100).round(0)
    prof.columns = NUT
    pchart(st, px.imshow(prof, text_auto=True, color_continuous_scale="YlOrRd",
                              labels={"x": "Nutrient", "y": "Cluster", "color": "% Low"},
                              title="% of samples Low in each nutrient, per cluster"))
    pick = st.selectbox("Cluster details", sorted(df["cluster"].unique()),
                        format_func=lambda c: f"Cluster {c}: {names.get(str(c), '')}")
    sub = df[df["cluster"] == pick]
    st.write(f"**{len(sub) / len(df) * 100:.1f}%** of samples")
    st.write("Top deficiency combinations:")
    table(sub["combo"].value_counts(normalize=True).mul(100).round(1).head(5)
                 .rename("% of cluster").to_frame())
    num_cols = meta["soil_props"] + NUT
    st.write("Average soil values:")
    table(sub[num_cols].mean().round(2).rename("mean").to_frame().T)

# ------------------------------------------------------------------ Predict
else:
    st.title("Predict likely deficiencies from cheap soil tests")
    st.write("Enter the basic, low-cost test values. The model estimates how likely the soil is to be "
             "**low** in the costlier nutrients.")
    feats, targets = meta["cheap_features"], meta["targets"]
    units = meta.get("units", {})
    cols = st.columns(3)
    vals = {}
    for i, f in enumerate(feats):
        lo, hi, med = meta["feature_ranges"][f]
        step = 0.1 if hi - lo < 20 else 1.0
        label = f"{f} ({units[f]})" if f in units else f
        vals[f] = cols[i % 3].number_input(label, value=float(round(med, 2)), step=float(step), min_value=0.0)

    if st.button("Predict", type="primary"):
        model = load_model()
        X = pd.DataFrame([vals])[feats]
        probs = [p[0][1] if p.shape[1] > 1 else 0.0 for p in model.predict_proba(X)]
        res = pd.DataFrame({"Nutrient": targets, "Probability low (%)": np.round(np.array(probs) * 100, 1)})
        res["Verdict"] = np.where(res["Probability low (%)"] >= 50, "Likely LOW", "Likely OK")
        m = st.columns(len(targets))
        for c, (_, r) in zip(m, res.iterrows()):
            c.metric(r["Nutrient"], f"{r['Probability low (%)']}%", r["Verdict"],
                     delta_color="inverse" if r["Verdict"] == "Likely LOW" else "normal")
        pchart(st, px.bar(res, x="Nutrient", y="Probability low (%)", range_y=[0, 100], text_auto=True,
                               color_discrete_sequence=["#2e7d32"]))
        st.caption("Screening aid only. Confirm with a lab test before applying fertiliser.")

    with st.expander(f"Model quality ({meta['best_model']}, held-out test data)"):
        table(pd.DataFrame(meta["metrics"]).T)

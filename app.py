import streamlit as st
import pandas as pd
import plotly.express as px
from engine import (Engine, parse_question, GRADES, target_strength, STRENGTH, CO2,
                    DEFAULT_PRICES, PRICE_KEYS, cost_of_mix)

st.set_page_config(page_title="Low-Carbon Concrete Mix Designer", page_icon="🏗️", layout="wide")


@st.cache_resource(show_spinner="Training AI model on your dataset...")
def get_engine():
    return Engine()


eng = get_engine()

# ---------------- sidebar: editable material prices ----------------
st.sidebar.header("💰 Material prices (₹/kg)")
st.sidebar.caption("Default values are approximate placeholders. Enter your local market rates.")
prices = {k: st.sidebar.number_input(k, min_value=0.0, value=float(DEFAULT_PRICES[k]), step=0.1, key="p_" + k)
          for k in PRICE_KEYS}

st.title("🏗️ AI-Based Optimization of Low-Carbon Concrete Mix Design")
st.caption("Final Year Project | Sustainable Construction")

tab_chat, tab_manual, tab_data, tab_about = st.tabs(
    ["💬 Ask the AI", "🎛️ Mix Optimizer", "📊 Dataset & Model", "ℹ️ About"])


def show_result(low, base, saving, real):
    st.markdown(f"### M{low['grade']} – lowest-carbon mix (age {low['age']} days)")
    st.markdown(f"Target mean strength (IS 10262: fck + 1.65 s) = **{low['target']:.1f} MPa**")
    mix = pd.DataFrame({
        "Material": ["OPC", "GGBS", "Fly ash", "Water", "Superplasticizer", "Coarse aggregate", "Fine aggregate"],
        "Low-carbon mix (kg/m³)": list(low["mix"].values()),
        "OPC-only mix (kg/m³)": list(base["mix"].values()),
    })
    st.dataframe(mix, hide_index=True, use_container_width=True)
    c1, c2, c3 = st.columns(3)
    c1.metric("Predicted strength", f"{low['strength']:.1f} MPa")
    c2.metric("Predicted slump", f"{low['slump']:.1f} cm")
    c3.metric("W/B ratio", f"{low['wb']:.2f}")
    c4, c5 = st.columns(2)
    c4.metric("Embodied CO₂", f"{low['co2']:.0f} kg/m³", f"-{saving:.1f}% vs OPC-only", delta_color="inverse")
    dc = 100 * (low["cost"] - base["cost"]) / base["cost"]
    c5.metric("Material cost", f"₹{low['cost']:,.0f} /m³", f"{dc:+.1f}% vs OPC-only (₹{base['cost']:,.0f})",
              delta_color="inverse")
    st.write(f"Binder = {low['binder']:.0f} kg/m³ | SCM replacement = {low['scm']*100:.0f}% "
             f"| CO₂ of conventional OPC-only mix = {base['co2']:.0f} kg/m³")
    fig = px.bar(x=["OPC-only mix", "Low-carbon mix"], y=[base["co2"], low["co2"]],
                 labels={"x": "", "y": "kg CO₂e per m³"}, color=["OPC-only", "Low-carbon"],
                 color_discrete_sequence=["#c0392b", "#27ae60"])
    fig.update_layout(showlegend=False, height=300)
    st.plotly_chart(fig, use_container_width=True)
    if real is not None:
        st.info(f"Closest proof from your dataset: Mix No {int(real['Mix No'])} reached "
                f"{real[STRENGTH]:.1f} MPa with {real[CO2]:.0f} kg CO₂e/m³ "
                f"(OPC {real['OPC (kg/m3)']:.0f}, GGBS {real['GGBS (kg/m3)']:.0f}, "
                f"Fly ash {real['Fly ash (kg/m3)']:.0f}).")
    if not low["ok"]:
        st.warning("The optimizer could not fully satisfy every constraint. Try relaxing slump or W/B limit.")
    st.caption("AI-predicted values; confirm with laboratory trial mixes before site use.")


# ------------------------------------------------------------------ chat tab
with tab_chat:
    st.write("Ask in English or Tamil-English, e.g. **Give best low carbon mix for M25**, "
             "**M30 mix at 7 days with slump 10**")
    if "history" not in st.session_state:
        st.session_state.history = []
    for role, msg in st.session_state.history:
        with st.chat_message(role):
            st.markdown(msg)
    q = st.chat_input("Ask for a mix, e.g. 'M20 grade low carbon mix'")
    if q:
        st.session_state.history.append(("user", q))
        with st.chat_message("user"):
            st.markdown(q)
        grade, age, slump = parse_question(q)
        wants_cost = any(w in q.lower() for w in ("cost", "cheap", "price", "rate", "budget", "economic", "விலை", "செலவு"))
        with st.chat_message("assistant"):
            if grade is None or grade not in GRADES:
                reply = "Please mention a concrete grade, for example **M20, M25, M30, M35 or M40**."
                st.markdown(reply)
            else:
                with st.spinner("Optimizing..."):
                    low, base, saving = eng.compare(grade, age=age, min_slump=slump, prices=prices,
                                                    cost_priority=0.5 if wants_cost else 0.0)
                    real = eng.nearest_real_mix(grade, age)
                show_result(low, base, saving, real)
                reply = (f"M{grade}: {low['co2']:.0f} kg CO₂e/m³ ({saving:.1f}% less than OPC-only), "
                         f"strength {low['strength']:.1f} MPa, cost ₹{low['cost']:,.0f}/m³.")
        st.session_state.history.append(("assistant", reply))

# ------------------------------------------------------------------ manual tab
with tab_manual:
    c1, c2, c3 = st.columns(3)
    grade = c1.selectbox("Concrete grade", GRADES, index=GRADES.index(25), format_func=lambda g: f"M{g}")
    age = c2.selectbox("Age (days)", [2, 7, 28, 56, 90, 365], index=2)
    slump = c3.slider("Minimum slump (cm)", 0.0, 25.0, 7.5, 0.5)
    c4, c5, c6 = st.columns(3)
    max_wb = c4.slider("Max water-binder ratio", 0.30, 0.65, 0.50, 0.01)
    min_binder = c5.slider("Min binder (kg/m³)", 280, 400, 300, 10)
    max_scm = c6.slider("Max SCM replacement (%)", 0, 70, 50, 5) / 100
    prio = st.slider("Optimization priority  (0 = only lowest CO₂  →  100 = only lowest cost)", 0, 100, 0, 10) / 100
    if st.button("Optimize mix", type="primary"):
        with st.spinner("Optimizing..."):
            low = eng.optimise(grade, age=age, min_slump=slump, max_wb=max_wb,
                               min_binder=min_binder, max_scm=max_scm, prices=prices, cost_priority=prio)
            base = eng.optimise(grade, age=age, min_slump=slump, max_wb=max_wb,
                                min_binder=min_binder, allow_scm=False, prices=prices, cost_priority=prio)
            saving = 100 * (base["co2"] - low["co2"]) / base["co2"]
            real = eng.nearest_real_mix(grade, age)
        show_result(low, base, saving, real)

    st.divider()
    st.subheader("Predict strength & CO₂ of your own mix")
    cols = st.columns(4)
    vals = [cols[i % 4].number_input(n, value=float(v)) for i, (n, v) in enumerate(
        [("OPC", 250), ("GGBS", 50), ("Fly ash", 60), ("Water", 180),
         ("Superplasticizer", 3), ("Coarse agg", 1150), ("Fine agg", 700)])]
    p_age = st.selectbox("Age for prediction", [2, 7, 28, 56, 90, 365], index=2, key="pa")
    if st.button("Predict"):
        s, sl = eng.predict(vals, p_age)
        from engine import co2_of_mix
        a, b, c = st.columns(3)
        a.metric("Strength", f"{s:.1f} MPa"); b.metric("Slump", f"{sl:.1f} cm")
        c.metric("CO₂", f"{co2_of_mix(vals, eng.factors):.0f} kg/m³")
        st.metric("Material cost", f"₹{cost_of_mix(vals, prices):,.0f} /m³")

# ------------------------------------------------------------------ data tab
with tab_data:
    st.subheader("Dataset")
    st.dataframe(eng.data, use_container_width=True, height=300)
    m1, m2 = st.columns(2)
    m1.metric("Model R² (5-fold CV)", f"{eng.metrics['R2 (5-fold CV)']:.3f}")
    m2.metric("Model RMSE", f"{eng.metrics['RMSE (MPa, 5-fold CV)']:.2f} MPa")
    fig = px.scatter(eng.data, x=STRENGTH, y=CO2, color="Total SCM pct",
                     title="Strength vs embodied CO₂ (colour = SCM fraction)")
    st.plotly_chart(fig, use_container_width=True)
    st.subheader("Emission factors used")
    st.dataframe(pd.DataFrame(eng.factors.items(), columns=["Material", "kg CO₂e/kg"]), hide_index=True)

# ------------------------------------------------------------------ about tab
with tab_about:
    st.markdown("""
**Method:** Random Forest predicts compressive strength and a Gradient Boosting model predicts slump
from the mix proportions. A Differential Evolution (evolutionary) optimizer then searches for the mix with the
**minimum embodied CO₂** that still meets the IS 10262 target strength, slump, W/B, binder, SCM and volume limits.

**CO₂ calculation:** Σ (material quantity × emission factor).  \n**Cost calculation:** Σ (material quantity × unit price). Prices are editable in the sidebar; defaults are approximate placeholders.

Team / Guide: *add your names and HOD name here.*
""")

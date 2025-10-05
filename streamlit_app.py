import streamlit as st
import pandas as pd
import joblib
from wta_ilp import run_ilp
from wta_ga import WTAGA
import time  # for simulation/demo purposes

st.title("Weapon Target Allocation")

# File uploaders
weapons_file = st.file_uploader("Upload weapons.csv", type="csv")
targets_file = st.file_uploader("Upload targets.csv", type="csv")
probs_file = st.file_uploader("Upload probabilities.csv (optional)", type="csv")

solver = st.selectbox("Choose Optimization Solver", ["ILP (PuLP)", "Genetic Algorithm"])
use_ai = st.checkbox("Use AI-predicted kill probabilities (instead of uploading probabilities.csv)")

if st.button("Run Allocation"):
    if not (weapons_file and targets_file):
        st.error("Please upload both weapons.csv and targets.csv files.")
    else:
        W = pd.read_csv(weapons_file)
        T = pd.read_csv(targets_file)

        # Placeholder for messages
        status_msg = st.empty()

        if not use_ai:
            if not probs_file:
                st.error("Please upload probabilities.csv or enable AI prediction.")
                st.stop()
            else:
                P = pd.read_csv(probs_file)
        else:
            with st.spinner("Using AI model to predict kill probabilities..."):
                try:
                    model = joblib.load("kill_prob_model.pkl")
                    # Prepare AI prediction features
                    pairs = []
                    for _, w in W.iterrows():
                        for _, t in T.iterrows():
                            features = {
                                "range_km": w.get("range_km", 100),
                                "speed": w.get("speed", 1000),
                                "accuracy": w.get("accuracy", 0.8),
                                "armor": t.get("armor", 0.5),
                                "size": t.get("size", 1.0),
                                "mobility": t.get("mobility", 0.5)
                            }
                            pairs.append({
                                "weapon_id": w["weapon_id"],
                                "target_id": t["target_id"],
                                **features
                            })
                    P = pd.DataFrame(pairs)
                    P["kill_prob"] = model.predict(P[["range_km","speed","accuracy","armor","size","mobility"]])
                    P["in_range"] = 1
                    time.sleep(1)  # optional: simulate prediction delay
                    status_msg.success("Kill probabilities predicted successfully!")
                except:
                    status_msg.error("Error loading AI model!")
                    st.stop()

        # Run optimization with loader
        with st.spinner("Running optimization..."):
            if solver == "ILP (PuLP)":
                assignments, obj = run_ilp(W, T, P)
                time.sleep(1)  # optional: simulate computation delay
                st.subheader("ILP Optimization Results")
                st.write("Objective Value (Expected Damage):", round(obj, 3))
                if assignments:
                    st.table(pd.DataFrame(assignments, columns=["Weapon", "Target"]))
                else:
                    st.warning("No valid assignments found.")
            else:
                ga = WTAGA(W, T, P, pop_size=80, gens=150)
                best, score = ga.run()
                time.sleep(1)  # optional: simulate computation delay
                st.subheader("Genetic Algorithm Results")
                st.write("GA Fitness Score (Expected Damage):", round(score, 3))
                df = pd.DataFrame({"Weapon": list(ga.weapons), "Assigned Target": best})
                st.table(df)

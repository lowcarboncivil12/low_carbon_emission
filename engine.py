"""Core logic: load data -> train ML models -> optimise mix for lowest CO2."""
import re
import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import cross_val_score, KFold

DATA_FILE = "dataset.xlsx"
FEATURES = ["OPC (kg/m3)", "GGBS (kg/m3)", "Fly ash (kg/m3)", "Water (kg/m3)",
            "Superplasticizer (kg/m3)", "Coarse aggregate (kg/m3)",
            "Fine aggregate (kg/m3)", "Age (days)"]
STRENGTH, SLUMP, CO2 = "Compressive strength (MPa)", "Slump (cm)", "Embodied CO2 (kg CO2e/m3)"

# IS 456 / IS 10262 : target mean strength = fck + 1.65 * s
STD_DEV = {10: 3.5, 15: 3.5, 20: 4.0, 25: 4.0, 30: 5.0, 35: 5.0, 40: 5.0, 45: 5.0, 50: 5.0}
GRADES = sorted(STD_DEV)


def target_strength(grade):
    return grade + 1.65 * STD_DEV[grade]


def load_data(path=DATA_FILE):
    data = pd.read_excel(path, sheet_name="Data")
    ef = pd.read_excel(path, sheet_name="Emission Factors").dropna()
    ef = ef[ef.iloc[:, 1].apply(lambda v: isinstance(v, (int, float)))]
    factors = dict(zip(ef.iloc[:, 0], ef.iloc[:, 1].astype(float)))
    return data, factors


# Approximate placeholder rates in Rs per kg -- CHANGE to your local market rates (editable in the app)
DEFAULT_PRICES = {"OPC (cement)": 7.5, "GGBS": 4.0, "Fly ash": 2.0, "Water": 0.05,
                  "Superplasticizer": 90.0, "Coarse aggregate": 1.0, "Fine aggregate": 1.3}
PRICE_KEYS = ["OPC (cement)", "GGBS", "Fly ash", "Water", "Superplasticizer",
              "Coarse aggregate", "Fine aggregate"]


def cost_of_mix(mix, prices):
    """mix = [OPC, GGBS, FlyAsh, Water, SP, CA, FA] kg/m3 -> Rs per m3"""
    return float(np.dot(mix[:7], [prices[k] for k in PRICE_KEYS]))


def co2_of_mix(mix, factors):
    """mix = [OPC, GGBS, FlyAsh, Water, SP, CA, FA] in kg/m3 -> kg CO2e/m3"""
    f = [factors["OPC (cement)"], factors["GGBS"], factors["Fly ash"], factors["Water"],
         factors["Superplasticizer"], factors["Coarse aggregate"], factors["Fine aggregate"]]
    return float(np.dot(mix[:7], f))


class Engine:
    def __init__(self, path=DATA_FILE):
        self.data, self.factors = load_data(path)
        X, d = self.data[FEATURES], self.data
        self.strength_model = RandomForestRegressor(n_estimators=150, random_state=42, n_jobs=1)
        self.slump_model = GradientBoostingRegressor(random_state=42)
        cv = KFold(5, shuffle=True, random_state=42)
        self.metrics = {
            "R2 (5-fold CV)": cross_val_score(
                RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=1),
                X, d[STRENGTH], cv=cv, scoring="r2").mean(),
            "RMSE (MPa, 5-fold CV)": -cross_val_score(
                RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=1),
                X, d[STRENGTH], cv=cv, scoring="neg_root_mean_squared_error").mean(),
        }
        self.strength_model.fit(X, d[STRENGTH])
        self.slump_model.fit(X, d[SLUMP])
        # search bounds taken from the data range
        lo, hi = X.min(), X.max()
        self.bounds_lo, self.bounds_hi = lo.values.astype(float), hi.values.astype(float)

    # ---------- prediction ----------
    def predict(self, mix, age=28):
        row = pd.DataFrame([list(mix[:7]) + [age]], columns=FEATURES)
        return (float(self.strength_model.predict(row)[0]),
                float(self.slump_model.predict(row)[0]))

    # ---------- optimisation ----------
    def optimise(self, grade, age=28, min_slump=7.5, max_wb=0.50, min_binder=300,
                 allow_scm=True, max_scm=0.50, prices=None, cost_priority=0.0, seed=1):
        prices = prices or DEFAULT_PRICES
        target = target_strength(grade)
        lo, hi = self.bounds_lo[:7].copy(), self.bounds_hi[:7].copy()
        if not allow_scm:
            lo[1] = hi[1] = 0.0
            lo[2] = hi[2] = 0.0
        bounds = list(zip(lo, hi))
        model, slump_m, factors = self.strength_model, self.slump_model, self.factors

        f = np.array([factors["OPC (cement)"], factors["GGBS"], factors["Fly ash"], factors["Water"],
                      factors["Superplasticizer"], factors["Coarse aggregate"], factors["Fine aggregate"]])

        price_vec = np.array([prices[k] for k in PRICE_KEYS])

        def objective(V):                      # V shape (7, n_population)  -> vectorised
            P = V.T
            binder = P[:, 0] + P[:, 1] + P[:, 2]
            df = pd.DataFrame(np.column_stack([P, np.full(len(P), age)]), columns=FEATURES)
            s = model.predict(df)
            sl = slump_m.predict(df)
            pen = np.maximum(0, target + 0.5 - s) * 50      # +0.5 MPa safety margin
            pen += np.maximum(0, min_slump + 0.5 - sl) * 5
            pen += np.maximum(0, P[:, 3] / binder - max_wb) * 2000
            pen += np.maximum(0, min_binder - binder) * 2
            pen += np.maximum(0, binder - 450) * 2
            vol = (P[:, 0] / 3150 + P[:, 1] / 2900 + P[:, 2] / 2200 + P[:, 3] / 1000
                   + P[:, 4] / 1200 + P[:, 5] / 2700 + P[:, 6] / 2650)
            pen += np.maximum(0, np.abs(vol - 1.0) - 0.02) * 20000      # must make 1 m3 of concrete
            scm = (P[:, 1] + P[:, 2]) / binder
            pen += np.maximum(0, scm - max_scm) * 3000                  # practical SCM limit
            fine = P[:, 6] / (P[:, 5] + P[:, 6])
            pen += (np.maximum(0, 0.30 - fine) + np.maximum(0, fine - 0.50)) * 3000
            cost = P @ price_vec
            # cost_priority 0 = minimise only CO2 ; 1 = minimise only cost (both normalised)
            main = ((1 - cost_priority) * (P @ f) / 250.0 + cost_priority * cost / 4000.0) * 250.0
            return main + pen

        res = differential_evolution(objective, bounds, seed=seed, maxiter=80, popsize=15,
                                     tol=1e-6, polish=False, vectorized=True, updating="deferred")
        v = res.x
        s, sl = self.predict(v, age)
        binder = v[0] + v[1] + v[2]
        ok = s >= target - 0.1 and sl >= min_slump - 0.5 and v[3] / binder <= max_wb + 0.005 and binder >= min_binder - 2 \
             and (v[1] + v[2]) / binder <= max_scm + 0.01
        return {
            "grade": grade, "target": target, "age": age,
            "mix": dict(zip(FEATURES[:7], np.round(v, 1))),
            "binder": binder, "wb": v[3] / binder, "scm": (v[1] + v[2]) / binder,
            "strength": s, "slump": sl, "co2": co2_of_mix(v, factors), "cost": cost_of_mix(v, prices), "ok": bool(ok),
        }

    def compare(self, grade, **kw):
        """optimised low-carbon mix vs best OPC-only (conventional) mix"""
        low = self.optimise(grade, allow_scm=True, **kw)
        base = self.optimise(grade, allow_scm=False, **kw)
        saving = 100 * (base["co2"] - low["co2"]) / base["co2"]
        return low, base, saving

    def nearest_real_mix(self, grade, age=28):
        """lowest-CO2 mix actually present in the dataset that meets the target"""
        d = self.data
        d = d[(d["Age (days)"] == age) & (d[STRENGTH] >= target_strength(grade))]
        return None if d.empty else d.sort_values(CO2).iloc[0]


# ---------- understand the user's question ----------
def parse_question(text):
    t = text.lower()
    g = re.search(r"\bm\s?-?(\d{2})\b", t)
    grade = int(g.group(1)) if g else None
    age = 28
    a = re.search(r"(\d{1,3})\s*(?:days?|day|நாள்|நாட்கள்)", t)
    if a and int(a.group(1)) in (2, 7, 28, 56, 90, 91, 365):
        age = int(a.group(1))
    s = re.search(r"slump\s*(?:of|=|:)?\s*(\d{1,2}(?:\.\d)?)", t)
    slump = float(s.group(1)) if s else 7.5
    return grade, age, slump


if __name__ == "__main__":
    e = Engine()
    print(e.metrics)
    for gr in (20, 25, 30):
        low, base, sv = e.compare(gr)
        print(gr, round(low["target"], 1), low["mix"], round(low["strength"], 1), round(low["slump"], 1),
              round(low["co2"], 1), low["ok"], "| OPC-only CO2", round(base["co2"], 1), base["ok"], f"saving {sv:.1f}%")

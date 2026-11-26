"""Modules 2, 3, 4, 6, 7: preprocessing, AI analysis, recommendations, updates, reports."""
import datetime as dt
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier

ACT = {"Sedentary": 1.2, "Light": 1.375, "Moderate": 1.55, "Active": 1.725}
GOALS = ["Lose Weight", "Maintain", "Build Muscle"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
# focus: (title, coaching tip, [(exercise, base sets, reps or time)])
FOCUS = {
 "walk": ("Brisk walk", "Keep a pace where you can talk but not sing.", [("Brisk walking", 1, "30 min")]),
 "stretch": ("Stretching and mobility", "Move slowly and never bounce.", [("Neck and shoulder rolls", 1, "10 each way"), ("Cat-cow", 2, "10 reps"), ("Hamstring stretch", 2, "30 sec per leg"), ("Hip flexor stretch", 2, "30 sec per side")]),
 "circuit_light": ("Light bodyweight circuit", "Rest 45 seconds between exercises.", [("Chair squats", 3, "10 reps"), ("Wall push-ups", 3, "10 reps"), ("Glute bridges", 3, "12 reps"), ("Standing marches", 3, "30 sec")]),
 "yoga": ("Yoga and recovery", "Breathe steadily through every pose.", [("Sun salutation", 3, "5 rounds"), ("Downward dog", 3, "30 sec"), ("Child's pose", 2, "45 sec"), ("Deep breathing", 1, "3 min")]),
 "cycle": ("Cycling or swimming", "Easy to moderate effort, low joint impact.", [("Steady cycling or swimming", 1, "30 min")]),
 "jog": ("Jog or fast walk", "Alternate jogging and walking if you get tired.", [("Warm-up walk", 1, "5 min"), ("Jog or fast walk", 1, "30 min"), ("Cool-down walk", 1, "5 min")]),
 "circuit": ("Full-body circuit", "Rest 30 to 45 seconds between exercises.", [("Squats", 3, "15 reps"), ("Push-ups (on knees if needed)", 3, "10 reps"), ("Lunges", 3, "10 per leg"), ("Plank", 3, "30 sec"), ("Mountain climbers", 3, "20 sec")]),
 "hiit": ("Beginner HIIT", "Work hard for 30 seconds, rest 30 seconds.", [("Jumping jacks", 3, "30 sec"), ("High knees", 3, "30 sec"), ("Squat to reach", 3, "12 reps"), ("Step-back burpees", 3, "8 reps"), ("Plank", 3, "30 sec")]),
 "core": ("Core and bodyweight", "Keep your lower back pressed to the floor.", [("Crunches", 3, "15 reps"), ("Plank", 3, "30 sec"), ("Bicycle crunches", 3, "20 reps"), ("Leg raises", 3, "10 reps"), ("Superman hold", 3, "20 sec")]),
 "push": ("Chest and triceps", "Use a weight that makes the last 2 reps hard.", [("Push-ups", 4, "10 to 12 reps"), ("Dumbbell bench press", 4, "10 reps"), ("Incline push-ups", 3, "12 reps"), ("Bench dips", 3, "12 reps"), ("Overhead triceps extension", 3, "12 reps")]),
 "pull": ("Back and biceps", "Pull with your back, not your arms.", [("Dumbbell rows", 4, "10 per arm"), ("Band pull-aparts", 4, "12 reps"), ("Reverse flys", 3, "12 reps"), ("Biceps curls", 3, "12 reps"), ("Hammer curls", 3, "12 reps")]),
 "legs": ("Legs and glutes", "Keep knees in line with toes.", [("Squats", 4, "12 reps"), ("Romanian deadlift", 4, "10 reps"), ("Walking lunges", 3, "10 per leg"), ("Glute bridges", 3, "15 reps"), ("Calf raises", 3, "20 reps")]),
 "shoulders": ("Shoulders and core", "Keep your core tight during presses.", [("Shoulder press", 4, "10 reps"), ("Lateral raises", 3, "12 reps"), ("Front raises", 3, "12 reps"), ("Plank", 3, "40 sec"), ("Russian twists", 3, "20 reps")]),
 "upper": ("Upper body strength", "Control the weight on the way down.", [("Push-ups", 3, "10 reps"), ("Dumbbell rows", 3, "10 per arm"), ("Shoulder press", 3, "10 reps"), ("Biceps curls", 3, "12 reps")]),
 "lower": ("Lower body strength", "Push through your heels.", [("Squats", 3, "12 reps"), ("Lunges", 3, "10 per leg"), ("Glute bridges", 3, "15 reps"), ("Calf raises", 3, "15 reps")]),
 "cardio": ("Cardio", "Choose any steady activity you enjoy.", [("Jogging, cycling or skipping", 1, "30 min")]),
 "light_cardio": ("Light cardio and stretching", "Keep the effort easy today.", [("Easy cardio", 1, "20 min"), ("Full-body stretch", 1, "10 min")]),
 "sport": ("Active recreation", "Have fun; any movement counts.", [("Sport, dance or hiking", 1, "45 min")]),
 "rest": ("Rest day", "Recovery is when your body gets stronger.", [("Light stretching (optional)", 1, "10 min")]),
}
SCHEDULE = {
 "Gentle Low-Impact": ["walk", "stretch", "circuit_light", "yoga", "cycle", "walk", "rest"],
 "Fat Burn Cardio": ["jog", "circuit", "yoga", "hiit", "cycle", "core", "rest"],
 "Strength Training": ["push", "pull", "light_cardio", "legs", "shoulders", "light_cardio", "rest"],
 "Balanced Fitness": ["upper", "cardio", "yoga", "lower", "cardio", "sport", "rest"],
}
DIETS = {
 "Lose Weight": ["Breakfast: Oats or vegetable upma with a boiled egg or curd", "Lunch: 2 rotis or 1 cup rice, dal, large vegetable portion, salad",
                 "Snack: Fruit, roasted chana or buttermilk", "Dinner: Grilled paneer/chicken/tofu with vegetables and soup", "Limit sugar, fried food and sweetened drinks"],
 "Maintain": ["Breakfast: Idli/dosa or whole-grain toast with protein", "Lunch: Rice or roti, dal, vegetables, curd",
              "Snack: Nuts, fruit or sprouts", "Dinner: Light balanced plate with protein and vegetables", "Keep portions steady and meals regular"],
 "Build Muscle": ["Breakfast: Eggs or paneer bhurji, whole-grain bread, milk", "Lunch: Rice/roti, dal or chicken, vegetables, curd",
                  "Snack: Peanut butter sandwich, banana, whey or soy protein", "Dinner: Protein-rich plate (fish/chicken/paneer) with complex carbs",
                  "Target about 1.6 g protein per kg body weight"],
}

def bmi(h, w): return round(w / (h / 100) ** 2, 1)
def bmi_cat(b): return "Underweight" if b < 18.5 else "Normal" if b < 25 else "Overweight" if b < 30 else "Obese"

def validate(d):
    """Return cleaned record or None if entry is incorrect/missing."""
    try:
        r = {k: float(d[k]) for k in ("age", "height", "weight")}
    except (KeyError, ValueError, TypeError):
        return None
    if not (10 <= r["age"] <= 100 and 100 <= r["height"] <= 250 and 25 <= r["weight"] <= 300):
        return None
    return r

def preprocess(df):
    """Handle duplicates, wrong entries, missing values; encode for ML."""
    df = df.drop_duplicates().copy()
    for c in ("age", "height", "weight"): df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df[df.age.between(10, 100) | df.age.isna()]
    df["bmi"] = df.weight / (df.height / 100) ** 2
    df["gender"] = df.gender.map({"Male": 1, "Female": 0})
    df["activity"] = df.activity.map({"Sedentary": 0, "Light": 1, "Moderate": 2, "Active": 3})
    df["goal"] = df.goal.map({g: i for i, g in enumerate(GOALS)})
    df["medical"] = df.medical.fillna(0).astype(int)
    return df.fillna(df.median(numeric_only=True))

FEATURES = ["age", "bmi", "activity", "goal", "medical"]

def _train():
    rng = np.random.default_rng(42)
    n = 800
    df = pd.DataFrame({"age": rng.integers(15, 75, n), "gender": rng.integers(0, 2, n),
                       "height": rng.normal(168, 9, n), "weight": rng.normal(72, 15, n).clip(40, 150),
                       "activity": rng.choice(list(ACT), n), "goal": rng.choice(GOALS, n), "medical": rng.integers(0, 2, n)})
    df = preprocess(df)
    def label(r):
        if r.age > 55 or r.medical == 1: return "Gentle Low-Impact"
        if r.goal == 0 and r.bmi >= 25: return "Fat Burn Cardio"
        if r.goal == 2: return "Strength Training"
        return "Balanced Fitness"
    y = df.apply(label, axis=1)
    return RandomForestClassifier(n_estimators=120, random_state=1).fit(df[FEATURES], y)

MODEL = _train()

def analyse(u):
    """Module 3: AI-based health analysis."""
    row = preprocess(pd.DataFrame([{**{k: u[k] for k in ("age", "gender", "height", "weight", "activity", "goal")},
                                    "medical": 1 if (u["medical"] or "").strip().lower() not in ("", "none", "no", "nil") else 0}]))
    return MODEL.predict(row[FEATURES])[0], row.iloc[0].bmi

def recommend(u, logs):
    """Modules 4 and 6: generate plan, then adapt it to progress and feedback."""
    plan, b = analyse(u)
    bmr = 10 * u["weight"] + 6.25 * u["height"] - 5 * u["age"] + (5 if u["gender"] == "Male" else -161)
    cal = bmr * ACT[u["activity"]] + {"Lose Weight": -500, "Maintain": 0, "Build Muscle": 300}[u["goal"]]
    notes = []
    if len(logs) >= 3:
        change = logs.weight.iloc[-1] - logs.weight.iloc[0]
        if u["goal"] == "Lose Weight" and change > -0.2: cal -= 150; notes.append("Weight has not dropped yet, so daily calories were reduced by 150.")
        if u["goal"] == "Build Muscle" and change < 0.2: cal += 150; notes.append("Weight has not increased yet, so daily calories were raised by 150.")
        fb = logs.feedback.tail(3).tolist()
        if fb.count("Too hard") >= 2 and plan != "Gentle Low-Impact": plan = "Gentle Low-Impact"; notes.append("Recent workouts felt too hard, so the plan was eased to low-impact.")
        if fb.count("Too easy") >= 2 and plan == "Gentle Low-Impact": plan = "Balanced Fitness"; notes.append("Recent workouts felt too easy, so the plan was raised to balanced fitness.")
    if not notes: notes.append("Log at least 3 entries to let the system adapt your plan.")
    tips = ["Sleep 7 to 8 hours each night.", "Walk 8,000 steps on non-workout days.", "Warm up for 5 minutes before and stretch after exercise."]
    if b >= 25: tips.append("Prefer low-impact cardio to protect your joints.")
    if (u["medical"] or "").strip().lower() not in ("", "none", "no", "nil"): tips.append("Consult your doctor before starting; you listed a medical condition.")
    lvl = list(ACT).index(u["activity"]); adj = -1 if lvl == 0 else 1 if lvl == 3 else 0
    week = [{"day": DAYS[i], "title": FOCUS[k][0], "tip": FOCUS[k][1],
             "exercises": [{"name": n, "sets": s if s == 1 else max(2, s + adj), "amount": a} for n, s, a in FOCUS[k][2]]}
            for i, k in enumerate(SCHEDULE[plan])]
    return {"bmi": round(b, 1), "cat": bmi_cat(b), "plan": plan, "week": week, "today": dt.date.today().weekday(),
            "workouts": [f"{w['day'][:3]}: {w['title']}" for w in week], "diet": DIETS[u["goal"]],
            "calories": int(round(cal, -1)), "water": round(u["weight"] * 0.035, 1), "tips": tips, "notes": notes}

def report(u, logs):
    """Module 7: compare previous and current records."""
    if logs.empty: return None
    done = int(logs.workout_done.sum()); adh = round(100 * done / len(logs))
    ch = round(logs.weight.iloc[-1] - logs.weight.iloc[0], 1)
    target = recommend(u, logs)["calories"]; avg = int(logs.calories.mean())
    ins = []
    good = (u["goal"] == "Lose Weight" and ch < 0) or (u["goal"] == "Build Muscle" and ch > 0) or (u["goal"] == "Maintain" and abs(ch) <= 1)
    ins.append("Weight is moving in line with your goal." if good else "Weight is not yet moving toward your goal; review diet and consistency.")
    ins.append("Workout consistency is strong." if adh >= 70 else "Workout consistency is below 70%; aim for more regular sessions.")
    ins.append("Average calories are close to target." if abs(avg - target) <= 250 else f"Average intake ({avg}) differs from target ({target}) by more than 250 kcal.")
    return {"entries": len(logs), "first": logs.weight.iloc[0], "latest": logs.weight.iloc[-1], "change": ch,
            "done": done, "adherence": adh, "avg_cal": avg, "target": target, "minutes": int(logs.minutes.sum()), "insights": ins}

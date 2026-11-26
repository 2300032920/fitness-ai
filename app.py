import sqlite3, io, datetime as dt
from functools import wraps
from flask import Flask, render_template, request, redirect, url_for, session, flash, g, send_file
from werkzeug.security import generate_password_hash, check_password_hash
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import ml

app = Flask(__name__); app.secret_key = "change-this-secret-key"
DB = "fitness.db"

def db():
    if "db" not in g: g.db = sqlite3.connect(DB); g.db.row_factory = sqlite3.Row
    return g.db

@app.teardown_appcontext
def close(_):
    d = g.pop("db", None)
    if d: d.close()

with sqlite3.connect(DB) as c:
    c.executescript("""
    CREATE TABLE IF NOT EXISTS users(id INTEGER PRIMARY KEY, name TEXT, email TEXT UNIQUE, password TEXT, age REAL,
      gender TEXT, height REAL, weight REAL, activity TEXT, medical TEXT, goal TEXT);
    CREATE TABLE IF NOT EXISTS logs(id INTEGER PRIMARY KEY, user_id INTEGER, date TEXT, weight REAL, calories REAL,
      workout_done INTEGER, minutes INTEGER, feedback TEXT);""")

def login_required(f):
    @wraps(f)
    def w(*a, **k):
        if "uid" not in session: return redirect(url_for("login"))
        return f(*a, **k)
    return w

def user(): return dict(db().execute("SELECT * FROM users WHERE id=?", (session["uid"],)).fetchone())
def logs_df(uid): return pd.read_sql_query("SELECT * FROM logs WHERE user_id=? ORDER BY date", db(), params=(uid,))

@app.route("/")
def index(): return render_template("index.html")

@app.route("/register", methods=["GET", "POST"])
def register():  # Module 1
    if request.method == "POST":
        f = request.form
        errors = []
        try:
            if not 10 <= float(f.get("age", "")) <= 100: errors.append("Age must be between 10 and 100.")
        except ValueError: errors.append("Age must be a number.")
        try:
            if not 100 <= float(f.get("height", "")) <= 250: errors.append("Height must be in cm, between 100 and 250 (5 ft is about 152 cm).")
        except ValueError: errors.append("Height must be a number in cm.")
        try:
            if not 25 <= float(f.get("weight", "")) <= 300: errors.append("Weight must be between 25 and 300 kg.")
        except ValueError: errors.append("Weight must be a number.")
        if len(f.get("password", "")) < 6: errors.append("Password must be at least 6 characters (please type it again).")
        r = ml.validate(f)
        if errors or not r or not f.get("name") or not f.get("email"):
            for e in errors: flash(e, "danger")
            return render_template("register.html", f=f)
        try:
            db().execute("INSERT INTO users(name,email,password,age,gender,height,weight,activity,medical,goal) VALUES(?,?,?,?,?,?,?,?,?,?)",
                (f["name"].strip(), f["email"].strip().lower(), generate_password_hash(f["password"]), r["age"], f["gender"],
                 r["height"], r["weight"], f["activity"], f.get("medical", "").strip(), f["goal"]))
            db().commit()
        except sqlite3.IntegrityError:
            flash("This email is already registered. Please sign in.", "danger"); return render_template("register.html", f=f)
        flash("Account created. Please sign in.", "success"); return redirect(url_for("login"))
    return render_template("register.html", f={})

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        u = db().execute("SELECT * FROM users WHERE email=?", (request.form["email"].strip().lower(),)).fetchone()
        if u and check_password_hash(u["password"], request.form["password"]):
            session["uid"] = u["id"]; return redirect(url_for("dashboard"))
        flash("Incorrect email or password.", "danger")
    return render_template("login.html")

@app.route("/logout")
def logout(): session.clear(); return redirect(url_for("index"))

@app.route("/dashboard")
@login_required
def dashboard():
    u = user(); d = logs_df(u["id"])
    return render_template("dashboard.html", u=u, rec=ml.recommend(u, d), logs=d.tail(5).iloc[::-1].to_dict("records"))

@app.route("/workout")
@login_required
def workout():
    u = user(); return render_template("workout.html", rec=ml.recommend(u, logs_df(u["id"])), u=u)

@app.route("/log", methods=["GET", "POST"])
@login_required
def log():  # Module 5
    if request.method == "POST":
        f = request.form
        try:
            w, c, m = float(f["weight"]), float(f["calories"]), int(f["minutes"] or 0)
            assert 25 <= w <= 300 and 0 <= c <= 10000 and 0 <= m <= 600
        except (ValueError, AssertionError, KeyError):
            flash("Please enter valid numbers for weight, calories and minutes.", "danger"); return redirect(url_for("log"))
        db().execute("INSERT INTO logs(user_id,date,weight,calories,workout_done,minutes,feedback) VALUES(?,?,?,?,?,?,?)",
                     (session["uid"], f["date"], w, c, 1 if f.get("done") else 0, m, f["feedback"]))
        db().execute("UPDATE users SET weight=? WHERE id=?", (w, session["uid"])); db().commit()
        flash("Entry saved. Your recommendations have been updated.", "success"); return redirect(url_for("dashboard"))
    return render_template("log.html", today=dt.date.today().isoformat())

@app.route("/report")
@login_required
def report():
    u = user(); d = logs_df(u["id"]); return render_template("report.html", u=u, r=ml.report(u, d))

@app.route("/chart/<kind>.png")
@login_required
def chart(kind):
    u = user(); d = logs_df(u["id"]); navy, gold = "#1f2a44", "#9a7b4f"
    fig, ax = plt.subplots(figsize=(6, 3.2)); fig.patch.set_facecolor("#fffdf8")
    if d.empty: ax.text(.5, .5, "No entries yet", ha="center", color=navy); ax.axis("off")
    elif kind == "weight": ax.plot(d.date, d.weight, marker="o", color=navy); ax.set_title("Weight (kg)", color=navy)
    elif kind == "calories":
        ax.bar(d.date, d.calories, color=gold); ax.axhline(ml.recommend(u, d)["calories"], color=navy, ls="--", label="Target")
        ax.set_title("Calories consumed (kcal)", color=navy); ax.legend()
    else: ax.bar(d.date, d.minutes, color=navy); ax.set_title("Exercise minutes", color=navy)
    if not d.empty: ax.tick_params(axis="x", rotation=45, labelsize=7); ax.grid(alpha=.25)
    fig.tight_layout(); b = io.BytesIO(); fig.savefig(b, format="png", dpi=110); plt.close(fig); b.seek(0)
    return send_file(b, mimetype="image/png")

if __name__ == "__main__": app.run(debug=True)

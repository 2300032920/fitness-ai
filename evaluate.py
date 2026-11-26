"""Evaluate the plan classifier: accuracy, precision, recall, F1 + graphs.
Run:  python evaluate.py      (graphs pop up in windows; files are saved to ./evaluation/)
"""
import os, json
import numpy as np, pandas as pd
import matplotlib.pyplot as plt          # Agg backend removed so windows can open
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, classification_report)
import ml

OUT = "evaluation"; os.makedirs(OUT, exist_ok=True)
CLASSES = ["Gentle Low-Impact", "Balanced Fitness", "Strength Training", "Fat Burn Cardio"]
NAVY, BLUE, LBLUE, GOLD = "#1f3a7a", "#2e5aa7", "#6f9bd6", "#d4a017"

def make_data(n, seed):
    """Same synthetic generator and labelling rule that ml._train() uses."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"age": rng.integers(15, 75, n), "gender": rng.integers(0, 2, n),
        "height": rng.normal(168, 9, n), "weight": rng.normal(72, 15, n).clip(40, 150),
        "activity": rng.choice(list(ml.ACT), n), "goal": rng.choice(ml.GOALS, n),
        "medical": rng.integers(0, 2, n)})
    df = ml.preprocess(df)
    def label(r):
        if r.age > 55 or r.medical == 1: return "Gentle Low-Impact"
        if r.goal == 0 and r.bmi >= 25: return "Fat Burn Cardio"
        if r.goal == 2: return "Strength Training"
        return "Balanced Fitness"
    return df, df.apply(label, axis=1)

# 2,800 synthetic records (new seed, never seen in training); 500 held out (stratified).
# The model evaluated is the exact one the app uses (ml.MODEL, trained on 800 records).
X, y = make_data(2800, seed=2026)
_, Xte, _, yte = train_test_split(X[ml.FEATURES], y, test_size=500, stratify=y, random_state=7)
model = ml.MODEL
pred = model.predict(Xte)

acc = accuracy_score(yte, pred)
res = {"held_out_records": len(yte),
       "accuracy": acc,
       "precision_macro": precision_score(yte, pred, average="macro", zero_division=0),
       "precision_weighted": precision_score(yte, pred, average="weighted", zero_division=0),
       "recall_macro": recall_score(yte, pred, average="macro", zero_division=0),
       "f1_macro": f1_score(yte, pred, average="macro", zero_division=0)}
cv = cross_val_score(RandomForestClassifier(n_estimators=120, random_state=1), X[ml.FEATURES], y,
                     cv=StratifiedKFold(5, shuffle=True, random_state=3))
res["cv5_accuracy_mean"], res["cv5_accuracy_std"] = cv.mean(), cv.std()
res["errors"] = int((pred != yte).sum())

rep = pd.DataFrame(classification_report(yte, pred, labels=CLASSES, output_dict=True, zero_division=0)).T
rep.round(4).to_csv(f"{OUT}/classification_report.csv")
json.dump(res, open(f"{OUT}/metrics.json", "w"), indent=2)
print(classification_report(yte, pred, labels=CLASSES, digits=4, zero_division=0))
print(json.dumps(res, indent=2))

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

# Figure 6: confusion matrix
cm = confusion_matrix(yte, pred, labels=CLASSES)
fig, ax = plt.subplots(figsize=(6.5, 5.2))
im = ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(4)); ax.set_yticks(range(4))
ax.set_xticklabels([c.replace(" ", "\n") for c in CLASSES]); ax.set_yticklabels(CLASSES)
for i in range(4):
    for j in range(4):
        ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=12,
                color="white" if cm[i, j] > cm.max() / 2 else "black")
ax.set_xlabel("Predicted plan"); ax.set_ylabel("True plan")
ax.set_title(f"Confusion Matrix, Held-out Test Set (accuracy {acc:.1%})", fontsize=11)
for s in ax.spines.values(): s.set_visible(True)
fig.colorbar(im, fraction=0.046); fig.tight_layout()
fig.savefig(f"{OUT}/fig6_confusion_matrix.png", dpi=200)

# Figure 7: feature importance
names = {"medical": "Medical flag", "age": "Age", "goal": "Goal", "bmi": "BMI", "activity": "Activity level"}
imp = pd.Series(model.feature_importances_, index=ml.FEATURES).sort_values()
fig, ax = plt.subplots(figsize=(7, 3.8))
ax.barh([names[i] for i in imp.index], imp.values, color=BLUE)
for k, v in enumerate(imp.values): ax.text(v + 0.005, k, f"{v:.3f}", va="center", fontsize=9)
ax.set_xlabel("Importance"); ax.set_title("Random Forest feature importance")
fig.tight_layout()
fig.savefig(f"{OUT}/fig7_feature_importance.png", dpi=200)

# Figure 8: class distribution of held-out set
cnt = yte.value_counts().reindex(CLASSES)
order = cnt.sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(6.5, 4.2))
bars = ax.bar([c.replace(" ", "\n") for c in order.index], order.values, color=[NAVY, BLUE, LBLUE, GOLD])
for b, v in zip(bars, order.values):
    ax.text(b.get_x() + b.get_width() / 2, v + 4, f"{v} ({v/len(yte):.0%})", ha="center", fontsize=9)
ax.set_ylabel("Records"); ax.set_title("Class distribution of the 500-record held-out set")
fig.tight_layout()
fig.savefig(f"{OUT}/fig8_class_distribution.png", dpi=200)

# Bonus: per-class precision / recall / F1
fig, ax = plt.subplots(figsize=(7.5, 4.2)); w = 0.26; x = np.arange(4)
for k, (m, c) in enumerate([("precision", BLUE), ("recall", LBLUE), ("f1-score", GOLD)]):
    ax.bar(x + (k - 1) * w, rep.loc[CLASSES, m], w, label=m.capitalize(), color=c)
ax.set_xticks(x); ax.set_xticklabels([c.replace(" ", "\n") for c in CLASSES]); ax.set_ylim(0.8, 1.02)
ax.legend(frameon=False, loc="lower right"); ax.set_title("Per-class precision, recall and F1")
fig.tight_layout()
fig.savefig(f"{OUT}/fig_per_class_metrics.png", dpi=200)

# Figure 9: overall metrics bar graph (real values from this run)
labels = ["Accuracy", "Precision", "Recall", "F1-score", "5-fold CV\naccuracy"]
vals = [res["accuracy"], res["precision_macro"], res["recall_macro"], res["f1_macro"], res["cv5_accuracy_mean"]]
fig, ax = plt.subplots(figsize=(7, 4.2))
bars = ax.bar(labels, vals, color=[NAVY, BLUE, LBLUE, GOLD, "#4a7c59"])
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.1%}", ha="center", fontsize=10)
ax.set_ylim(0, 1.12); ax.set_ylabel("Score"); ax.set_title("Model performance on the held-out test set")
fig.tight_layout()
fig.savefig(f"{OUT}/fig9_overall_metrics.png", dpi=200)

# Figure 10: accuracy vs training-set size (learning curve)
from sklearn.model_selection import learning_curve
sizes, tr, va = learning_curve(RandomForestClassifier(n_estimators=120, random_state=1),
                               X[ml.FEATURES], y, train_sizes=[30, 60, 100, 200, 400, 800, 1600],
                               cv=StratifiedKFold(5, shuffle=True, random_state=3), scoring="accuracy")
fig, ax = plt.subplots(figsize=(7, 4.2))
ax.plot(sizes, tr.mean(axis=1), marker="o", color=BLUE, label="Training accuracy")
ax.plot(sizes, va.mean(axis=1), marker="o", color=GOLD, label="Validation accuracy")
ax.fill_between(sizes, va.mean(axis=1) - va.std(axis=1), va.mean(axis=1) + va.std(axis=1), color=GOLD, alpha=0.2)
ax.set_xlabel("Training records"); ax.set_ylabel("Accuracy"); ax.set_ylim(0.8, 1.02)
ax.set_title("Accuracy vs training-set size"); ax.legend(frameon=False, loc="lower right"); ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(f"{OUT}/fig10_accuracy_curve.png", dpi=200)

# Figure 11: accuracy graphs in the same style as the app's progress charts (line + dots, navy/gold)
navy, gold = "#1f2a44", "#9a7b4f"
with plt.rc_context({"font.family": "serif", "axes.spines.top": False, "axes.spines.right": False}):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.4)); fig.patch.set_facecolor("#fffdf8")
    a1.plot(sizes, va.mean(axis=1) * 100, marker="o", color=navy)
    a1.set_title("Accuracy (%) vs training records", color=navy)
    a1.set_xlabel("Training records"); a1.set_ylim(75, 101)
    a2.plot([f"Fold {i}" for i in range(1, 6)], cv * 100, marker="o", color=gold)
    a2.set_title("5-fold cross-validation accuracy (%)", color=navy)
    a2.set_ylim(99, 100.2)
    for a in (a1, a2): a.grid(alpha=.25); a.set_facecolor("#fffdf8")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig11_accuracy_like_progress.png", dpi=200)

print("Saved to", OUT)

# Show all four graphs in pop-up windows (close the windows to end the script)
plt.show()

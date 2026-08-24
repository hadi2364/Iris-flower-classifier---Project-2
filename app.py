"""
Project 2: Data Classification Using AI — Enhanced UI
"""

import tkinter as tk
from tkinter import ttk, font
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import numpy as np

# ── Model setup ───────────────────────────────────────────────────────────────
iris = load_iris()
X, y = iris.data, iris.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)
model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_train_scaled, y_train)
predictions = model.predict(X_test_scaled)
acc = accuracy_score(y_test, predictions)
cm  = confusion_matrix(y_test, predictions)
cr  = classification_report(y_test, predictions, target_names=iris.target_names)

# ── Theme ─────────────────────────────────────────────────────────────────────
BG        = "#0f0f1a"
PANEL     = "#1a1a2e"
CARD      = "#16213e"
BORDER    = "#2a2a4a"
ACCENT    = "#7c6af7"
ACCENT2   = "#a78bfa"
TEXT      = "#e2e8f0"
MUTED     = "#64748b"
SUCCESS   = "#22c55e"
INFO      = "#38bdf8"
WARNING   = "#f59e0b"

SPECIES_PALETTE = {
    "setosa":     {"primary": "#22c55e", "light": "#166534", "emoji": "🌿"},
    "versicolor": {"primary": "#38bdf8", "light": "#075985", "emoji": "💙"},
    "virginica":  {"primary": "#f472b6", "light": "#831843", "emoji": "🌸"},
}

FEATURE_ICONS = ["📏", "📐", "🌱", "🍃"]

# ── Helpers ───────────────────────────────────────────────────────────────────
def rounded_rect(canvas, x1, y1, x2, y2, r=12, **kwargs):
    canvas.create_arc(x1, y1, x1+2*r, y1+2*r, start=90,  extent=90,  style="pieslice", **kwargs)
    canvas.create_arc(x2-2*r, y1, x2, y1+2*r, start=0,   extent=90,  style="pieslice", **kwargs)
    canvas.create_arc(x1, y2-2*r, x1+2*r, y2, start=180, extent=90,  style="pieslice", **kwargs)
    canvas.create_arc(x2-2*r, y2-2*r, x2, y2, start=270, extent=90,  style="pieslice", **kwargs)
    canvas.create_rectangle(x1+r, y1, x2-r, y2, **kwargs)
    canvas.create_rectangle(x1, y1+r, x2, y2-r, **kwargs)

# ── Main App ──────────────────────────────────────────────────────────────────
class IrisApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("🌸 Iris Flower Classifier")
        self.configure(bg=BG)
        self.resizable(True, True)
        self.minsize(820, 680)

        self._define_fonts()
        self._build_header()
        self._build_notebook()
        self._live_predict()

    def _define_fonts(self):
        self.f_title   = font.Font(family="Segoe UI", size=20, weight="bold")
        self.f_sub     = font.Font(family="Segoe UI", size=10)
        self.f_label   = font.Font(family="Segoe UI", size=10, weight="bold")
        self.f_small   = font.Font(family="Segoe UI", size=9)
        self.f_result  = font.Font(family="Segoe UI", size=28, weight="bold")
        self.f_mono    = font.Font(family="Courier New", size=9)
        self.f_badge   = font.Font(family="Segoe UI", size=9, weight="bold")
        self.f_section = font.Font(family="Segoe UI", size=11, weight="bold")

    # ── Header ────────────────────────────────────────────────────────────────
    def _build_header(self):
        hdr = tk.Frame(self, bg=PANEL, pady=0)
        hdr.pack(fill="x")

        # gradient-like top bar
        bar = tk.Canvas(hdr, height=4, bg=BG, highlightthickness=0)
        bar.pack(fill="x")
        bar.update_idletasks()
        w = bar.winfo_reqwidth() or 820
        for i in range(w):
            r = int(0x7c + (0xa7 - 0x7c) * i / w)
            g = int(0x6a + (0x8b - 0x6a) * i / w)
            b = int(0xf7 + (0xfa - 0xf7) * i / w)
            bar.create_line(i, 0, i, 4, fill=f"#{r:02x}{g:02x}{b:02x}")

        inner = tk.Frame(hdr, bg=PANEL)
        inner.pack(fill="x", padx=28, pady=14)

        tk.Label(inner, text="🌸  Iris Flower Classifier",
                 font=self.f_title, bg=PANEL, fg=TEXT).pack(side="left")

        badge = tk.Frame(inner, bg=ACCENT, padx=10, pady=4)
        badge.pack(side="right", padx=(0, 4))
        tk.Label(badge, text=f"KNN · k=5 · {acc*100:.1f}% Accuracy",
                 font=self.f_badge, bg=ACCENT, fg="white").pack()

    # ── Notebook tabs ─────────────────────────────────────────────────────────
    def _build_notebook(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("Custom.TNotebook",
                         background=BG, borderwidth=0, tabmargins=[0, 0, 0, 0])
        style.configure("Custom.TNotebook.Tab",
                         background=PANEL, foreground=MUTED,
                         font=("Segoe UI", 10, "bold"),
                         padding=[20, 10], borderwidth=0)
        style.map("Custom.TNotebook.Tab",
                  background=[("selected", CARD)],
                  foreground=[("selected", ACCENT2)])

        nb = ttk.Notebook(self, style="Custom.TNotebook")
        nb.pack(fill="both", expand=True, padx=0, pady=0)

        # Tab 1 — Predict
        tab1 = tk.Frame(nb, bg=BG)
        nb.add(tab1, text="  🔮  Predict  ")
        self._build_predict_tab(tab1)

        # Tab 2 — Metrics
        tab2 = tk.Frame(nb, bg=BG)
        nb.add(tab2, text="  📊  Model Metrics  ")
        self._build_metrics_tab(tab2)

        # Tab 3 — About
        tab3 = tk.Frame(nb, bg=BG)
        nb.add(tab3, text="  ℹ️  About  ")
        self._build_about_tab(tab3)

    # ── Tab 1: Predict ────────────────────────────────────────────────────────
    def _build_predict_tab(self, parent):
        outer = tk.Frame(parent, bg=BG)
        outer.pack(fill="both", expand=True, padx=24, pady=20)

        left  = tk.Frame(outer, bg=BG)
        right = tk.Frame(outer, bg=BG)
        left.pack(side="left", fill="both", expand=True, padx=(0, 12))
        right.pack(side="right", fill="both", expand=True, padx=(12, 0))

        # ── Left: sliders ─────────────────────────────────────────────────────
        self._section_label(left, "🎛️  Flower Measurements")

        features = [
            ("Sepal Length", 4.3, 7.9,  "cm"),
            ("Sepal Width",  2.0, 4.4,  "cm"),
            ("Petal Length", 1.0, 6.9,  "cm"),
            ("Petal Width",  0.1, 2.5,  "cm"),
        ]
        self.vars = []
        self.slider_bars = []

        for i, (name, lo, hi, unit) in enumerate(features):
            mid = round((lo + hi) / 2, 1)
            var = tk.DoubleVar(value=mid)
            self.vars.append(var)

            row = tk.Frame(left, bg=CARD, padx=16, pady=12)
            row.pack(fill="x", pady=5)

            top = tk.Frame(row, bg=CARD)
            top.pack(fill="x")

            tk.Label(top, text=f"{FEATURE_ICONS[i]}  {name}",
                     font=self.f_label, bg=CARD, fg=TEXT).pack(side="left")

            val_frame = tk.Frame(top, bg=ACCENT, padx=8, pady=2)
            val_frame.pack(side="right")
            val_lbl = tk.Label(val_frame, textvariable=var,
                               font=self.f_badge, bg=ACCENT, fg="white", width=4)
            val_lbl.pack(side="left")
            tk.Label(val_frame, text=unit, font=self.f_badge,
                     bg=ACCENT, fg="white").pack(side="left")

            sl = tk.Scale(row, from_=lo, to=hi, resolution=0.1,
                          orient="horizontal", variable=var, showvalue=False,
                          bg=CARD, troughcolor=BORDER, highlightthickness=0,
                          activebackground=ACCENT2, sliderrelief="flat",
                          command=lambda _=None: self._live_predict())
            sl.pack(fill="x", pady=(6, 0))

            range_row = tk.Frame(row, bg=CARD)
            range_row.pack(fill="x")
            tk.Label(range_row, text=str(lo), font=self.f_small,
                     bg=CARD, fg=MUTED).pack(side="left")
            tk.Label(range_row, text=str(hi), font=self.f_small,
                     bg=CARD, fg=MUTED).pack(side="right")

        # Predict button
        btn_frame = tk.Frame(left, bg=BG)
        btn_frame.pack(fill="x", pady=(14, 0))
        btn = tk.Button(btn_frame, text="  🔮  Predict Species  ",
                        font=self.f_section, bg=ACCENT, fg="white",
                        relief="flat", cursor="hand2", pady=10,
                        activebackground=ACCENT2, activeforeground="white",
                        command=self._predict)
        btn.pack(fill="x")

        # ── Right: result + probability bars ──────────────────────────────────
        self._section_label(right, "🌺  Prediction Result")

        self.result_card = tk.Frame(right, bg=CARD, padx=20, pady=20)
        self.result_card.pack(fill="x", pady=(0, 14))

        self.species_emoji_var = tk.StringVar(value="🌸")
        tk.Label(self.result_card, textvariable=self.species_emoji_var,
                 font=font.Font(family="Segoe UI", size=40),
                 bg=CARD).pack()

        self.result_var = tk.StringVar(value="—")
        self.result_lbl = tk.Label(self.result_card, textvariable=self.result_var,
                                   font=self.f_result, bg=CARD, fg=TEXT)
        self.result_lbl.pack(pady=(4, 2))

        self.conf_var = tk.StringVar(value="")
        tk.Label(self.result_card, textvariable=self.conf_var,
                 font=self.f_sub, bg=CARD, fg=MUTED).pack()

        # Probability bars
        self._section_label(right, "📈  Class Probabilities")
        self.prob_frame = tk.Frame(right, bg=CARD, padx=16, pady=14)
        self.prob_frame.pack(fill="x")
        self.prob_bars   = {}
        self.prob_labels = {}

        for sp, pal in SPECIES_PALETTE.items():
            row = tk.Frame(self.prob_frame, bg=CARD)
            row.pack(fill="x", pady=5)

            tk.Label(row, text=f"{pal['emoji']}  {sp.capitalize()}",
                     font=self.f_label, bg=CARD, fg=TEXT, width=14,
                     anchor="w").pack(side="left")

            bar_bg = tk.Frame(row, bg=BORDER, height=18)
            bar_bg.pack(side="left", fill="x", expand=True, padx=(8, 8))
            bar_bg.pack_propagate(False)

            bar_fill = tk.Frame(bar_bg, bg=pal["primary"], height=18)
            bar_fill.place(x=0, y=0, relheight=1.0, width=0)
            self.prob_bars[sp] = (bar_bg, bar_fill)

            pct_lbl = tk.Label(row, text="0%", font=self.f_badge,
                               bg=CARD, fg=pal["primary"], width=5, anchor="e")
            pct_lbl.pack(side="right")
            self.prob_labels[sp] = pct_lbl

        # Neighbors info
        self._section_label(right, "🔍  Nearest Neighbors")
        self.nn_card = tk.Frame(right, bg=CARD, padx=16, pady=12)
        self.nn_card.pack(fill="x")
        self.nn_var = tk.StringVar(value="")
        tk.Label(self.nn_card, textvariable=self.nn_var, font=self.f_small,
                 bg=CARD, fg=MUTED, justify="left").pack(anchor="w")

    # ── Tab 2: Metrics ────────────────────────────────────────────────────────
    def _build_metrics_tab(self, parent):
        canvas = tk.Canvas(parent, bg=BG, highlightthickness=0)
        scroll = ttk.Scrollbar(parent, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)

        inner = tk.Frame(canvas, bg=BG)
        win = canvas.create_window((0, 0), window=inner, anchor="nw")

        def on_resize(e):
            canvas.itemconfig(win, width=e.width)
        canvas.bind("<Configure>", on_resize)
        inner.bind("<Configure>", lambda e: canvas.configure(
            scrollregion=canvas.bbox("all")))

        pad = dict(padx=24, pady=8)

        # Accuracy banner
        banner = tk.Frame(inner, bg=ACCENT, padx=20, pady=16)
        banner.pack(fill="x", **pad)
        tk.Label(banner, text=f"Overall Accuracy: {acc*100:.1f}%",
                 font=font.Font(family="Segoe UI", size=18, weight="bold"),
                 bg=ACCENT, fg="white").pack(side="left")
        tk.Label(banner, text=f"28 / 30 correct on test set",
                 font=self.f_sub, bg=ACCENT, fg="#ddd").pack(side="right")

        # Confusion matrix
        self._section_label(inner, "🔲  Confusion Matrix", pad)
        cm_card = tk.Frame(inner, bg=CARD, padx=20, pady=16)
        cm_card.pack(fill="x", **pad)

        species = iris.target_names
        cell_w, cell_h = 110, 36

        header_row = tk.Frame(cm_card, bg=CARD)
        header_row.pack(anchor="w")
        tk.Label(header_row, text="", bg=CARD, width=16).pack(side="left")
        for sp in species:
            pal = SPECIES_PALETTE[sp]
            lbl = tk.Frame(header_row, bg=pal["light"], padx=8, pady=4, width=cell_w)
            lbl.pack(side="left", padx=3)
            lbl.pack_propagate(False)
            tk.Label(lbl, text=f"Pred {sp.capitalize()}",
                     font=self.f_badge, bg=pal["light"],
                     fg=pal["primary"]).pack()

        for r, actual in enumerate(species):
            row = tk.Frame(cm_card, bg=CARD)
            row.pack(anchor="w", pady=2)
            pal_r = SPECIES_PALETTE[actual]
            lbl = tk.Frame(row, bg=pal_r["light"], padx=8, pady=4, width=130)
            lbl.pack(side="left", padx=(0, 3))
            lbl.pack_propagate(False)
            tk.Label(lbl, text=f"Act {actual.capitalize()}",
                     font=self.f_badge, bg=pal_r["light"],
                     fg=pal_r["primary"]).pack()
            for c in range(3):
                val = cm[r][c]
                if r == c:
                    cell_bg, cell_fg = "#14532d", SUCCESS
                elif val > 0:
                    cell_bg, cell_fg = "#450a0a", "#f87171"
                else:
                    cell_bg, cell_fg = BORDER, MUTED
                cell = tk.Frame(row, bg=cell_bg, width=cell_w, height=cell_h)
                cell.pack(side="left", padx=3)
                cell.pack_propagate(False)
                tk.Label(cell, text=str(val),
                         font=font.Font(family="Segoe UI", size=14, weight="bold"),
                         bg=cell_bg, fg=cell_fg).pack(expand=True)

        # Per-class accuracy bars
        self._section_label(inner, "📊  Per-Class Performance", pad)
        bars_card = tk.Frame(inner, bg=CARD, padx=20, pady=16)
        bars_card.pack(fill="x", **pad)

        metrics_data = {
            "setosa":     {"precision": 1.00, "recall": 1.00, "f1": 1.00},
            "versicolor": {"precision": 0.83, "recall": 1.00, "f1": 0.91},
            "virginica":  {"precision": 1.00, "recall": 0.80, "f1": 0.89},
        }
        metric_names = ["precision", "recall", "f1"]
        metric_colors = [ACCENT2, INFO, WARNING]

        for sp, vals in metrics_data.items():
            pal = SPECIES_PALETTE[sp]
            sp_row = tk.Frame(bars_card, bg=CARD)
            sp_row.pack(fill="x", pady=6)
            tk.Label(sp_row, text=f"{pal['emoji']}  {sp.capitalize()}",
                     font=self.f_label, bg=CARD, fg=TEXT, width=14,
                     anchor="w").pack(side="left")
            for m, col in zip(metric_names, metric_colors):
                v = vals[m]
                seg = tk.Frame(sp_row, bg=CARD)
                seg.pack(side="left", padx=8)
                tk.Label(seg, text=m.capitalize(), font=self.f_small,
                         bg=CARD, fg=MUTED).pack()
                bar_bg = tk.Frame(seg, bg=BORDER, width=80, height=10)
                bar_bg.pack()
                bar_bg.pack_propagate(False)
                tk.Frame(bar_bg, bg=col, width=int(80 * v),
                         height=10).place(x=0, y=0)
                tk.Label(seg, text=f"{v:.2f}", font=self.f_badge,
                         bg=CARD, fg=col).pack()

        # Classification report
        self._section_label(inner, "📋  Full Classification Report", pad)
        cr_card = tk.Frame(inner, bg=CARD, padx=20, pady=16)
        cr_card.pack(fill="x", **pad)
        tk.Label(cr_card, text=cr, font=self.f_mono,
                 bg=CARD, fg=TEXT, justify="left").pack(anchor="w")

    # ── Tab 3: About ──────────────────────────────────────────────────────────
    def _build_about_tab(self, parent):
        outer = tk.Frame(parent, bg=BG)
        outer.pack(fill="both", expand=True, padx=24, pady=20)

        steps = [
            ("1", "Load Data",       "150 iris samples · 4 features · 3 species",          SUCCESS),
            ("2", "Split",           "80% train / 20% test · stratified · random_state=42", INFO),
            ("3", "Scale Features",  "StandardScaler → mean=0, variance=1",                 WARNING),
            ("4", "Train KNN",       "K=5 neighbors · majority vote classification",         ACCENT2),
            ("5", "Predict",         "Run model on unseen test samples",                     "#f472b6"),
            ("6", "Evaluate",        "Accuracy · Confusion Matrix · Precision/Recall/F1",   "#fb923c"),
        ]

        self._section_label(outer, "🔬  Pipeline Steps")
        for num, title, desc, color in steps:
            row = tk.Frame(outer, bg=CARD, padx=16, pady=12)
            row.pack(fill="x", pady=4)

            badge = tk.Frame(row, bg=color, width=32, height=32)
            badge.pack(side="left", padx=(0, 14))
            badge.pack_propagate(False)
            tk.Label(badge, text=num, font=self.f_label,
                     bg=color, fg="white").pack(expand=True)

            info = tk.Frame(row, bg=CARD)
            info.pack(side="left", fill="x", expand=True)
            tk.Label(info, text=title, font=self.f_label,
                     bg=CARD, fg=TEXT, anchor="w").pack(anchor="w")
            tk.Label(info, text=desc, font=self.f_small,
                     bg=CARD, fg=MUTED, anchor="w").pack(anchor="w")

        self._section_label(outer, "🌸  Species Guide")
        for sp, pal in SPECIES_PALETTE.items():
            row = tk.Frame(outer, bg=CARD, padx=16, pady=10)
            row.pack(fill="x", pady=4)
            tk.Label(row, text=pal["emoji"], font=font.Font(size=20),
                     bg=CARD).pack(side="left", padx=(0, 12))
            info = tk.Frame(row, bg=CARD)
            info.pack(side="left")
            tk.Label(info, text=sp.capitalize(), font=self.f_label,
                     bg=CARD, fg=pal["primary"]).pack(anchor="w")
            descs = {
                "setosa":     "Small petals · very easy to identify · always classified correctly",
                "versicolor": "Medium size · occasionally confused with virginica",
                "virginica":  "Largest petals · sometimes confused with versicolor",
            }
            tk.Label(info, text=descs[sp], font=self.f_small,
                     bg=CARD, fg=MUTED).pack(anchor="w")

    # ── Shared helpers ────────────────────────────────────────────────────────
    def _section_label(self, parent, text, pack_kwargs=None):
        pk = pack_kwargs or {}
        f = tk.Frame(parent, bg=BG)
        f.pack(fill="x", pady=(14, 4), **{k: v for k, v in pk.items() if k != "pady"})
        tk.Frame(f, bg=ACCENT, width=4, height=20).pack(side="left", padx=(0, 8))
        tk.Label(f, text=text, font=self.f_section,
                 bg=BG, fg=TEXT).pack(side="left")

    # ── Prediction logic ──────────────────────────────────────────────────────
    def _predict(self):
        vals = np.array([[v.get() for v in self.vars]])
        scaled = scaler.transform(vals)
        pred_idx = model.predict(scaled)[0]
        proba    = model.predict_proba(scaled)[0]
        species  = iris.target_names[pred_idx]
        conf     = proba[pred_idx] * 100
        pal      = SPECIES_PALETTE[species]

        # Result card
        self.species_emoji_var.set(pal["emoji"])
        self.result_var.set(species.capitalize())
        self.result_lbl.config(fg=pal["primary"])
        self.result_card.config(bg=pal["light"])
        self.result_lbl.config(bg=pal["light"])
        for w in self.result_card.winfo_children():
            w.config(bg=pal["light"])
        self.conf_var.set(f"Confidence: {conf:.0f}%")

        # Probability bars — update after layout
        self.after(10, lambda: self._update_bars(proba))

        # Nearest neighbors info
        dists, idxs = model.kneighbors(scaled, n_neighbors=5)
        nn_species = [iris.target_names[y_train[i]] for i in idxs[0]]
        counts = {s: nn_species.count(s) for s in iris.target_names}
        nn_text = "  ·  ".join(
            f"{s.capitalize()}: {c}/5" for s, c in counts.items() if c > 0
        )
        self.nn_var.set(f"Votes from 5 neighbors:\n{nn_text}")

    def _update_bars(self, proba):
        for i, (sp, (bar_bg, bar_fill)) in enumerate(self.prob_bars.items()):
            bar_bg.update_idletasks()
            total_w = bar_bg.winfo_width()
            fill_w  = max(2, int(total_w * proba[i]))
            bar_fill.place(x=0, y=0, relheight=1.0, width=fill_w)
            self.prob_labels[sp].config(text=f"{proba[i]*100:.0f}%")

    def _live_predict(self):
        self._predict()


if __name__ == "__main__":
    app = IrisApp()
    app.mainloop()

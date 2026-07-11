import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

BGL_FILE = "BGL/BGL_log_templates.csv"
HDFS_FILE = "HDFS/HDFS_log_templates.csv"

def calc_r2(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1 - (ss_res / ss_tot)


def compute_zipf_metric(df, name):
    ranked = df.sort_values("Occurrences", ascending=False).reset_index(drop=True)
    ranked["Rank"] = ranked.index + 1
    max_freq = ranked["Occurrences"].max()
    ranked["Zipf_Theoretical"] = max_freq / ranked["Rank"]

    log_emp = np.log10(ranked["Occurrences"].values)
    log_theo = np.log10(ranked["Zipf_Theoretical"].values)
    r2 = calc_r2(log_emp, log_theo)
    return ranked, r2

def truncate(text, max_len=55):
    return text if len(text) <= max_len else text[:max_len] + "…"

df_bgl = pd.read_csv(BGL_FILE)
df_hdfs = pd.read_csv(HDFS_FILE)

ranked_bgl, r2_bgl = compute_zipf_metric(df_bgl, "BGL")
ranked_hdfs, r2_hdfs = compute_zipf_metric(df_hdfs, "HDFS")

fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(18, 14))

# ── Top-20 BGL ──
top_bgl = ranked_bgl.head(20).sort_values("Occurrences", ascending=True)
ax1.barh(range(20), top_bgl["Occurrences"], color="#2a78d6", height=0.6)
ax1.set_xscale("log")
ax1.set_yticks(range(20))
ax1.set_yticklabels([truncate(t) for t in top_bgl["EventTemplate"]], fontsize=8)
ax1.set_xlabel("Ocurrencias (log₁₀)")
ax1.set_title("Top-20 plantillas — BGL", fontweight="bold")

# ── Top-20 HDFS ──
top_hdfs = ranked_hdfs.head(20).sort_values("Occurrences", ascending=True)
ax2.barh(range(20), top_hdfs["Occurrences"], color="#e8860c", height=0.6)
ax2.set_xscale("log")
ax2.set_yticks(range(20))
ax2.set_yticklabels([truncate(t) for t in top_hdfs["EventTemplate"]], fontsize=8)
ax2.set_xlabel("Ocurrencias (log₁₀)")
ax2.set_title("Top-20 plantillas — HDFS", fontweight="bold")

# ── Zipf BGL ──
ax3.loglog(ranked_bgl["Rank"], ranked_bgl["Occurrences"], marker="o",
           markersize=3, linestyle="-", color="#2a78d6", linewidth=1.5, alpha=0.8,
           label="Datos empíricos (BGL)")
ax3.loglog(ranked_bgl["Rank"], ranked_bgl["Zipf_Theoretical"],
           linestyle="--", color="red", linewidth=1.5, label="Zipf teórico (1/r)")
ax3.set_title(f"Validación Zipf — BGL (R² = {r2_bgl:.4f})", fontweight="bold")
ax3.set_xlabel("Rango (r)")
ax3.set_ylabel("Frecuencia (Ocurrencias)")
ax3.grid(True, which="both", ls="--", alpha=0.4)
ax3.legend()

# ── Zipf HDFS ──
ax4.loglog(ranked_hdfs["Rank"], ranked_hdfs["Occurrences"], marker="o",
           markersize=3, linestyle="-", color="#e8860c", linewidth=1.5, alpha=0.8,
           label="Datos empíricos (HDFS)")
ax4.loglog(ranked_hdfs["Rank"], ranked_hdfs["Zipf_Theoretical"],
           linestyle="--", color="red", linewidth=1.5, label="Zipf teórico (1/r)")
ax4.set_title(f"Validación Zipf — HDFS (R² = {r2_hdfs:.4f})", fontweight="bold")
ax4.set_xlabel("Rango (r)")
ax4.set_ylabel("Frecuencia (Ocurrencias)")
ax4.grid(True, which="both", ls="--", alpha=0.4)
ax4.legend()

fig.suptitle("Comparativa: Top-20 plantillas y Validación de la Ley de Zipf",
             fontsize=14, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig("zipf_validation.png", dpi=300, bbox_inches="tight")
plt.close()

print(f"BGL  — R² (log-log) = {r2_bgl:.4f}  |  Plantillas únicas: {len(ranked_bgl)}")
print(f"HDFS — R² (log-log) = {r2_hdfs:.4f}  |  Plantillas únicas: {len(ranked_hdfs)}")
print("Imagen guardada: zipf_validation.png")

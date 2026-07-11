import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

BGL_FILE = "BGL/BGL_log_templates.csv"
HDFS_FILE = "HDFS/HDFS_log_templates.csv"

df_bgl = pd.read_csv(BGL_FILE)
df_hdfs = pd.read_csv(HDFS_FILE)

top_bgl = df_bgl.nlargest(20, "Occurrences").sort_values("Occurrences", ascending=True)
top_hdfs = df_hdfs.nlargest(20, "Occurrences").sort_values("Occurrences", ascending=True)

def truncate(text, max_len=55):
    return text if len(text) <= max_len else text[:max_len] + "…"


fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8))

ax1.barh(range(20), top_bgl["Occurrences"], color="#2a78d6", height=0.6)
ax1.set_xscale("log")
ax1.set_yticks(range(20))
ax1.set_yticklabels([truncate(t) for t in top_bgl["EventTemplate"]], fontsize=8)
ax1.set_xlabel("Ocurrencias (log₁₀)")
ax1.set_title("Top-20 plantillas — BGL", fontweight="bold")
ax1.xaxis.set_major_formatter(ticker.FuncFormatter(
    lambda x, _: f"{x/1e6:.1f}M" if x >= 1e6 else f"{x/1e3:.0f}k"))

ax2.barh(range(20), top_hdfs["Occurrences"], color="#e8860c", height=0.6)
ax2.set_xscale("log")
ax2.set_yticks(range(20))
ax2.set_yticklabels([truncate(t) for t in top_hdfs["EventTemplate"]], fontsize=8)
ax2.set_xlabel("Ocurrencias (log₁₀)")
ax2.set_title("Top-20 plantillas — HDFS", fontweight="bold")
ax2.xaxis.set_major_formatter(ticker.FuncFormatter(
    lambda x, _: f"{x/1e6:.1f}M" if x >= 1e6 else f"{x/1e3:.0f}k"))

fig.suptitle("Comparativa: Top-20 plantillas más frecuentes", fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig("top_20_plantillas_comparativa.png", dpi=300, bbox_inches="tight")
plt.close()
print("Imagen guardada: top_20_plantillas_comparativa.png")

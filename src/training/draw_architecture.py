"""Draw reports/figures/architecture.png (system architecture as implemented)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from src.config import FIGURES_DIR


def box(ax, x, y, w, h, title, body, fc, ec):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.015", fc=fc, ec=ec, lw=1.4))
    ax.text(x + w / 2, y + h - 0.022, title, ha="center", va="top", fontsize=9.5, weight="bold", color="#1d1d3a")
    ax.text(x + w / 2, y + (h - 0.03) / 2, body, ha="center", va="center", fontsize=7.2, color="#333", linespacing=1.35)


def arrow(ax, x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color="#555", lw=1.2))


def main():
    fig, ax = plt.subplots(figsize=(13, 9.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.5, 0.985, "AI Auto Censor Screening & Kids-Safe Streaming - implemented architecture", ha="center",
            va="top", fontsize=14, weight="bold")
    # users
    for x, t, b in ((0.08, "Producer / Studio", "uploads movie & re-edits"), (0.4, "Censor Officer", "reviews, overrides, certifies"),
                    (0.72, "Viewer (Parent)", "watches with Kids-Safe")):
        box(ax, x, 0.875, 0.2, 0.07, t, b, "#efeae4", "#9b8f80")
    # presentation
    ax.add_patch(FancyBboxPatch((0.03, 0.70), 0.94, 0.15, boxstyle="round,pad=0.005", fc="#e3f3ea", ec="#3c8d5f", lw=1.5))
    ax.text(0.04, 0.705, "Presentation - Streamlit (local / Streamlit Cloud / EC2)", fontsize=8.5, weight="bold", color="#2d6a47")
    box(ax, 0.06, 0.735, 0.42, 0.105, "Censor Studio + Review dashboard",
        "upload · progress · timeline · approve / dismiss / re-label\ncut list · revalidate re-edit · certificate PDF · audit log\nDashboard · Insights · Model performance", "white", "#3c8d5f")
    box(ax, 0.52, 0.735, 0.42, 0.105, "Kids-Safe Streaming Player",
        "HTML5 <video> + JS reads the JSON manifest\nmute words · blur scenes · skip (Kids / Teens profile)\nno re-encoding of the original file", "white", "#3c8d5f")
    for x1, x2 in ((0.18, 0.2), (0.5, 0.3), (0.82, 0.72)):
        arrow(ax, x1, 0.875, x2, 0.842)
    # AI layer
    ax.add_patch(FancyBboxPatch((0.03, 0.25), 0.94, 0.43, boxstyle="round,pad=0.005", fc="#ebeaf8", ec="#6b63c4", lw=1.5))
    ax.text(0.04, 0.255, "AI processing - LangChain multi-agent pipeline (shared state, Runnables + Tools)", fontsize=8.5,
            weight="bold", color="#4b45a0")
    box(ax, 0.06, 0.595, 0.88, 0.07, "Preprocessing tool", "FFmpeg mono 16 kHz WAV · OpenCV 1 fps frames · PySceneDetect scenes · perceptual hash + loudness fingerprint", "white", "#6b63c4")
    box(ax, 0.36, 0.505, 0.28, 0.07, "Orchestrator (LangChain)", "RunnableParallel(audio, vision) → verify → score → certify", "#d9d6f5", "#6b63c4")
    arrow(ax, 0.5, 0.595, 0.5, 0.575)
    agents = [
        ("Audio Agent", "faster-whisper (word ts)\nXLM-R / TF-IDF toxicity\nEN·TA·HI word list", "DL tool"),
        ("Vision Agent", "MobileNetV3+BiLSTM (RLVS)\nYOLO11n weapons · YOLO26s\nMarqo NSFW · NudeNet · CLIP", "DL tool"),
        ("Context Verifier", "Groq LLM (dialogue)\nGroq vision LLM (frames)\nflagged parts only", "LLM agent"),
        ("Scoring Agent", "w × conf × duration × freq\n→ U / UA / A / Cuts", "rules"),
        ("Certification Agent", "verdict reasoning\ncut list · report\n(template fallback)", "LLM agent"),
    ]
    for i, (t, b, tag) in enumerate(agents):
        x = 0.055 + i * 0.182
        box(ax, x, 0.3, 0.165, 0.15, t, b, "white", "#6b63c4")
        ax.text(x + 0.0825, 0.308, tag, ha="center", fontsize=7, style="italic", color="#4b45a0")
        arrow(ax, 0.5, 0.505, x + 0.0825, 0.452)
    # data
    ax.add_patch(FancyBboxPatch((0.03, 0.12), 0.94, 0.115, boxstyle="round,pad=0.005", fc="#fbeedd", ec="#b07a3a", lw=1.5))
    ax.text(0.04, 0.125, "Data layer (AWS when configured, local fallback otherwise)", fontsize=8.5, weight="bold", color="#8a5a22")
    box(ax, 0.06, 0.15, 0.42, 0.075, "S3 (or ./storage)", "raw/ · audio/ · frames/ · reports/ · manifests/ · certificates/", "white", "#b07a3a")
    box(ax, 0.52, 0.15, 0.42, 0.075, "RDS PostgreSQL (or SQLite)", "movies · segments · decisions (audit log) · certificates", "white", "#b07a3a")
    arrow(ax, 0.5, 0.25, 0.5, 0.227)
    # outputs
    for i, (t, b) in enumerate((("Certificate PDF", "U / UA / A · SHA-256 + HMAC · QR"), ("Cut list → Revalidation", "only changed seconds re-analysed"),
                                ("Kids-Safe manifest", "start · end · mute / blur / skip"))):
        box(ax, 0.06 + i * 0.3, 0.02, 0.28, 0.075, t, b, "#e8f3e1", "#5b8a3c")
    fig.savefig(FIGURES_DIR / "architecture.png", dpi=130, bbox_inches="tight")


if __name__ == "__main__":
    main()

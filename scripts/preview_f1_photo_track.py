"""Preview the F1-photo geometry track.

Run from project root after replacing lemans_rl/envs/track.py:
    python scripts/preview_f1_photo_track.py
"""

import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

from lemans_rl.envs.track import LeMansTrack


def main():
    track = LeMansTrack()
    fig, ax = plt.subplots(figsize=(16, 9))

    # Draw road surface from generated polygons.
    for poly in track.road_polygons[:: max(1, len(track.road_polygons) // 600)]:
        ax.add_patch(Polygon(poly, closed=True, facecolor="#2d2f33", edgecolor="none", alpha=0.85))

    pts = track.points
    ax.plot(pts[:, 0], pts[:, 1], color="#1f77b4", linewidth=1.2, label="centerline")
    ax.scatter([track.start_pos[0]], [track.start_pos[1]], s=110, color="green", label="start/finish")

    # Percent markers.
    for pct in range(0, 100, 10):
        p = track.point_at_progress_m(track.length_m * pct / 100.0)
        ax.scatter([p[0]], [p[1]], color="orange", s=28)
        ax.text(p[0] + 20, p[1] + 20, f"{pct}%", fontsize=10)

    ax.set_title(f"F1 photo geometry track | length={track.length_m:.0f}m | width={track.width_m:.1f}m")
    ax.set_aspect("equal", adjustable="box")
    ax.invert_yaxis()
    ax.legend()
    ax.grid(alpha=0.15)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()

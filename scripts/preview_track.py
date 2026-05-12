"""Genera una imagen del mapa V5: centerline, tiles, checkpoints y salida."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection

from lemans_rl.envs.track import LeMansTrack


if __name__ == "__main__":
    track = LeMansTrack()
    pts = track.points

    out = Path("assets/lemans_v5_tiles_preview.png")
    out.parent.mkdir(exist_ok=True)

    fig, ax = plt.subplots(figsize=(11, 7))

    # Dibujar una muestra de tiles para comprobar que no son esquinas raras.
    polys = [poly for i, poly in enumerate(track.road_polygons) if i % 3 == 0]
    pc = PolyCollection(polys, facecolor="#3d3d45", edgecolor="#62626a", linewidth=0.15, alpha=0.85)
    ax.add_collection(pc)

    ax.plot(pts[:, 0], pts[:, 1], "-", linewidth=1.2, color="#1f77b4", label="línea central suave")
    ax.scatter([track.start_pos[0]], [track.start_pos[1]], c="green", s=90, label="Salida/meta en recta")

    for frac in [i / 10 for i in range(10)]:
        p = track.point_at_progress_m(track.length_m * frac)
        ax.text(p[0], p[1], f"{int(frac * 100)}%", fontsize=9, color="black")

    for frac in [i / 64 for i in range(1, 64, 8)]:
        p = track.point_at_progress_m(track.length_m * frac)
        ax.scatter([p[0]], [p[1]], c="orange", s=18)

    ax.invert_yaxis()
    ax.axis("equal")
    ax.set_title("Le Mans RL V5 - smooth tiles track")
    ax.legend()
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    print(f"Preview guardado en: {out}")
    print(f"Longitud: {track.length_m:.1f} m | puntos: {len(track.points)} | tiles: {track.num_tiles} | ancho: {track.width_m} m")

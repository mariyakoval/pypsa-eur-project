"""plotting.py - shared map and animation helpers (consistent figure style for the deck)."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import matplotlib.animation as animation

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "font.size": 10, "axes.titlesize": 11})


def draw_map(ax, grid, nodes, node_val=None, edge_val=None, node_cmap="RdBu_r", edge_cmap="viridis",
             node_norm=None, edge_norm=None, node_size=35, edge_width=1.3, highlight=None, edge_mask=None):
    """Grid on lon/lat axes. Colours nodes and/or edges by value; `highlight` = node indices drawn as stars."""
    pos = nodes.loc[grid.zone, ["lon", "lat"]].values
    segs = np.stack([pos[grid.u], pos[grid.v]], axis=1)
    if edge_val is None:
        lc = LineCollection(segs, colors="0.65", linewidths=edge_width * 0.7, zorder=1)
    else:
        lc = LineCollection(segs, array=np.asarray(edge_val, float), cmap=edge_cmap, norm=edge_norm,
                            linewidths=edge_width, zorder=1)
    ax.add_collection(lc)
    sc = ax.scatter(pos[:, 0], pos[:, 1], c="0.3" if node_val is None else node_val, cmap=node_cmap,
                    norm=node_norm, s=node_size, edgecolor="k", linewidth=0.3, zorder=3)
    if highlight is not None:
        h = np.atleast_1d(highlight)
        ax.scatter(pos[h, 0], pos[h, 1], marker="*", s=240, c="gold", edgecolor="k", zorder=4)
    ax.set_aspect(1 / np.cos(np.deg2rad(50)))
    ax.autoscale(); ax.grid(False); ax.set_xticks([]); ax.set_yticks([])
    for sp_ in ax.spines.values():
        sp_.set_visible(False)
    return lc, sc


def animate_response(path, grid, nodes, t, omega, M, highlight=None, title="", fps=15, every=2, vmax_Hz=None):
    """GIF of node frequency deviation from the centre of inertia (Hz) on the map."""
    coi = omega @ M / M.sum()
    dev = (omega - coi[:, None]) / (2 * np.pi)
    vmax = vmax_Hz or float(np.percentile(np.abs(dev), 99.5))
    norm = plt.Normalize(-vmax, vmax)
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    lc, sc = draw_map(ax, grid, nodes, node_val=dev[0], node_norm=norm, highlight=highlight)
    cb = fig.colorbar(sc, ax=ax, shrink=0.7); cb.set_label("frequency deviation from COI [Hz]")
    ttl = ax.set_title(title)
    frames = range(0, len(t), every)

    def upd(k):
        sc.set_array(dev[k]); ttl.set_text(f"{title}   t = {t[k]:.2f} s"); return sc, ttl

    anim = animation.FuncAnimation(fig, upd, frames=frames, blit=False)
    anim.save(path, writer=animation.PillowWriter(fps=fps), dpi=65)
    plt.close(fig)
    return path

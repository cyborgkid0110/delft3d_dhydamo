"""Report figures of the White Oak Bayou watershed and its 2D mesh (no submodel boundaries).

Usage: python plot_wob_overview.py [--data DIR] [--figs overview mesh sub1]
Writes <DIR>/figures/wob_overview.png (terrain + 1D network), wob_mesh.png (cell size + zooms) and
sub1_mesh.png (same for the final mesh of submodels/sub1).
"""
import argparse, os
import numpy as np, geopandas as gpd, rasterio, matplotlib
from rasterio.features import geometry_mask
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib import patheffects
from matplotlib.ticker import NullFormatter
from matplotlib.colors import LogNorm, LightSource
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from plot_mesh import load_mesh, face_area

DOWNTOWN = (951008, 4219020)  # Downtown Houston (29.7604 N, 95.3698 W) in EPSG:32140
CHANNEL_LABELS = {  # name: (label offset in m)
    "White Oak Bayou": (0, 900), "Little White Oak Bayou": (900, 0), "Cole Creek": (0, 700),
    "Vogel Creek": (0, 700), "Turkey Gulley": (0, -700),
}
ZOOMS = {  # label: (cx, cy, half-width, title)
    "b": (946300, 4223300, 200, "AOI streets: road 4 m, block 8 m"),
    "c": (948080, 4220700, 300, "White Oak Bayou: channel left open"),
    "d": (946500, 4224800, 300, "AOI edge: 8 m to 16 m"),
    "e": (938500, 4226600, 2000, "Outer bands: 24 to 48 m"),
}
SUB1_ZOOMS = {
    "b": (934450, 4225950, 200, "Streets: road 4 m, block 16 m"),
    "c": (936050, 4226150, 250, "Cole Creek: channel left open"),
    "d": (931900, 4230400, 300, "Freeway ramps"),
    "e": (935225, 4227425, 75, "Merged cell pairs (quads)"),
}
COL = {"road": "#f4c27a", "block": "#e3eedb", "channel": "#9fc5e8"}


def scalebar(ax, x0, y0, km, color="k"):
    ax.plot([x0, x0 + km * 1000], [y0, y0], color=color, lw=3, solid_capstyle="butt")
    ax.text(x0 + km * 500, y0 + 250, f"{km} km", ha="center", va="bottom", fontsize=9, color=color)


def north_arrow(ax, x, y, color="k"):
    ax.annotate("N", xy=(x, y), xytext=(x, y - 1500), ha="center", va="center", fontsize=12, weight="bold",
                color=color, arrowprops=dict(arrowstyle="-|>", color=color, lw=1.5))


def km_axes(ax):
    ax.set_aspect("equal")
    ax.xaxis.set_major_formatter(lambda v, _: f"{v / 1000:.0f}")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v / 1000:.0f}")
    ax.set_xlabel("Easting [km], EPSG:32140", fontsize=9); ax.set_ylabel("Northing [km]", fontsize=9)
    ax.tick_params(labelsize=8)


def read_dem(path, bounds, res):
    with rasterio.open(path) as d:
        w = rasterio.windows.from_bounds(*bounds, transform=d.transform)
        shape = (int(w.height * d.res[1] / res), int(w.width * d.res[0] / res))
        z = d.read(1, window=w, out_shape=shape, boundless=True, fill_value=d.nodata).astype(float)
        z[z == d.nodata] = np.nan
        tr = rasterio.windows.transform(w, d.transform) * rasterio.Affine.scale(w.width / shape[1], w.height / shape[0])
    return z, tr


def plot_overview(D, out, reg):
    pad = 1500
    x0, y0, x1, y1 = reg.total_bounds
    bounds = (x0 - pad, y0 - pad, x1 + pad, y1 + pad)
    z, tr = read_dem(D + "output/rasters/dem_32140.tif", bounds, 10)
    ext = (bounds[0], bounds[2], bounds[1], bounds[3])
    inside = ~geometry_mask(reg.geometry, z.shape, tr)
    zf = np.where(np.isnan(z), np.nanmedian(z), z)
    hs = LightSource(azdeg=315, altdeg=40).hillshade(zf, vert_exag=6, dx=10, dy=10)

    hob = gpd.read_file(D + "output/template.gpkg", layer="hydroobject")
    chan = hob[hob.linetype.str.startswith("Offroad Channel")]
    culv = hob[hob.linetype.isin(["Culvert", "Crossculvert"])]
    pipes = hob.drop(chan.index.union(culv.index))
    od = gpd.read_file(D + "Stormdrain.gpkg", layer="open_drains")
    ponds = gpd.read_file(D + "Stormdrain.gpkg", layer="detention_ponds")
    ws = gpd.read_file(D + "Topography.gpkg", layer="watersheds")

    fig, ax = plt.subplots(figsize=(15, 11))
    ax.imshow(hs, extent=ext, cmap="gray", vmin=0, vmax=1, alpha=0.35, zorder=0)
    zin = np.where(inside, z, np.nan)
    im = ax.imshow(zin, extent=ext, cmap="terrain", vmin=5, vmax=45, alpha=0.75, zorder=1)
    ax.imshow(np.where(inside, hs, np.nan), extent=ext, cmap="gray", vmin=0, vmax=1, alpha=0.3, zorder=2)
    pipes.plot(ax=ax, color="#4a4a4a", lw=0.25, zorder=3)
    culv.plot(ax=ax, color="#d62728", lw=1.0, zorder=5)
    ponds.plot(ax=ax, color="#7fd3f0", ec="#1f5fa8", lw=0.6, zorder=4)
    chan.plot(ax=ax, color="#0b4fa3", lw=1.8, zorder=6)
    reg.boundary.plot(ax=ax, color="k", lw=1.6, zorder=7)
    ax.plot(*DOWNTOWN, marker="*", ms=16, color="gold", mec="k", zorder=8)
    ax.annotate("Downtown Houston", DOWNTOWN, xytext=(-14, 0), textcoords="offset points", ha="right",
                va="center", fontsize=9, weight="bold", zorder=8)
    for name, (dx, dy) in CHANNEL_LABELS.items():
        g = od[od.CHANNELNAME == name]
        if g.empty:
            continue
        p = g.union_all().representative_point() if hasattr(g, "union_all") else g.unary_union.representative_point()
        ax.annotate(name, (p.x, p.y), xytext=(p.x + dx, p.y + dy), fontsize=10, style="italic", weight="bold",
                    color="#0b3d7a", ha="center", zorder=9,
                    bbox=dict(boxstyle="round,pad=0.2", fc="w", ec="none", alpha=0.75))
    cb = fig.colorbar(im, ax=ax, shrink=0.55, pad=0.01, label="Ground elevation [m]")
    cb.ax.tick_params(labelsize=8)
    ax.legend(handles=[
        Line2D([], [], color="k", lw=1.6, label=f"Watershed boundary ({reg.area.sum() / 1e6:.0f} km²)"),
        Line2D([], [], color="#0b4fa3", lw=1.8, label=f"Open channels ({chan.length.sum() / 1000:.0f} km)"),
        Line2D([], [], color="#4a4a4a", lw=0.8, label=f"Storm sewers ({pipes.length.sum() / 1000:.0f} km)"),
        Line2D([], [], color="#d62728", lw=1.2, label=f"Culverts ({len(culv)})"),
        Patch(fc="#7fd3f0", ec="#1f5fa8", label=f"Detention ponds ({len(ponds)})"),
    ], loc="upper right", fontsize=9, framealpha=0.92)
    scalebar(ax, bounds[0] + 1000, bounds[1] + 500, 5)
    north_arrow(ax, bounds[0] + 1500, bounds[3] - 1200)
    ax.set_xlim(bounds[0], bounds[2]); ax.set_ylim(bounds[1], bounds[3]); km_axes(ax)
    ax.set_title("White Oak Bayou watershed, Houston (Texas): terrain and 1D drainage network", fontsize=13)

    # inset: watershed in the HCFCD watershed map
    ins = ax.inset_axes([0.01, 0.1, 0.25, 0.3])
    ws.plot(ax=ins, color="#eeeeee", ec="#888888", lw=0.5)
    ws[ws.WTSHNAME == "WHITE OAK BAYOU"].plot(ax=ins, color="#f2b8c6", ec="#888888", lw=0.5)
    reg.boundary.plot(ax=ins, color="k", lw=1)
    ins.plot(*DOWNTOWN, marker="*", ms=8, color="gold", mec="k")
    ins.set_xticks([]); ins.set_yticks([]); ins.set_aspect("equal")
    ins.set_title("Location among HCFCD watersheds", fontsize=8, pad=2)

    fig.savefig(out + "wob_overview.png", dpi=200, bbox_inches="tight"); plt.close(fig)
    print("saved", out + "wob_overview.png")


def fan_triangles(fn):
    """Split every face into a fan of triangles; returns triangles and the face index of each."""
    tris, owner = [], []
    nn = (fn >= 0).sum(1)
    for k in range(2, fn.shape[1]):
        m = nn > k
        tris.append(np.column_stack([fn[m, 0], fn[m, k - 1], fn[m, k]])); owner.append(np.flatnonzero(m))
    return np.vstack(tris), np.concatenate(owner)


def plot_mesh(D, png, reg, aoi, zooms, title, vmax=100, reg_label="Watershed boundary", scale_km=5):
    """Cell-size map of the mesh in D (a) + four zooms with mesh edges; aoi=None skips the AOI outline."""
    x, y, en, fn, fx, fy = load_mesh(D + "mesh2d_net.nc")
    gp = D + "mesh_boundaries.gpkg"
    faces = gpd.read_file(gp, layer="faces")
    chan = faces[faces.cls == "channel"]
    h = np.sqrt(face_area(x, y, fn) / 0.433)  # edge length of an equilateral triangle of the same area
    tris, owner = fan_triangles(fn)
    quad = (fn >= 0).sum(1) > 3  # cell pairs merged by the orthogonality post-processing

    x0, y0, x1, y1 = reg.total_bounds
    pad = 0.02 * max(x1 - x0, y1 - y0)
    top_h = 13.2 * (y1 - y0 + 2 * pad) / (x1 - x0 + 2 * pad)
    fig = plt.figure(figsize=(16, top_h + 4.9))
    gs = fig.add_gridspec(2, 4, height_ratios=[top_h, 3.6], hspace=0.1, wspace=0.08)
    ax = fig.add_subplot(gs[0, :])
    tp = ax.tripcolor(mtri.Triangulation(x, y, tris), facecolors=h[owner], cmap="viridis",
                      norm=LogNorm(vmin=4, vmax=vmax), edgecolors="none", antialiased=False, rasterized=True)
    chan.plot(ax=ax, color="#1f5fa8", lw=0)
    reg.boundary.plot(ax=ax, color="k", lw=1.2)
    if aoi is not None:
        aoi.boundary.plot(ax=ax, color="#ff4f9a", lw=1.5, ls="--")
    for lab, (cx, cy, r, _) in zooms.items():
        ax.add_patch(plt.Rectangle((cx - r, cy - r), 2 * r, 2 * r, fill=False, ec="w", lw=1.5))
        ax.annotate(f"({lab})", (cx + r, cy + r), xytext=(3, 3), textcoords="offset points", color="w",
                    fontsize=11, weight="bold", path_effects=[patheffects.withStroke(linewidth=2.5, foreground="k")])
    cb = fig.colorbar(tp, ax=ax, shrink=0.6, pad=0.01, label="Cell size (equivalent triangle edge) [m]")
    ticks = [t for t in (4, 8, 16, 32, 64, 100) if t <= vmax]
    cb.set_ticks(ticks); cb.set_ticklabels([str(t) for t in ticks]); cb.ax.yaxis.set_minor_formatter(NullFormatter())
    handles = [Line2D([], [], color="k", lw=1.2, label=reg_label)]
    if aoi is not None:
        handles.append(Line2D([], [], color="#ff4f9a", lw=1.5, ls="--", label="AOI"))
    ax.legend(handles=handles + [Patch(color="#1f5fa8", label="Channels (1D, no 2D cells)")],
              loc="upper right", fontsize=9, framealpha=0.92)
    ax.set_xlim(x0 - pad, x1 + pad); ax.set_ylim(y0 - pad, y1 + pad); km_axes(ax)
    scalebar(ax, x0 + pad, y0 + pad / 2, scale_km)
    ax.set_title(f"(a) {title}: {len(fx):,} cells ({quad.sum():,} quads), {len(x):,} nodes", fontsize=13)

    mx, my = (x[en[:, 0]] + x[en[:, 1]]) / 2, (y[en[:, 0]] + y[en[:, 1]]) / 2
    for i, (lab, (cx, cy, r, ztitle)) in enumerate(zooms.items()):
        a = fig.add_subplot(gs[1, i])
        m = (np.abs(mx - cx) < r * 1.05) & (np.abs(my - cy) < r * 1.05)
        e = en[m]
        segs = np.stack([np.column_stack([x[e[:, 0]], y[e[:, 0]]]), np.column_stack([x[e[:, 1]], y[e[:, 1]]])], 1)
        for c, g in faces.cx[cx - r:cx + r, cy - r:cy + r].groupby("cls"):
            g.plot(ax=a, color=COL[c], lw=0)
        q = np.flatnonzero(quad & (np.abs(fx - cx) < r * 1.05) & (np.abs(fy - cy) < r * 1.05))
        a.add_collection(PolyCollection([np.column_stack([x[f[f >= 0]], y[f[f >= 0]]]) for f in fn[q]],
                                        fc="#e8504a", ec="none", alpha=0.8))
        a.add_collection(LineCollection(segs, lw=0.3 if r < 1000 else 0.2, color="#333333"))
        if aoi is not None:
            aoi.boundary.plot(ax=a, color="#ff4f9a", lw=1.5, ls="--")
        a.set_xlim(cx - r, cx + r); a.set_ylim(cy - r, cy + r); a.set_aspect("equal")
        a.set_xticks([]); a.set_yticks([])
        sb = 2 * r // 5 if r < 1000 else 1000
        a.plot([cx - 0.9 * r, cx - 0.9 * r + sb], [cy - 0.9 * r] * 2, color="k", lw=3, solid_capstyle="butt")
        a.text(cx - 0.9 * r + sb / 2, cy - 0.86 * r, f"{sb:.0f} m", ha="center", fontsize=8,
               bbox=dict(boxstyle="round,pad=0.15", fc="w", ec="none", alpha=0.8))
        a.set_title(f"({lab}) {ztitle}", fontsize=10)
    handles = [Patch(color=COL[k], label=f"{k} cells" if k != "channel" else "channel (no 2D cells)") for k in COL]
    if quad.any():
        handles.append(Patch(color="#e8504a", label="merged quad cells"))
    if aoi is not None:
        handles.append(Line2D([], [], color="#ff4f9a", ls="--", label="AOI boundary"))
    lax = fig.add_subplot(gs[1, :], frame_on=False); lax.set_xticks([]); lax.set_yticks([])
    lax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=len(handles),
               fontsize=10, frameon=False)

    fig.savefig(png, dpi=200, bbox_inches="tight"); plt.close(fig)
    print("saved", png)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="houston_white_oak_bayou_v5_cleaned")
    ap.add_argument("--figs", nargs="+", choices=["overview", "mesh", "sub1"], default=["overview", "mesh", "sub1"])
    args = ap.parse_args()
    D = args.data.rstrip("/\\") + "/"
    out = D + "figures/"; os.makedirs(out, exist_ok=True)
    reg = gpd.read_file(D + "region.shp")
    if "overview" in args.figs:
        plot_overview(D, out, reg)
    if "mesh" in args.figs:
        plot_mesh(D, out + "wob_mesh.png", reg, gpd.read_file(D + "Stormdrain.gpkg", layer="AOI"), ZOOMS,
                  "2D triangular mesh of White Oak Bayou")
    if "sub1" in args.figs:
        S = D + "submodels/sub1/"
        plot_mesh(S, out + "sub1_mesh.png", gpd.read_file(S + "region.shp"), None, SUB1_ZOOMS,
                  "2D mesh of submodel 1", vmax=32, reg_label="Submodel 1 boundary", scale_km=1)


if __name__ == "__main__":
    main()

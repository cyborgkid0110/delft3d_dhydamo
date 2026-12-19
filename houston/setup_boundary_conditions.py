"""
Set the type and constant value of the HyDAMO boundary conditions (layer
hydrologischerandvoorwaarde) from the cross-section of the branch they sit on.

Every point is matched to the hydroobject whose endpoint is nearest to it
(within --tol), then to that branch's profile via crosssection_location.csv.
The flow depth is --depth-fraction of the profile's full depth (bankfull for a
trapezium, the height of a rectangle, the diameter of a circle).

- Points listed in --waterlevel-codes get "waterstand vaste waarde" with
  waterstand = bed level + flow depth (or --waterlevel when given).
  With --direction geo the downstream points get it instead: flow is taken as
  North -> South and West -> East along the dominant axis of the branch chord
  (mostly east-west: the east end is downstream; mostly north-south: the south
  end). --dem only reports the points where the DEM at the two ends disagrees.
  With --direction topo (needs --master, the unsplit DAMO folder) the
  digitising direction decides, as the lines are digitised downstream: the
  start of a branch is upstream, its end downstream. This holds for ends open
  in the master (head / outlet) and for ends left open by the submodel cut, so
  the two sides of a cut always get one discharge and one water level. As a
  check only, the bed of the cut branch is compared with the lowest bed of the
  master rivers beyond the cut (bed_check; one DEM-derived bed per river, so
  differences of a few cm are noise). Points without a parsable "naam" fall
  back to the geographic rule. Branch and side come from the "naam" written by
  create_boundary_conditions.py ("R_123 start"), as extend_bc_stubs.py moves
  the points off the master ends.
- All other points get "debiet vaste waarde" with
  debiet = --surface-coef * --velocity * flow area,
  where --surface-coef converts the surface velocity to the cross-section mean
  velocity (0.85 is the usual factor; pass 1 if --velocity is already a mean).

D-Flow FM counts a positive discharge as flowing into the model.

Trapezium areas follow how notebook/houston_wob_build.ipynb builds the profile:
an open trapezium widens as bottomwidth + 2 * depth * slope. As in the notebook,
the last row wins when a definition name occurs more than once in a CSV.

Usage:
    conda run -n hydrolib_env python houston/setup_boundary_conditions.py \
        houston/houston_white_oak_bayou_v4_cleaned/output/template.gpkg --dry-run
    conda run -n hydrolib_env python houston/setup_boundary_conditions.py \
        houston/houston_white_oak_bayou_v4_cleaned/output/template.gpkg \
        --waterlevel-codes BC_61 --velocity 1.0
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from scipy.spatial import cKDTree

LINE_LAYER = "hydroobject"
BC_LAYER = "hydrologischerandvoorwaarde"
BC_TYPES = {"waterstand": "waterstand vaste waarde", "debiet": "debiet vaste waarde"}
PROFILE_FILES = {
    "trapezium": "trapezium_definition.csv",
    "rectangle": "rectangle_definition.csv",
    "circle": "circle_definition.csv",
}


def read_profiles(xs_dir: Path) -> pd.DataFrame:
    """All profile definitions, indexed by name, with a 'kind' column."""
    frames = []
    for kind, fname in PROFILE_FILES.items():
        df = pd.read_csv(xs_dir / fname)
        n_dup = df["name"].duplicated().sum()
        if n_dup:
            print(f"{fname}: {n_dup} duplicate names, using the last row of each")
        frames.append(df.drop_duplicates("name", keep="last").assign(kind=kind))
    return pd.concat(frames, ignore_index=True).set_index("name")


def depth_and_area(p: pd.Series, frac: float) -> tuple[float, float, float]:
    """(bed level relative to the profile, flow depth, flow area) at frac of full depth."""
    if p.kind == "trapezium":
        bed = 0.0 if pd.isna(p.bottomlevel) else float(p.bottomlevel)
        top = bed + 2.0 if pd.isna(p.maximumflowlevel) else float(p.maximumflowlevel)
        h = frac * (top - bed)
        if p.closed:
            # closed trapezium narrows/widens linearly up to maximumflowwidth
            width = p.bottomwidth + (p.maximumflowwidth - p.bottomwidth) * frac
        else:
            width = p.bottomwidth + 2.0 * h * p.slope
        return bed, h, h * (p.bottomwidth + width) / 2.0
    if p.kind == "rectangle":
        h = frac * p.height
        return 0.0, h, h * p.width
    # circle: area of the circular segment filled to depth h
    r = p.diameter / 2.0
    h = frac * p.diameter
    theta = 2.0 * np.arccos((r - h) / r)
    return 0.0, h, r * r * (theta - np.sin(theta)) / 2.0


def branch_beds(xs_dir: Path) -> pd.Series:
    """Bed per branch: trapezium bottomlevel + shift, or the shift (invert) of a pipe profile."""
    loc = pd.read_csv(xs_dir / "crosssection_location.csv").drop_duplicates("branchid")
    shift = loc["shift"].fillna(0.0) if "shift" in loc.columns else 0.0
    trap = pd.read_csv(xs_dir / PROFILE_FILES["trapezium"]).drop_duplicates("name", keep="last")
    bottom = loc["definition"].map(trap.set_index("name")["bottomlevel"]).fillna(0.0)
    return pd.Series((bottom + shift).to_numpy(), index=loc["branchid"])


def topo_direction(bc: gpd.GeoDataFrame, master: Path, tol: float) -> tuple[pd.Series, pd.Series]:
    """Rule ('head up' / 'outlet down' / 'cut up' / 'cut down' / 'geo') and bed_check per point."""
    m = gpd.read_file(master / "template.gpkg", layer=LINE_LAYER, engine="pyogrio", columns=["code"])
    n, g = len(m), m.geometry.values
    ends = np.vstack([shapely.get_coordinates(shapely.get_point(g, 0)),
                      shapely.get_coordinates(shapely.get_point(g, -1))])
    tree, row = cKDTree(ends), pd.Series(np.arange(n), index=m["code"])
    bed = branch_beds(master / "crosssection")
    out, check = [], []
    for naam in bc["naam"].fillna(""):
        parts = naam.split()
        if len(parts) != 2 or parts[0] not in row.index or parts[1] not in ("start", "end"):
            out.append("geo")
            check.append("")
            continue
        i, up = row[parts[0]], parts[1] == "start"
        own = i if up else n + i
        beyond = [m["code"].iat[k % n] for k in tree.query_ball_point(ends[own], tol) if k % n != i]
        if not beyond:
            out.append("head up" if up else "outlet down")
            check.append("")
            continue
        out.append("cut up" if up else "cut down")
        rivers = [c for c in beyond if c.startswith(parts[0][:2])]
        z_own = bed.get(parts[0], np.nan)
        z_beyond = min((bed.get(c, np.nan) for c in rivers), default=np.nan)
        if np.isnan(z_own) or np.isnan(z_beyond) or abs(z_beyond - z_own) <= 0.01:
            check.append("?")
        else:
            check.append("ok" if (z_beyond > z_own) == up else f"beyond {z_beyond - z_own:+.2f} m")
    return pd.Series(out, index=bc.index), pd.Series(check, index=bc.index)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("gpkg", type=Path, help="HyDAMO template.gpkg")
    ap.add_argument("--crosssection-dir", type=Path,
                    help="folder with the profile CSVs (default: <gpkg dir>/crosssection)")
    ap.add_argument("--waterlevel-codes", nargs="+", default=["BC_61"],
                    help="boundary codes that get a water level (default BC_61)")
    ap.add_argument("--direction", choices=["codes", "geo", "topo"], default="codes",
                    help="codes: water level at --waterlevel-codes; geo: at the downstream "
                         "ends (N->S, W->E along the branch's dominant axis); topo: from the "
                         "master network (digitising direction / beds beyond a cut), geo as fallback")
    ap.add_argument("--master", type=Path,
                    help="with --direction topo: master DAMO folder (template.gpkg + crosssection/)")
    ap.add_argument("--dem", type=Path,
                    help="with --direction geo: DEM to report ends whose ground level "
                         "contradicts the geographic direction")
    ap.add_argument("--waterlevel", type=float,
                    help="constant water level [m] for those codes "
                         "(default: bed level + flow depth of their profile)")
    ap.add_argument("--velocity", type=float, default=1.0,
                    help="surface velocity [m/s] for the discharge boundaries (default 1.0)")
    ap.add_argument("--surface-coef", type=float, default=0.85,
                    help="mean / surface velocity ratio (default 0.85)")
    ap.add_argument("--depth-fraction", type=float, default=1.0,
                    help="flow depth as a fraction of the profile's full depth (default 1.0)")
    ap.add_argument("--tol", type=float, default=0.01,
                    help="max distance [m] from a point to a branch endpoint (default 0.01)")
    ap.add_argument("--dry-run", action="store_true", help="report only, write nothing")
    args = ap.parse_args(argv)

    xs_dir = args.crosssection_dir or args.gpkg.parent / "crosssection"
    bc = gpd.read_file(args.gpkg, layer=BC_LAYER, engine="pyogrio", fid_as_index=True)
    lines = gpd.read_file(args.gpkg, layer=LINE_LAYER, engine="pyogrio")
    print(f"Read {BC_LAYER}: {len(bc)} rows, {LINE_LAYER}: {len(lines)} rows")
    missing = set(args.waterlevel_codes) - set(bc["code"])
    if missing and args.direction == "codes":
        sys.exit(f"Water level codes not in {BC_LAYER}: {sorted(missing)}")

    # branch of each point = the line owning the nearest endpoint
    geoms = lines.geometry.values
    ends = np.vstack([
        shapely.get_coordinates(shapely.get_point(geoms, 0)),
        shapely.get_coordinates(shapely.get_point(geoms, -1)),
    ])
    dist, idx = cKDTree(ends).query(shapely.get_coordinates(bc.geometry.values))
    far = dist > args.tol
    if far.any():
        sys.exit(f"No {LINE_LAYER} endpoint within {args.tol} m of: "
                 f"{bc['code'][far].tolist()}")
    branch = lines["code"].to_numpy()[idx % len(lines)]
    # vector from the branch's other end to the boundary point
    other = np.where(idx < len(lines), len(lines) + idx % len(lines), idx % len(lines))
    d = shapely.get_coordinates(bc.geometry.values) - ends[other]
    downstream = np.where(np.abs(d[:, 0]) >= np.abs(d[:, 1]), d[:, 0] > 0, d[:, 1] < 0)

    loc = pd.read_csv(xs_dir / "crosssection_location.csv")
    profiles = read_profiles(xs_dir)
    # one location per branch here; with more, the first one is used
    loc = loc.drop_duplicates("branchid").set_index("branchid")

    rows = []
    for code, br in zip(bc["code"], branch):
        if br not in loc.index or loc.at[br, "definition"] not in profiles.index:
            sys.exit(f"{code}: no cross-section definition for branch {br}")
        defname = loc.at[br, "definition"]
        shift = loc.at[br, "shift"] if "shift" in loc.columns else 0.0
        bed, h, area = depth_and_area(profiles.loc[defname], args.depth_fraction)
        rows.append((br, defname, bed + (0.0 if pd.isna(shift) else shift), h, area))
    info = pd.DataFrame(rows, columns=["branch", "definition", "bed", "depth", "area"],
                        index=bc.index)

    is_wl = bc["code"].isin(args.waterlevel_codes)
    if args.direction == "topo":
        if args.master is None:
            sys.exit("--direction topo needs --master")
        rule, info["bed_check"] = topo_direction(bc, args.master, args.tol)
        info["rule"] = np.where(rule == "geo", np.where(downstream, "geo down", "geo up"), rule)
        info["geo"] = np.where(downstream, "down", "up")
        downstream = np.where(rule == "geo", downstream, rule.str.endswith("down"))
    if args.direction in ("geo", "topo"):
        is_wl = pd.Series(downstream, index=bc.index)
        info["axis"] = np.where(np.abs(d[:, 0]) >= np.abs(d[:, 1]), "E-W", "N-S")
        if args.dem:
            import rasterio
            with rasterio.open(args.dem) as src:
                z = np.array([v[0] for v in src.sample(np.vstack(
                    [shapely.get_coordinates(bc.geometry.values), ends[other]]))], float)
                z[z == src.nodata] = np.nan
            z_bc, z_other = z[:len(bc)], z[len(bc):]
            # ground higher at the downstream end (or lower at the upstream end)
            info["dem_bc"], info["dem_other"] = z_bc, z_other
            conflict = np.where(downstream, z_bc > z_other, z_bc < z_other)
            info["dem_conflict"] = conflict & ~np.isnan(z_bc) & ~np.isnan(z_other)
    level = info["bed"] + info["depth"] if args.waterlevel is None else args.waterlevel
    discharge = args.surface_coef * args.velocity * info["area"]
    bc["typerandvoorwaarde"] = np.where(is_wl, BC_TYPES["waterstand"], BC_TYPES["debiet"])
    bc["waterstand"] = np.where(is_wl, level, np.nan)
    bc["debiet"] = np.where(is_wl, np.nan, discharge)

    report = pd.concat([bc[["code", "typerandvoorwaarde", "waterstand", "debiet"]],
                        info.drop(columns="definition")], axis=1)
    with pd.option_context("display.width", 200, "display.max_rows", None,
                           "display.float_format", "{:.2f}".format):
        print(report.to_string(index=False))
    print(f"Water level boundaries: {is_wl.sum()}, discharge boundaries: {(~is_wl).sum()}, "
          f"total inflow {bc['debiet'].sum():.1f} m3/s "
          f"(mean velocity {args.surface_coef * args.velocity:.2f} m/s)")
    if "dem_conflict" in info:
        print(f"DEM contradicts the geographic direction at {int(info['dem_conflict'].sum())} "
              f"points: {bc['code'][info['dem_conflict']].tolist()}")

    if args.dry_run:
        print("Dry run: nothing written")
        return 0
    # a column named fid is written as the GPKG feature id, so fids are kept
    bc.reset_index().to_file(args.gpkg, layer=BC_LAYER, driver="GPKG", engine="pyogrio")
    print(f"Wrote {len(bc)} features to {args.gpkg} [{BC_LAYER}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())

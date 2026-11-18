# Houston to Delft3D: preprocessing notes

## Prerequisites

Môi trường conda với Python 3.12, có `hydrolib` và Jupyter Notebook:
```
conda create -n delft3d_dhydamo python=3.12 -y
conda activate delft3d_dhydamo
conda install -c conda-forge notebook -y
pip install hydrolib
pip install geopandas pyogrio rasterio rasterstats meshkernel triangle netCDF4 xarray scipy matplotlib pyyaml requests   # nếu chưa có
```
Mọi lệnh dưới đây chạy trong môi trường đã `activate`, từ **repo root**. Ký hiệu: `D` = `houston/houston_white_oak_bayou_v5_cleaned`, `S` = `houston/houston_white_oak_bayou` (GIS gốc đã crop), `<sub>` = `$D/submodels/subN`.

Script nằm ở `houston/` (xử lý GIS gốc, mesh, BC) và `tool/scripts/` (xử lý dataset đã ở dạng D-HyDAMO, submodel, build model).

## TL;DR

```
raw/ ──(fetch_*)                        0. tải
──► crop                                1. cắt
──► CLEAN GIS (Stormdrain.gpkg …)       2. làm sạch TRƯỚC DAMO
──► HyDAMOAdapter                       3. chuyển DAMO
──► output/ (D-HyDAMO)                  4. xử lý SAU DAMO
──► submodels/subN                      5. tách submodel
──► delft3d_model                       6. build + MPI
```

| Giai đoạn | So với D-HyDAMO | Dữ liệu vào → ra |
|---|---|---|
| 0–2 `fetch_*`, `crop_*`, các bước làm sạch | **Trước** | GIS gốc (`Stormdrain.gpkg`, …) → bản `_cleaned` |
| 3 HyDAMOAdapter (`rules.yaml`) | **Chuyển đổi** | GIS → `output/template.gpkg` + `crosssection/`, `storageareas/` |
| 4–6 `tool/scripts/*`, `create_boundary_conditions`, `build_triangular_mesh` | **Sau** | `output/` → `submodels/subN` → `delft3d_model` |

Quy tắc chung:
- Script ghi đè dùng `--overwrite`; không có thì copy sang `<dir>_cleaned`. `--dry-run` chỉ in số liệu.
- Đóng QGIS trước khi `--overwrite` (gpkg bị khoá).
- Các bước 7 và 8 renumber toàn bộ fid → các layer QA cũ (`connected_network`, `t_junctions`, `outfall_connections`) bị lệch; dùng `--ref-objectid` thay vì fid.
- Nên chạy theo đúng thứ tự dưới đây.

---

## 0. Tải dữ liệu thô (một lần)

| Script | Mục đích |
|---|---|
| `fetch_hw_gis.py` | Storm drain / wastewater / water network của Houston → `raw/hw_gis/` |
| `fetch_flood_landuse.py`, `fetch_fema_nfhl.py` | FEMA flood hazard + HCAD land-use / NFHL |
| `fetch_osm_roads.py [region.shp] [out.gpkg]` | Đường OSM trong region (dùng cho mesh) |
| `fetch_usgs.py` | Q (00060) và gage height (00065) của các trạm USGS → `raw/usgs/` |
| `fetch_precip.py` | Mưa radar MRMS (GRIB2) |

## 1. Cắt dữ liệu theo lưu vực — *trước DAMO*

```
python houston/crop_to_watershed.py --list
python houston/crop_to_watershed.py "WHITE OAK BAYOU"     # → houston/houston_white_oak_bayou/ (6 gpkg + region.shp)
```
Chọn (không clip) feature nằm trong lưu vực.

## 2. Làm sạch GIS — *trước DAMO*

Mỗi bước đọc/ghi `Stormdrain.gpkg` của thư mục dataset (`$S = houston/houston_white_oak_bayou`).

| # | Script | Mục đích | Lệnh |
|---|---|---|---|
| 2.1 | `fill_open_drains_linetype.py` | Điền LINETYPE rỗng của open_drains = "Offroad Channel - Manmade" (chạy **trước** 2.2) | `python houston/fill_open_drains_linetype.py $S --overwrite` |
| 2.2 | `mark_stormdrain_features.py` | Tách feature ra layer riêng (open_drains_offroad / roadside / railroad, gravity_mains_crossings, …). Chạy lại → layer bị ghi lại | `python houston/mark_stormdrain_features.py $S` |
| 2.3 | `remove_stormdrain_features.py` | Xoá discharge point ven đường, ditch ven đường/đường sắt, network_structures kiểu Virtual Junction/NULL (sau 2.2; `--layers network_structures` để chỉ làm phần cuối) | `python houston/remove_stormdrain_features.py $S --overwrite` |
| 2.4 | `remove_by_endpoint.py` | Xoá gravity_mains_crossings có đầu mút trên manhole/inlet/fitting (`--tol 0.01` m hấp thụ sai số toạ độ mm) | `python houston/remove_by_endpoint.py $S --overwrite` |
| 2.5 | `remove_by_endpoint.py` | Xoá gravity_mains_crossings mà **cả hai** đầu nối với open_drains_offroad | `python houston/remove_by_endpoint.py $S --nodes open_drains_offroad --require both --overwrite` |
| (tuỳ chọn) | `remove_by_mask.py` | Xoá feature của layer nguồn khớp với layer mask (`--match id\|equals\|intersects\|within`) | `python houston/remove_by_mask.py $S gravity_mains gravity_mains_crossings --overwrite` |
| 2.6 | `connect_outfalls_to_channels.py` | Nối ống xả (outfall) vào kênh hở: snap / cắt phần thừa / kéo dài vuông góc; kênh bị tách tại mỗi điểm nối. `--network-outlets` nối cả mạng ống chưa tới kênh | `... --dry-run`, rồi `... --network-outlets --overwrite` |
| 2.7 | `outfalls_to_inlets.py` | Outfall quá xa kênh → inlet (DEPTH 3 m); sửa DEPTH NULL/≤0 của inlet/manhole. Chạy sau 2.6. `--revert` hoàn tác phần outfall | `python houston/outfalls_to_inlets.py $S --overwrite` |
| 2.8 | `fix_t_junctions.py` | Tìm/cắt T-junction (đầu mút nằm giữa line khác) để 3 branch dùng chung node. Mặc định chỉ **mark**; `--action both` mới cắt. Chạy sau mọi bước xoá + 2.6 | `python houston/fix_t_junctions.py $S --action both --snap-dist 0.5 --overwrite` |
| 2.9 | `remove_standalone_nodes.py` | Xoá manhole/inlet/fitting/discharge point không chạm branch nào (sau 2.6–2.8) | `python houston/remove_standalone_nodes.py $S --overwrite` |
| 2.10 | `fill_null_attributes.py` | Điền thuộc tính NULL/0 của gravity_mains (UPELEV/DOWNELEV, WIDTH…) và open_drains (WIDTH/BANKWIDTH/DEPTH từ contour + DEM). Cũng renumber OBJECTID trùng. WIDTH ống là **inch**, kênh là **ft** | `python houston/fill_null_attributes.py $S --overwrite` |
| 2.11 | `fix_invalid_node_levels.py` | Sửa cao độ manhole/inlet sai (INVERTELEV ≤ 0, rim lệch DEM…) và đầu ống tương ứng — vì chúng thành `bedlevel`/`streetlevel` của storage node. Mặc định copy sang `<dataset>_cleaned` | `python houston/fix_invalid_node_levels.py houston/houston_white_oak_bayou_v5` |

Kiểm tra / hỗ trợ (không bắt buộc, chạy sau 2.6 và 2.8):
- `check_connectivity.py $S --ref-layer open_drains --ref-objectid 197064` — DFS xem phần mạng nào nối tới kênh tham chiếu (layer `connected_network`).
- `branch_depth.py $S --ref-layer open_drains --ref-objectid 197064 [--cut LAYER:OBJECTID ...]` — level/hop_depth dưới kênh tham chiếu, để chia vùng con.
- `autofill_new_stormdrain_features.py` — điền thuộc tính cho open_drains/gravity_mains **vừa tự vẽ** thêm trong QGIS.

## 3. Chuyển sang D-HyDAMO (không nằm trong repo này)

Dùng HyDAMOAdapter với `D/rules.yaml` (chạy từ `G:\workspace\github\HyDAMOAdapter`):
```
mv output output_prev
python -m src run ../delft3d_dhydamo/<D>/rules.yaml --only <mọi rule trừ dem>   # bỏ qua dem: chậm, giữ output/rasters
cp output_prev/build.json output_prev/source.yaml output/ ; mv output_prev/rasters output/rasters
```
Kết quả `D/output/`: `template.gpkg` (hydroobject, duikersifonhevel, gemaal, …), `crosssection/`, `storageareas/`, `rasters/`.

## 4. Xử lý sau DAMO — trên `D/output`

| # | Script | Mục đích |
|---|---|---|
| 4.1 | `tool/scripts/fill_storage_levels.py` | Điền bed/street level thiếu của storage node từ DEM |
| 4.2 | `tool/scripts/resample_crosssections.py` | Mỗi branch R_ có trapezium riêng, bottomlevel từ DEM |
| 4.3 | `tool/scripts/set_pipe_inverts.py` | Hạ invert của crosssection ống/cống xuống sàn storage node |
| 4.4 | `houston/create_boundary_conditions.py <template.gpkg> --side both --prefix R` | Tạo BC ở mọi đầu hở của hydroobject (mực nước 0.1 m) |
| 4.5 | `tool/scripts/collapse_short_branches.py` | Gộp branch < 2 m thành 1 node (D-Flow FM lỗi "grid points too close"); rồi **chạy lại 4.3** |
| (khi cần) | `tool/scripts/fix_culvert_inverts.py ... --dem D/output/rasters/dem_32140.tif` | Sửa invert cống placeholder; chỉ cho dataset chuyển DAMO trước khi `fix_invalid_node_levels` có quy tắc đầu ống |
| (khi cần) | `houston/setup_boundary_conditions.py` | Đặt type + giá trị hằng cho BC theo crosssection (Q = 0.85·v·A, BC mực nước…) |

```
python tool/scripts/fill_storage_levels.py $D/output --overwrite
python tool/scripts/resample_crosssections.py $D/output --overwrite
python tool/scripts/set_pipe_inverts.py $D/output --overwrite
python houston/create_boundary_conditions.py $D/output/template.gpkg --side both --prefix R
python tool/scripts/collapse_short_branches.py $D/output --overwrite
python tool/scripts/set_pipe_inverts.py $D/output --overwrite
```

## 5. Tách submodel (White Oak Bayou) — *sau DAMO*

`D/wob_regions.gpkg` (layer `white_oak_sub1..N`) định nghĩa các ROI.

| # | Script | Mục đích |
|---|---|---|
| 5.1 | `tool/scripts/split_wob_submodels.py --data $D` | Chia `output/` → `submodels/sub1..N` (mỗi feature vào đúng 1 ROI, bỏ node đứng riêng) |
| 5.2 | `tool/scripts/edit_submodel_branches.py <sub> --keep ... --remove ...` | Chỉnh tay biên submodel (giữ/xoá branch + đoạn nối) |
| 5.3 | `tool/scripts/split_damo_t_junctions.py <sub> --source $D/Stormdrain.gpkg --overwrite` | Cắt T-junction còn sót trong submodel |
| 5.4 | `houston/create_boundary_conditions.py <sub>/template.gpkg --side both --prefix R` | BC riêng từng submodel (code BC_1.. mỗi sub) |
| 5.5 | `tool/scripts/collapse_short_branches.py <sub> --overwrite` | Gộp mảnh < 2 m sinh ra từ bước 5.3 |
| 5.6 | `tool/scripts/add_cut_boundaries.py $D --overwrite` | BC tại chỗ split cắt sông (outflow = mực nước 0.1 m, inflow = Q 0, placeholder cho one-way coupling); ghi `sub*/cut_boundaries.csv` |
| 5.7 | `tool/scripts/extend_bc_stubs.py <sub> --overwrite` | Kéo dài stub BC ngắn (< 20 m) để không giới hạn time step; chạy lại sau 5.6 |

```
python tool/scripts/split_wob_submodels.py --data $D
for s in 1 2 3 4 5; do python tool/scripts/split_damo_t_junctions.py $D/submodels/sub$s --source $D/Stormdrain.gpkg --overwrite; done
for s in 1 2 3 4 5; do python houston/create_boundary_conditions.py $D/submodels/sub$s/template.gpkg --side both --prefix R; done
for s in 1 2 3 4 5; do python tool/scripts/collapse_short_branches.py $D/submodels/sub$s --overwrite; done
python tool/scripts/add_cut_boundaries.py $D --overwrite
for s in 1 2 3 4 5; do python tool/scripts/extend_bc_stubs.py $D/submodels/sub$s --overwrite; done
```
`edit_submodel_branches.py` (5.2) chạy ngay sau 5.1; các lệnh `--keep/--remove` cụ thể của sub2–sub5 xem lịch sử git của `preprocessing.txt`.

## 6. Mesh 2D, observation points, build model

| # | Script | Mục đích |
|---|---|---|
| 6.1 | `houston/build_triangular_mesh.py --data $D --all-wob` | Mesh tam giác cuối cùng cho D-Flow FM (theo đường OSM + bờ kênh, trực giao hoá) → `sub*/mesh2d_net.nc`. Cần package `triangle`; sub2 lâu nhất. Một ROI: `--roi wob_regions.gpkg:white_oak_sub2 --out-dir <sub>` |
| 6.2 | `houston/make_observation_points.py` | Trạm USGS trong region → `output/ObservationPoints.shp` (`code`, `locType`=1d). Cần thêm `observation_points: {source: ObservationPoints.shp}` vào `source.yaml` |
| 6.3 | `tool/scripts/build_wob_submodel_model.py <sub> --rain-mm-h 150 --duration-h 3 --dt-min 5` | Build Delft3D-FM 1D2D của 1 submodel → `sub*/delft3d_model` (sub2 chạy riêng, các sub khác chạy song song được) |
| 6.4 | `tool/scripts/partition_wob_submodel.py --all --ndomains 16` | Chia domain cho chạy MPI (chạy lại sau mỗi lần build 6.3); sinh `run_parallel.bat/.sh` |
| 6.5 | `"G:\QGIS\QGIS 3.44.8\bin\python-qgis-ltr.bat" tool/scripts/build_wob_qgis_projects.py` | Tạo `sub*/sub*.qgz` để xem trong QGIS |

Hình minh hoạ: `houston/plot_wob_overview.py` (tổng quan lưu vực + mesh), `houston/plot_mesh.py` (hình mesh).

TODO: coupling giữa các submodel.

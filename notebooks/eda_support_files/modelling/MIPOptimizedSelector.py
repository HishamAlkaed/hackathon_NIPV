"""
MIPOptimizedSelector — Hierarchical clustering + HiGHS MIP per cluster.

Uses PuLP with HiGHS (open-source) as the MIP solver backend.

Two modes:
  Pipeline A (skip_hotspot=False):
    Phase 1: HDBSCAN clustering
    Phase 2: Hotspot scoring → shortlist candidates
    Phase 3: HiGHS MIP per cluster on shortlisted lots

  Pipeline B (skip_hotspot=True):
    Phase 1: HDBSCAN clustering
    Phase 2+3: HiGHS MIP per cluster on ALL nearby lots (no pre-filtering)

Both modes solve one cluster at a time to manage computational cost.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .GurobiSolver import solve_facility_location  # file kept for import compat; now uses HiGHS via PuLP


class MIPOptimizedSelector:

    def __init__(
        self,
        gdf_residents: gpd.GeoDataFrame,
        gdf_parking_lots: gpd.GeoDataFrame,
        max_citizens_per_point: int = 2500,
        min_cluster_size: int = 500,
        candidate_buffer_m: float = 3000.0,
        candidate_multiplier: float = 3.0,
        skip_hotspot: bool = False,
        time_limit_per_cluster: float = 300,
        mip_gap: float = 0.01,
        use_precedence: bool = True,
        projected_crs: str = "EPSG:28992",
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.logger = logger or logging.getLogger(self.__class__.__name__)
        self.max_citizens_per_point = max_citizens_per_point
        self.min_cluster_size = min_cluster_size
        self.candidate_buffer_m = candidate_buffer_m
        self.candidate_multiplier = candidate_multiplier
        self.skip_hotspot = skip_hotspot
        self.time_limit = time_limit_per_cluster
        self.mip_gap = mip_gap
        self.use_precedence = use_precedence
        self.projected_crs = projected_crs

        self.gdf_residents = gdf_residents.to_crs(projected_crs).copy().reset_index(drop=True)
        self.gdf_parking_lots = gdf_parking_lots.to_crs(projected_crs).copy().reset_index(drop=True)

        self.gdf_parking_lots["centroid"] = self.gdf_parking_lots.geometry.centroid
        self.lot_coords = np.array(
            [[p.x, p.y] for p in self.gdf_parking_lots["centroid"]]
        )
        self.res_coords = np.array(
            [[p.x, p.y] for p in self.gdf_residents.geometry]
        )

        # Lot capacities: max servers per lot based on area
        if "area_m2" in self.gdf_parking_lots.columns:
            self.lot_max_servers = np.floor(
                self.gdf_parking_lots["area_m2"].values / 750
            ).astype(int)
            self.lot_max_servers = np.maximum(self.lot_max_servers, 1)
        else:
            self.lot_max_servers = np.ones(len(self.gdf_parking_lots), dtype=int)

    # ======================================================================
    # Public API
    # ======================================================================

    def run(self) -> Tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, pd.DataFrame]:
        total_required = int(np.ceil(len(self.res_coords) / self.max_citizens_per_point))
        mode = "Pipeline B (cluster → MIP)" if self.skip_hotspot else "Pipeline A (cluster → hotspot → MIP)"
        self.logger.info(
            "Starting %s: %d residents, %d lots, need %d water points",
            mode, len(self.res_coords), len(self.lot_coords), total_required,
        )

        self.logger.info("=== Phase 1: Clustering residents ===")
        cluster_labels = self._cluster_residents()

        if self.skip_hotspot:
            self.logger.info("=== Phase 2+3: HiGHS MIP per cluster (no hotspot pre-filter) ===")
            candidates_per_cluster = self._get_nearby_lots(cluster_labels)
        else:
            self.logger.info("=== Phase 2: Hotspot scoring & shortlisting ===")
            candidates_per_cluster = self._score_and_shortlist(cluster_labels)
            self.logger.info("=== Phase 3: HiGHS MIP per cluster (on shortlisted lots) ===")

        all_selected, all_assignments = self._solve_per_cluster(
            cluster_labels, candidates_per_cluster
        )

        self.logger.info("=== Phase 4: Compiling results & reporting ===")
        selected_lots, assigned_residents = self._compile_results(
            all_selected, all_assignments
        )
        report = self._generate_report(assigned_residents)

        return selected_lots, assigned_residents, report

    # ======================================================================
    # Phase 1 — Clustering (same as HierarchicalSelector)
    # ======================================================================

    def _cluster_residents(self) -> np.ndarray:
        from sklearn.cluster import HDBSCAN

        clusterer = HDBSCAN(
            min_cluster_size=self.min_cluster_size,
            min_samples=10,
            cluster_selection_method="eom",
        )
        labels = clusterer.fit_predict(self.res_coords)

        noise_mask = labels == -1
        if noise_mask.any():
            self.logger.info("Reassigning %d noise points to nearest cluster", noise_mask.sum())
            core_mask = ~noise_mask
            tree = cKDTree(self.res_coords[core_mask])
            _, nearest = tree.query(self.res_coords[noise_mask])
            labels[noise_mask] = labels[core_mask][nearest]

        for cid in np.unique(labels):
            pop = (labels == cid).sum()
            self.logger.info(
                "  Cluster %d: %d residents (need %d servers)",
                cid, pop, int(np.ceil(pop / self.max_citizens_per_point)),
            )
        return labels

    # ======================================================================
    # Phase 2 options — Hotspot shortlist OR all nearby lots
    # ======================================================================

    def _get_nearby_lots(self, cluster_labels: np.ndarray) -> Dict[int, np.ndarray]:
        """Pipeline B: get all lots within buffer of each cluster (no scoring)."""
        lot_tree = cKDTree(self.lot_coords)
        result = {}

        for cid in np.unique(cluster_labels):
            cluster_coords = self.res_coords[cluster_labels == cid]
            centroid = cluster_coords.mean(axis=0)
            radius = float(np.max(np.linalg.norm(cluster_coords - centroid, axis=1)))
            search_radius = radius + self.candidate_buffer_m

            nearby = np.array(lot_tree.query_ball_point(centroid, search_radius))

            required = int(np.ceil(len(cluster_coords) / self.max_citizens_per_point))
            if len(nearby) < required:
                _, fallback = lot_tree.query(centroid, k=min(required * 3, len(self.lot_coords)))
                nearby = np.atleast_1d(fallback)

            result[cid] = nearby
            self.logger.info("  Cluster %d: %d candidate lots (all nearby)", cid, len(nearby))

        return result

    def _score_and_shortlist(self, cluster_labels: np.ndarray) -> Dict[int, np.ndarray]:
        """Pipeline A: hotspot-score and keep top candidates per cluster."""
        lot_tree = cKDTree(self.lot_coords)
        result = {}

        for cid in np.unique(cluster_labels):
            cluster_mask = cluster_labels == cid
            cluster_coords = self.res_coords[cluster_mask]
            required = int(np.ceil(cluster_mask.sum() / self.max_citizens_per_point))

            centroid = cluster_coords.mean(axis=0)
            radius = float(np.max(np.linalg.norm(cluster_coords - centroid, axis=1)))
            search_radius = radius + self.candidate_buffer_m

            nearby = np.array(lot_tree.query_ball_point(centroid, search_radius))
            if len(nearby) < required:
                _, fallback = lot_tree.query(centroid, k=min(required * 3, len(self.lot_coords)))
                nearby = np.atleast_1d(fallback)

            nearby_coords = self.lot_coords[nearby]

            sample_n = min(1000, len(cluster_coords))
            sample = cluster_coords[np.random.choice(len(cluster_coords), sample_n, replace=False)]
            dists = np.linalg.norm(nearby_coords[:, None] - sample[None, :], axis=2)
            density_scores = (dists <= 1000).mean(axis=1)
            centrality_scores = 1.0 / (np.linalg.norm(nearby_coords - centroid, axis=1) + 1.0)
            combined = 0.7 * density_scores + 0.3 * centrality_scores

            n_keep = max(required, int(required * self.candidate_multiplier))
            n_keep = min(n_keep, len(nearby))
            top = np.argsort(combined)[::-1][:n_keep]

            result[cid] = nearby[top]
            self.logger.info(
                "  Cluster %d: shortlisted %d lots from %d nearby",
                cid, n_keep, len(nearby),
            )

        return result

    # ======================================================================
    # Phase 3 — HiGHS MIP per cluster
    # ======================================================================

    def _solve_per_cluster(
        self,
        cluster_labels: np.ndarray,
        candidates_per_cluster: Dict[int, np.ndarray],
    ) -> Tuple[List[int], Dict[int, Tuple[int, float]]]:
        """
        Run HiGHS MIP for each cluster independently.

        Returns
        -------
        all_selected : list of global lot indices
        all_assignments : dict {global_resident_idx: (global_lot_idx, distance_m)}
        """
        all_selected: List[int] = []
        all_assignments: Dict[int, Tuple[int, float]] = {}

        for cid in np.unique(cluster_labels):
            cluster_mask = cluster_labels == cid
            cluster_resident_indices = np.where(cluster_mask)[0]
            cluster_coords = self.res_coords[cluster_mask]
            candidate_lot_indices = candidates_per_cluster[cid]

            cluster_pop = int(cluster_mask.sum())
            n_servers = int(np.ceil(cluster_pop / self.max_citizens_per_point))

            # Group residents by unique location for efficiency
            unique_coords, inverse, counts = np.unique(
                cluster_coords, axis=0, return_inverse=True, return_counts=True
            )

            lot_coords_local = self.lot_coords[candidate_lot_indices]
            lot_caps_local = self.lot_max_servers[candidate_lot_indices]

            self.logger.info(
                "Solving cluster %d: %d unique locations (%d residents), %d lots, %d servers",
                cid, len(unique_coords), cluster_pop, len(lot_coords_local), n_servers,
            )

            result = solve_facility_location(
                resident_coords=unique_coords,
                resident_counts=counts,
                lot_coords=lot_coords_local,
                lot_capacities=lot_caps_local,
                n_servers=n_servers,
                capacity_per_server=self.max_citizens_per_point,
                time_limit=self.time_limit,
                mip_gap=self.mip_gap,
                use_precedence=self.use_precedence,
                verbose=False,
            )

            if result["status"] == "infeasible":
                self.logger.warning("Cluster %d: MIP infeasible, falling back to nearest-lot assignment", cid)
                self._fallback_assign(cluster_resident_indices, candidate_lot_indices, all_selected, all_assignments)
                continue

            # Map local indices back to global
            for local_lot in result["selected_lots"]:
                global_lot = int(candidate_lot_indices[local_lot])
                if global_lot not in all_selected:
                    all_selected.append(global_lot)

            # Map assignments: unique_location → lot, then expand to all residents at that location
            for demand_idx, local_lot_idx in result["assignments"].items():
                global_lot = int(candidate_lot_indices[local_lot_idx])
                dist_m = result["distances"][demand_idx]

                residents_at_location = cluster_resident_indices[inverse == demand_idx]
                for res_idx in residents_at_location:
                    all_assignments[int(res_idx)] = (global_lot, dist_m)

        return all_selected, all_assignments

    def _fallback_assign(self, resident_indices, lot_indices, all_selected, all_assignments):
        """Simple nearest-lot assignment when MIP solver fails."""
        lot_coords = self.lot_coords[lot_indices]
        tree = cKDTree(lot_coords)

        for res_idx in resident_indices:
            dist, local_idx = tree.query(self.res_coords[res_idx])
            global_lot = int(lot_indices[local_idx])
            if global_lot not in all_selected:
                all_selected.append(global_lot)
            all_assignments[int(res_idx)] = (global_lot, float(dist))

    # ======================================================================
    # Phase 4 — Compile results
    # ======================================================================

    def _compile_results(
        self,
        all_selected: List[int],
        all_assignments: Dict[int, Tuple[int, float]],
    ) -> Tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
        assigned_lot = np.full(len(self.res_coords), -1, dtype=int)
        assigned_dist = np.full(len(self.res_coords), np.nan)

        for res_idx, (lot_idx, dist_m) in all_assignments.items():
            assigned_lot[res_idx] = lot_idx
            assigned_dist[res_idx] = dist_m

        # Capacity used per selected lot
        capacity_used = {}
        for lot_idx, _ in all_assignments.values():
            capacity_used[lot_idx] = capacity_used.get(lot_idx, 0) + 1

        gdf_selected = self.gdf_parking_lots.iloc[all_selected].copy()
        gdf_selected["capacity_used"] = [
            capacity_used.get(idx, 0) for idx in all_selected
        ]

        gdf_assigned = self.gdf_residents.copy()
        gdf_assigned["assigned_parking_lot"] = assigned_lot
        gdf_assigned["distance_to_parking"] = assigned_dist

        avg = np.nanmean(assigned_dist)
        pct = (assigned_dist <= 1000).sum() / len(assigned_dist) * 100
        n_unassigned = (assigned_lot == -1).sum()
        self.logger.info(
            "Results: avg %.0f m, %.1f%% within 1 km, %d unassigned",
            avg, pct, n_unassigned,
        )

        return gdf_selected, gdf_assigned

    def _generate_report(self, gdf_assigned: gpd.GeoDataFrame) -> pd.DataFrame:
        rows = []

        if "gemeentenaam" in gdf_assigned.columns:
            for gemeente, grp in gdf_assigned.groupby("gemeentenaam"):
                d = grp["distance_to_parking"].values
                rows.append({
                    "gemeentenaam": gemeente,
                    "n_residents": len(grp),
                    "n_lots_used": int(grp["assigned_parking_lot"].nunique()),
                    "avg_distance_m": round(float(np.nanmean(d)), 1),
                    "median_distance_m": round(float(np.nanmedian(d)), 1),
                    "max_distance_m": round(float(np.nanmax(d)), 1),
                    "percentage_within_1km": round(float((d <= 1000).sum() / len(d) * 100), 1),
                })

        d_all = gdf_assigned["distance_to_parking"].values
        rows.append({
            "gemeentenaam": "TOTAL",
            "n_residents": len(gdf_assigned),
            "n_lots_used": int(gdf_assigned["assigned_parking_lot"].nunique()),
            "avg_distance_m": round(float(np.nanmean(d_all)), 1),
            "median_distance_m": round(float(np.nanmedian(d_all)), 1),
            "max_distance_m": round(float(np.nanmax(d_all)), 1),
            "percentage_within_1km": round(float((d_all <= 1000).sum() / len(d_all) * 100), 1),
        })

        return pd.DataFrame(rows)

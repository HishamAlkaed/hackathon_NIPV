"""
HierarchicalSelector — Cross-municipality hierarchical lot selection.

Phase 1: Cluster all residents by geographic density (HDBSCAN),
         (Hierarchical Density-Based Spatial Clustering of Applications with Noise)
         ignoring municipality boundaries entirely.
Phase 2: Per cluster, hotspot-score candidate lots and shortlist
         the most promising ones — eliminates 80-90% of candidates
         before any expensive distance computation.
Phase 3: Global optimization on the shortlisted set using greedy
         selection + swap-based local search refinement.
Phase 4: Capacity-aware assignment and per-gemeente reporting.

Key advantage over per-gemeente optimization: lots near municipal
borders can serve residents from multiple gemeenten, and the total
number of required lots may decrease.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


class HierarchicalSelector:

    def __init__(
        self,
        gdf_residents: gpd.GeoDataFrame,
        gdf_parking_lots: gpd.GeoDataFrame,
        max_citizens_per_point: int = 2500,
        min_cluster_size: int = 500,
        candidate_buffer_m: float = 3000.0,
        candidate_multiplier: float = 3.0,
        swap_max_iterations: int = 50,
        projected_crs: str = "EPSG:28992",
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.logger = logger or logging.getLogger(self.__class__.__name__)
        self.max_citizens_per_point = max_citizens_per_point
        self.min_cluster_size = min_cluster_size
        self.candidate_buffer_m = candidate_buffer_m
        self.candidate_multiplier = candidate_multiplier
        self.swap_max_iterations = swap_max_iterations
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

    # ======================================================================
    # Public API
    # ======================================================================

    def run(self) -> Tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, pd.DataFrame]:
        """
        Execute the full hierarchical pipeline.

        Returns
        -------
        selected_lots : GeoDataFrame
            The chosen parking lots with capacity usage.
        assigned_residents : GeoDataFrame
            Every resident with ``assigned_parking_lot`` and
            ``distance_to_parking`` columns.
        report : DataFrame
            Per-gemeente and overall statistics.
        """
        total_required = int(np.ceil(len(self.res_coords) / self.max_citizens_per_point))
        self.logger.info(
            "Starting hierarchical selection: %d residents, %d lots, need %d water points",
            len(self.res_coords), len(self.lot_coords), total_required,
        )

        self.logger.info("=== Phase 1: Clustering residents ===")
        cluster_labels = self._cluster_residents()

        self.logger.info("=== Phase 2: Hotspot scoring & shortlisting ===")
        shortlisted_indices = self._score_and_shortlist(cluster_labels, total_required)

        self.logger.info("=== Phase 3: Global optimisation (greedy + swap refinement) ===")
        selected_indices = self._optimise_global(shortlisted_indices, total_required)

        self.logger.info("=== Phase 4: Assignment & reporting ===")
        selected_lots, assigned_residents = self._assign_residents(selected_indices)
        report = self._generate_report(assigned_residents)

        return selected_lots, assigned_residents, report

    # ======================================================================
    # Phase 1 — Density-based clustering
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
            self.logger.info(
                "Reassigning %d noise points to nearest cluster", noise_mask.sum()
            )
            core_mask = ~noise_mask
            tree = cKDTree(self.res_coords[core_mask])
            _, nearest = tree.query(self.res_coords[noise_mask])
            labels[noise_mask] = labels[core_mask][nearest]

        unique_labels = np.unique(labels)
        self.logger.info("Found %d demand clusters", len(unique_labels))
        for cid in unique_labels:
            pop = (labels == cid).sum()
            self.logger.info(
                "  Cluster %d: %d residents (need %d lots)",
                cid, pop, int(np.ceil(pop / self.max_citizens_per_point)),
            )
        return labels

    # ======================================================================
    # Phase 2 — Hotspot scoring per cluster → global shortlist
    # ======================================================================

    def _score_and_shortlist(
        self, cluster_labels: np.ndarray, total_required: int
    ) -> np.ndarray:
        lot_tree = cKDTree(self.lot_coords)
        all_candidates: set = set()

        for cluster_id in np.unique(cluster_labels):
            cluster_mask = cluster_labels == cluster_id
            cluster_coords = self.res_coords[cluster_mask]
            cluster_pop = int(cluster_mask.sum())
            required = int(np.ceil(cluster_pop / self.max_citizens_per_point))

            centroid = cluster_coords.mean(axis=0)
            radius = float(np.max(np.linalg.norm(cluster_coords - centroid, axis=1)))
            search_radius = radius + self.candidate_buffer_m

            nearby = np.array(lot_tree.query_ball_point(centroid, search_radius))

            if len(nearby) < required:
                _, fallback = lot_tree.query(
                    centroid, k=min(required * 3, len(self.lot_coords))
                )
                nearby = np.atleast_1d(fallback)

            nearby_coords = self.lot_coords[nearby]

            # Density score: sample residents, fraction within 1 km of each lot
            sample_n = min(1000, len(cluster_coords))
            sample = cluster_coords[
                np.random.choice(len(cluster_coords), sample_n, replace=False)
            ]
            dists = np.linalg.norm(
                nearby_coords[:, None] - sample[None, :], axis=2
            )
            density_scores = (dists <= 1000).mean(axis=1)

            # Centrality score: inverse distance to population centroid
            centrality_scores = 1.0 / (
                np.linalg.norm(nearby_coords - centroid, axis=1) + 1.0
            )

            combined = 0.7 * density_scores + 0.3 * centrality_scores
            n_keep = max(required, int(required * self.candidate_multiplier))
            n_keep = min(n_keep, len(nearby))
            top = np.argsort(combined)[::-1][:n_keep]

            all_candidates.update(nearby[top].tolist())

            self.logger.info(
                "  Cluster %d: shortlisted %d lots from %d nearby",
                cluster_id, n_keep, len(nearby),
            )

        shortlisted = np.array(sorted(all_candidates))
        self.logger.info(
            "Total shortlisted: %d lots (from %d original) — %.0f%% reduction",
            len(shortlisted),
            len(self.lot_coords),
            (1 - len(shortlisted) / len(self.lot_coords)) * 100,
        )
        return shortlisted

    # ======================================================================
    # Phase 3 — Global greedy selection + swap-based local search
    # ======================================================================

    def _optimise_global(
        self, shortlisted_indices: np.ndarray, total_required: int
    ) -> np.ndarray:
        k = min(total_required, len(shortlisted_indices))
        candidate_coords = self.lot_coords[shortlisted_indices]

        # Build distance matrix: all residents × shortlisted lots
        self.logger.info(
            "Computing distance matrix: %d residents × %d candidates",
            len(self.res_coords), len(candidate_coords),
        )
        dist_matrix = np.linalg.norm(
            self.res_coords[:, None] - candidate_coords[None, :], axis=2
        )

        # Greedy initial selection
        selected_local = self._greedy_select(dist_matrix, k)
        greedy_obj = self._objective(dist_matrix, selected_local)
        self.logger.info("Greedy solution: avg nearest distance = %.0f m", greedy_obj)

        # Swap refinement
        selected_local = self._swap_refine(dist_matrix, selected_local)
        refined_obj = self._objective(dist_matrix, selected_local)
        improvement = greedy_obj - refined_obj
        self.logger.info(
            "After swap refinement: %.0f m (improved by %.0f m / %.1f%%)",
            refined_obj, improvement, improvement / greedy_obj * 100,
        )

        return shortlisted_indices[selected_local]

    def _greedy_select(self, dist_matrix: np.ndarray, k: int) -> List[int]:
        """Greedy facility selection minimising average nearest distance."""
        n_res, n_lots = dist_matrix.shape

        first = int(np.argmin(dist_matrix.mean(axis=0)))
        selected = [first]
        current_nearest = dist_matrix[:, first].copy()

        for step in range(1, k):
            mask = np.ones(n_lots, dtype=bool)
            mask[selected] = False
            candidate_dists = dist_matrix[:, mask]

            new_nearest = np.minimum(current_nearest[:, None], candidate_dists)
            avg_new = new_nearest.mean(axis=0)
            best_local = int(np.argmin(avg_new))

            global_idx = np.where(mask)[0][best_local]
            selected.append(int(global_idx))
            current_nearest = np.minimum(current_nearest, dist_matrix[:, global_idx])

            if (step + 1) % 10 == 0:
                self.logger.info(
                    "  Greedy step %d/%d — avg distance %.0f m",
                    step + 1, k, float(current_nearest.mean()),
                )

        return selected

    def _swap_refine(self, dist_matrix: np.ndarray, selected: List[int]) -> List[int]:
        """Teitz–Bart swap heuristic: iteratively try replacing each selected
        lot with an unselected candidate; keep swaps that improve the objective."""
        n_lots = dist_matrix.shape[1]
        selected = list(selected)
        best_obj = self._objective(dist_matrix, selected)

        for iteration in range(self.swap_max_iterations):
            improved = False

            for i in range(len(selected)):
                lot_out = selected[i]
                unselected = [j for j in range(n_lots) if j not in selected]

                # Vectorised swap evaluation: for each candidate replacement,
                # compute the new objective without materialising full selections.
                # Current nearest distances (without lot_out):
                remaining = [s for s in selected if s != lot_out]
                nearest_without = dist_matrix[:, remaining].min(axis=1)

                # For each candidate in, new nearest = min(nearest_without, dist_to_candidate)
                candidate_dists = dist_matrix[:, unselected]  # (n_res, n_unselected)
                new_nearest = np.minimum(nearest_without[:, None], candidate_dists)
                avg_objs = new_nearest.mean(axis=0)

                best_swap = int(np.argmin(avg_objs))
                if avg_objs[best_swap] < best_obj - 1.0:
                    selected[i] = unselected[best_swap]
                    best_obj = avg_objs[best_swap]
                    improved = True
                    self.logger.info(
                        "  Swap iteration %d: replaced lot → new avg %.0f m",
                        iteration + 1, best_obj,
                    )
                    break

            if not improved:
                self.logger.info(
                    "Swap refinement converged after %d iterations", iteration + 1
                )
                break

        return selected

    @staticmethod
    def _objective(dist_matrix: np.ndarray, selected: List[int]) -> float:
        return float(dist_matrix[:, selected].min(axis=1).mean())

    # ======================================================================
    # Phase 4 — Capacity-aware assignment & reporting
    # ======================================================================

    def _assign_residents(
        self, selected_indices: np.ndarray
    ) -> Tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
        selected_coords = self.lot_coords[selected_indices]
        tree = cKDTree(selected_coords)

        capacity = np.zeros(len(selected_indices), dtype=int)
        assigned_lot = np.full(len(self.res_coords), -1, dtype=int)
        assigned_dist = np.full(len(self.res_coords), np.nan)

        # Assign closest-first so nearby residents aren't displaced
        all_dists, _ = tree.query(self.res_coords, k=1)
        order = np.argsort(all_dists)

        k_query = len(selected_indices)
        for i in order:
            dists, idxs = tree.query(self.res_coords[i], k=k_query)
            dists = np.atleast_1d(dists)
            idxs = np.atleast_1d(idxs)

            for d, j in zip(dists, idxs):
                if capacity[j] < self.max_citizens_per_point:
                    capacity[j] += 1
                    assigned_lot[i] = int(selected_indices[j])
                    assigned_dist[i] = float(d)
                    break

        gdf_selected = self.gdf_parking_lots.iloc[selected_indices].copy()
        gdf_selected["capacity_used"] = capacity

        gdf_assigned = self.gdf_residents.copy()
        gdf_assigned["assigned_parking_lot"] = assigned_lot
        gdf_assigned["distance_to_parking"] = assigned_dist

        avg = np.nanmean(assigned_dist)
        pct = (assigned_dist <= 1000).sum() / len(assigned_dist) * 100
        self.logger.info(
            "Assignment complete: avg %.0f m, %.1f%% within 1 km", avg, pct
        )
        return gdf_selected, gdf_assigned

    def _generate_report(self, gdf_assigned: gpd.GeoDataFrame) -> pd.DataFrame:
        rows: List[Dict] = []

        if "gemeentenaam" in gdf_assigned.columns:
            for gemeente, grp in gdf_assigned.groupby("gemeentenaam"):
                d = grp["distance_to_parking"].values
                rows.append(
                    {
                        "gemeentenaam": gemeente,
                        "n_residents": len(grp),
                        "n_lots_used": int(grp["assigned_parking_lot"].nunique()),
                        "avg_distance_m": round(float(np.nanmean(d)), 1),
                        "median_distance_m": round(float(np.nanmedian(d)), 1),
                        "max_distance_m": round(float(np.nanmax(d)), 1),
                        "pct_within_1km": round(
                            float((d <= 1000).sum() / len(d) * 100), 1
                        ),
                    }
                )

        d_all = gdf_assigned["distance_to_parking"].values
        rows.append(
            {
                "gemeentenaam": "TOTAL",
                "n_residents": len(gdf_assigned),
                "n_lots_used": int(gdf_assigned["assigned_parking_lot"].nunique()),
                "avg_distance_m": round(float(np.nanmean(d_all)), 1),
                "median_distance_m": round(float(np.nanmedian(d_all)), 1),
                "max_distance_m": round(float(np.nanmax(d_all)), 1),
                "pct_within_1km": round(
                    float((d_all <= 1000).sum() / len(d_all) * 100), 1
                ),
            }
        )

        return pd.DataFrame(rows)

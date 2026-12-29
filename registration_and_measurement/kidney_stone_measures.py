#!/usr/bin/env python3
"""
kidney_stone_measures.py

Single-scan kidney stone measurement pipeline (no registration).

For each NIfTI file:
  1. Load CT + kidney mask
  2. Orient to RAS
  3. Split into left / right kidneys  (solitary kidney safe — one side may be None)
  4. Segment stones per kidney
  5. Run stent filter (with revert guard)
  6. Compute morphological + intensity + SI/LR quantile measures
  7. False positive filter (flatness==0, SI/LR at boundary)
  8. Artifact filter (voxel count, aspect ratio)
  9. Output long-format CSV: one row per stone per kidney

Solitary kidney behaviour:
  - If the mask contains only 1 kidney label, the present kidney is
    processed normally and a blank "No Stone" row is NOT inserted for
    the absent side — the output simply has no row for that laterality.
  - If the mask contains 0 labels a ValueError is raised (truly bad mask).

Usage (via runner):
  python run_single_measures.py --manifest manifest.csv --output output_dir

Direct CLI:
  python kidney_stone_measures.py \\
      -i /path/to/scan.nii.gz \\
      -o /path/to/output_folder \\
      --nsigma 4.0
"""

import argparse
import os
import heapq
import numpy as np
import scipy
import scipy.ndimage
import pandas as pd
import SimpleITK as sitk


def maybe_mkdir(p):
    os.makedirs(p, exist_ok=True)


class KidneystoneMeasures:
    def __init__(self,
                 boundary_buffer_mm: float = 0.0,
                 stent_outside_fraction: float = 0.2,
                 stent_intensity_connect_sigma: float = 2.0,
                 min_voxels: int = 6,
                 max_aspect_ratio: float = 7.0):
        self.boundary_buffer_mm            = float(boundary_buffer_mm)
        self.stent_outside_fraction        = float(stent_outside_fraction)
        self.stent_intensity_connect_sigma = float(stent_intensity_connect_sigma)
        self.min_voxels                    = int(min_voxels)
        self.max_aspect_ratio              = float(max_aspect_ratio)

    # ------------------------------------------------------------------ #
    #  Convex hull fill                                                    #
    # ------------------------------------------------------------------ #
    def flood_fill_hull(self, image):
        points = np.transpose(np.where(image))
        if points.shape[0] < 4:
            out = np.zeros_like(image)
            if points.shape[0] > 0:
                out[tuple(points.T)] = 1
            return out
        try:
            hull = scipy.spatial.ConvexHull(points)
            deln = scipy.spatial.Delaunay(points[hull.vertices])
            idx  = np.stack(np.indices(image.shape), axis=-1)
            out_idx = np.nonzero(deln.find_simplex(idx) + 1)
            out_img = np.zeros(image.shape)
            out_img[out_idx] = 1
            return out_img
        except Exception:
            out = np.zeros_like(image)
            if points.shape[0] > 0:
                out[tuple(points.T)] = 1
            return out

    # ------------------------------------------------------------------ #
    #  Labelmap helpers                                                    #
    # ------------------------------------------------------------------ #
    def refine_labelmap(self, image):
        bopening = sitk.BinaryOpeningByReconstructionImageFilter()
        label    = sitk.ConnectedComponentImageFilter()
        pixelID  = 1
        caster   = sitk.CastImageFilter()
        caster.SetOutputPixelType(pixelID)
        nmask = image * 0
        nmask = caster.Execute(nmask)
        stats = sitk.LabelShapeStatisticsImageFilter()
        for x in (1, 2):
            tmp = bopening.Execute(image == x)
            tmp = label.Execute(bopening.Execute(tmp))
            stats.Execute(tmp)
            if len(stats.GetLabels()) > 1:
                max_size = 0
                for i in stats.GetLabels():
                    if stats.GetNumberOfPixels(i) > max_size:
                        max_size = stats.GetNumberOfPixels(i)
                relabelMap = {i: 0 for i in stats.GetLabels()
                              if stats.GetNumberOfPixels(i) < max_size}
                tmp = sitk.ChangeLabel(tmp, changeMap=relabelMap)
                tmp = label.Execute(tmp)
            nda   = sitk.GetArrayViewFromImage(tmp)
            chull = self.flood_fill_hull(nda > 0)
            hull  = sitk.GetImageFromArray(chull.astype(np.uint8))
            hull.CopyInformation(image)
            hull  = caster.Execute(hull)
            nmask = nmask + x * hull
        return nmask

    def binary_to_labelmap(self, image):
        bopening    = sitk.BinaryOpeningByReconstructionImageFilter()
        label       = sitk.ConnectedComponentImageFilter()
        mask        = label.Execute(bopening.Execute(image))
        shape_stats = sitk.LabelShapeStatisticsImageFilter()
        shape_stats.ComputeOrientedBoundingBoxOn()
        shape_stats.Execute(mask)
        pixelID = 1
        caster  = sitk.CastImageFilter()
        caster.SetOutputPixelType(pixelID)
        nmask = caster.Execute(mask * 0)
        for x in shape_stats.GetLabels():
            tmp   = mask == x
            nda   = sitk.GetArrayViewFromImage(tmp)
            chull = self.flood_fill_hull(nda > 0)
            hull  = sitk.GetImageFromArray(chull.astype(np.uint8))
            hull.CopyInformation(mask)
            hull  = caster.Execute(hull)
            nmask = nmask + x * hull
        return label.Execute(nmask)

    def mask_fill(self, kidney_label, shape_stats, image):
        pixelID = kidney_label.GetPixelIDValue()
        caster  = sitk.CastImageFilter()
        caster.SetOutputPixelType(pixelID)
        kidney_contour = caster.Execute(kidney_label * 0)
        scon = sitk.SimpleContourExtractorImageFilter()
        for i in shape_stats.GetLabels():
            scon.SetInputForegroundValue(i)
            kidney_contour = (kidney_contour
                              + i * caster.Execute(scon.Execute(kidney_label)))
        mask = (kidney_label
                * caster.Execute(image > 0)
                * caster.Execute(kidney_contour == 0))
        bfill  = sitk.BinaryFillholeImageFilter()
        bclose = sitk.BinaryMorphologicalClosingImageFilter()
        for x in shape_stats.GetLabels():
            bclose.SetForegroundValue(x)
            bclose.SetKernelRadius(2)
            mask = bclose.Execute(mask)
            bfill.SetForegroundValue(x)
            mask = bfill.Execute(mask)
        return mask

    # ------------------------------------------------------------------ #
    #  Crop kidneys — solitary kidney safe                                 #
    # ------------------------------------------------------------------ #
    def crop_kidneys(self, rimage, nmask):
        """
        Returns (roi1, mask1, roi2, mask2).

        Solitary kidney handling:
          - 0 kidneys  → raises ValueError (truly empty mask).
          - 1 kidney   → present kidney in slot 1, (None, None) for slot 2.
          - 2 kidneys  → normal bilateral behaviour.
          - >2 kidneys → uses first two with a warning.

        Callers must check each (roi, mask) pair for None before use.
        """
        numrois = sitk.MinimumMaximumImageFilter()
        numrois.Execute(nmask)
        nrois = int(numrois.GetMaximum())

        if nrois == 0:
            raise ValueError(
                "Kidney segmentation found 0 kidneys — mask appears empty. "
                "Cannot process this study.")
        elif nrois == 1:
            print("WARNING: Only 1 kidney detected — solitary kidney, "
                  "processing single side only.")
        elif nrois == 2:
            print(f"The number of kidneys = {nrois}")
        else:
            print(f"WARNING: Kidney segmentation found {nrois} kidneys — expected 2. "
                  f"Using first two.")
            nrois = 2

        pixelID    = sitk.sitkUInt8
        tnmask     = sitk.Cast(nmask * 0, pixelID)
        dilate_img = sitk.BinaryDilateImageFilter()
        for x in range(1, nrois + 1):
            tmp = nmask == x
            for _ in range(6):
                tmp = dilate_img.Execute(tmp)
            tnmask = tnmask + x * tmp

        label_stats = sitk.LabelStatisticsImageFilter()
        label_stats.Execute(rimage, tnmask)
        cropper = sitk.RegionOfInterestImageFilter()

        def _crop(label_id):
            """Crop one kidney label. Returns (roi, mask) or (None, None) if absent."""
            ls = sitk.LabelShapeStatisticsImageFilter()
            ls.Execute(nmask == label_id)
            if not ls.GetLabels() or ls.GetNumberOfPixels(1) == 0:
                return None, None
            ls2 = sitk.LabelShapeStatisticsImageFilter()
            ls2.Execute(tnmask == label_id)
            if not ls2.GetLabels():
                return None, None
            box = label_stats.GetRegion(label_id)
            cropper.SetIndex(box[0:3])
            cropper.SetSize(box[3:6])
            return cropper.Execute(rimage), cropper.Execute(nmask)

        roi1, mask1 = _crop(1)
        roi2, mask2 = _crop(2) if nrois >= 2 else (None, None)

        return roi1, mask1, roi2, mask2

    # ------------------------------------------------------------------ #
    #  Stone segmentation                                                  #
    # ------------------------------------------------------------------ #
    def segment_stones(self, rimage, nmask, nsigma):
        label_intensity_stats = sitk.LabelStatisticsImageFilter()
        label_intensity_stats.SetUseHistograms(True)
        label_intensity_stats.Execute(rimage, (nmask > 0) & (rimage > 1.0e-6))
        mean_value  = label_intensity_stats.GetMean(1)
        sigma_value = label_intensity_stats.GetSigma(1)
        threshold   = mean_value + nsigma * sigma_value
        labeled_stones = sitk.ConnectedComponent(rimage > threshold)
        shape_stats    = sitk.LabelShapeStatisticsImageFilter()
        shape_stats.Execute(labeled_stones)
        kidney_mask_np = sitk.GetArrayFromImage(nmask)
        stones_np      = sitk.GetArrayFromImage(labeled_stones)
        relabelMap = {}
        for lbl in shape_stats.GetLabels():
            stone_mask               = (stones_np == lbl)
            num_voxels_total         = np.sum(stone_mask)
            num_voxels_inside_kidney = np.sum(stone_mask & (kidney_mask_np > 0))
            if num_voxels_inside_kidney == 0:
                relabelMap[lbl] = 0
                print(f"  Excluding stone {lbl}: entirely outside kidney mask")
                continue
            if num_voxels_inside_kidney < num_voxels_total:
                relabelMap[lbl] = 0
                print(f"  Excluding stone {lbl}: "
                      f"{num_voxels_total - num_voxels_inside_kidney} voxels outside kidney")
                continue
            if shape_stats.GetPhysicalSize(lbl) < 8.0:
                relabelMap[lbl] = 0

        filtered = sitk.ChangeLabel(labeled_stones, changeMap=relabelMap)
        filtered = sitk.ConnectedComponent(filtered)
        return sitk.Cast(filtered, sitk.sitkUInt8)

    # ------------------------------------------------------------------ #
    #  SI / LR quantile helpers                                            #
    # ------------------------------------------------------------------ #
    def _largest_cc(self, mask_uint8: sitk.Image) -> sitk.Image:
        cc = sitk.ConnectedComponent(mask_uint8)
        if sitk.GetArrayViewFromImage(cc).max() == 0:
            return mask_uint8 * 0
        lab = sitk.RelabelComponent(cc, sortByObjectSize=True)
        return sitk.Cast(lab == 1, sitk.sitkUInt8)

    def _build_skeleton_graph(self, skel_arr, spacing):
        idxs = np.argwhere(skel_arr > 0)
        if idxs.size == 0:
            return None, None
        index_map = {tuple(p): i for i, p in enumerate(map(tuple, idxs))}
        offs = [(dz, dy, dx)
                for dz in (-1, 0, 1)
                for dy in (-1, 0, 1)
                for dx in (-1, 0, 1)
                if not (dz == dy == dx == 0)]
        neighbors = [[] for _ in range(len(idxs))]
        for i, (z, y, x) in enumerate(idxs):
            for dz, dy, dx in offs:
                q = (z + dz, y + dy, x + dx)
                j = index_map.get(q)
                if j is None:
                    continue
                w = float(np.linalg.norm([abs(dx) * spacing[0],
                                          abs(dy) * spacing[1],
                                          abs(dz) * spacing[2]]))
                neighbors[i].append((j, w))
        return idxs[:, ::-1].astype(np.float64), neighbors

    def _indices_to_physical(self, xyz_idx, image: sitk.Image):
        spacing = np.asarray(image.GetSpacing(), dtype=np.float64)
        origin  = np.asarray(image.GetOrigin(),  dtype=np.float64)
        D       = np.asarray(image.GetDirection(), dtype=np.float64).reshape(3, 3)
        return (D @ (xyz_idx * spacing).T).T + origin

    def _dijkstra(self, neighbors, start):
        N      = len(neighbors)
        dist   = [np.inf] * N
        parent = [-1]    * N
        dist[start] = 0.0
        pq = [(0.0, start)]
        while pq:
            d, u = heapq.heappop(pq)
            if d != dist[u]:
                continue
            for v, w in neighbors[u]:
                nd = d + w
                if nd < dist[v]:
                    dist[v]   = nd
                    parent[v] = u
                    heapq.heappush(pq, (nd, v))
        return dist, parent

    def _extract_longest_path(self, neighbors):
        if not neighbors:
            return None
        d0, _ = self._dijkstra(neighbors, 0)
        a     = int(np.nanargmax(d0))
        d1, _ = self._dijkstra(neighbors, a)
        b     = int(np.nanargmax(d1))
        _, parent = self._dijkstra(neighbors, a)
        path, cur = [], b
        while cur != -1:
            path.append(cur)
            if cur == a:
                break
            cur = parent[cur]
        return list(reversed(path))

    def _principal_frame_and_samples(self, kidney_mask_img: sitk.Image):
        arr = (sitk.GetArrayFromImage(kidney_mask_img) > 0).astype(np.uint8)
        arr_img = sitk.GetImageFromArray(arr)
        arr_img.CopyInformation(kidney_mask_img)
        cc = sitk.ConnectedComponent(arr_img)
        if sitk.GetArrayViewFromImage(cc).max() == 0:
            return None
        cc     = sitk.RelabelComponent(cc, sortByObjectSize=True)
        kidney = sitk.Cast(cc == 1, sitk.sitkUInt8)
        ls = sitk.LabelShapeStatisticsImageFilter()
        ls.ComputeOrientedBoundingBoxOn()
        ls.Execute(kidney)
        if not ls.GetLabels():
            return None
        
        axes   = np.array(ls.GetPrincipalAxes(ls.GetLabels()[0])).reshape(3, 3)
        # SimpleITK returns eigenvectors as ROWS, ascending eigenvalue:
        # row 2 = long axis, row 1 = width/LR axis
        v_long = axes[2, :].astype(np.float64)
        v_lr   = axes[1, :].astype(np.float64)
        v_long /= np.linalg.norm(v_long) + 1e-12
        v_lr    = v_lr - (v_lr @ v_long) * v_long      # de-couple LR from long axis
        v_lr   /= np.linalg.norm(v_lr) + 1e-12
        
        if v_long[2] < 0: v_long = -v_long
        if v_lr[0]   < 0: v_lr   = -v_lr
        vox_zyx = np.argwhere(sitk.GetArrayFromImage(kidney) > 0)
        idx_xyz = np.stack([vox_zyx[:, 2], vox_zyx[:, 1], vox_zyx[:, 0]], axis=1).astype(np.float64)
        phys    = self._indices_to_physical(idx_xyz, kidney)
        center  = phys.mean(axis=0)
        return center, v_long, v_lr, (phys - center) @ v_long, (phys - center) @ v_lr

    @staticmethod
    def _percentile_of_value(value: float, samples: np.ndarray) -> float:
        if samples is None or samples.size == 0:
            return np.nan
        s    = np.sort(samples)
        rank = 0.5 * (np.searchsorted(s, value, 'left') + np.searchsorted(s, value, 'right'))
        return float(rank / len(s))

    def _si_quantile_from_skeleton(self, kidney_mask_img: sitk.Image):
        spacing = kidney_mask_img.GetSpacing()
        kid     = self._largest_cc(sitk.Cast(kidney_mask_img > 0, sitk.sitkUInt8))
        try:
            skel = sitk.BinaryThinning(kid)
        except Exception:
            return None
        skel_arr = sitk.GetArrayFromImage(skel)
        if skel_arr.max() == 0:
            return None
        idx_xyz_vox, neighbors = self._build_skeleton_graph(skel_arr, spacing)
        if idx_xyz_vox is None:
            return None
        skel_phys = self._indices_to_physical(idx_xyz_vox, kidney_mask_img)
        path = self._extract_longest_path(neighbors)
        if not path or len(path) < 2:
            return None
        line_phys = skel_phys[path]
        seglen    = np.linalg.norm(np.diff(line_phys, axis=0), axis=1)
        cum       = np.concatenate([[0.0], np.cumsum(seglen)])
        total     = float(cum[-1])
        if total <= 0:
            return None
        if line_phys[0, 2] > line_phys[-1, 2]:
            line_phys = line_phys[::-1].copy()
            cum       = np.concatenate([[0.0], np.cumsum(seglen[::-1])])

        def f(centroid_phys):
            c = np.asarray(centroid_phys, dtype=np.float64)
            j = int(np.argmin(np.sum((line_phys - c) ** 2, axis=1)))
            return max(0.0, min(1.0, float(cum[j]) / total))

        return f
    
    def _si_quantile_geometric(self, kidney_mask_img: sitk.Image):
        """
        SI = geometric height on the stood-up mask (0 = inferior tip,
        1 = superior tip). Long axis via eigh (unambiguous). Returns
        f(centroid_phys) -> si_frac in [0,1], or None if degenerate.
        """
        kid = self._largest_cc(sitk.Cast(kidney_mask_img > 0, sitk.sitkUInt8))
        vox_zyx = np.argwhere(sitk.GetArrayFromImage(kid) > 0)
        if vox_zyx.shape[0] < 2:
            return None
        idx_xyz = vox_zyx[:, ::-1].astype(np.float64)
        phys    = self._indices_to_physical(idx_xyz, kid)
        center  = phys.mean(axis=0)
        X       = phys - center
        _, evecs = np.linalg.eigh(np.cov(X.T))
        v_long   = evecs[:, -1]
        v_long  /= np.linalg.norm(v_long) + 1e-12
        if v_long[2] < 0:                       # +Z superior in RAS
            v_long = -v_long
        si_all = X @ v_long
        si_min, si_max = float(si_all.min()), float(si_all.max())
        rng = si_max - si_min
        if rng <= 0:
            return None

        def f(centroid_phys):
            si_val = float((np.asarray(centroid_phys, np.float64) - center) @ v_long)
            return max(0.0, min(1.0, (si_val - si_min) / rng))

        return f        

    # ------------------------------------------------------------------ #
    #  Stone measures                                                      #
    # ------------------------------------------------------------------ #
    def stone_measures(self, rimage, mask, kidney_mask_for_axis: sitk.Image):
        shape_stats = sitk.LabelShapeStatisticsImageFilter()
        shape_stats.ComputeOrientedBoundingBoxOn()
        shape_stats.Execute(mask)
        intensity_stats = sitk.LabelIntensityStatisticsImageFilter()
        intensity_stats.Execute(mask, rimage)
        if not shape_stats.GetLabels():
            return pd.DataFrame({'No stone (> 8mm^3) is identified': []})
        print(f"  Number of stones: {max(shape_stats.GetLabels())}")


        # SI: geometric height primary; PCA percentile fallback if it fails
        f_si_geom = self._si_quantile_geometric(kidney_mask_for_axis)
        pf        = self._principal_frame_and_samples(kidney_mask_for_axis)
        
        if pf is not None:
            center, v_long, v_lr, si_samples, lr_samples = pf
        else:
            center = v_long = v_lr = si_samples = lr_samples = None

        def si_q_pca(c):
            if pf is None: return np.nan
            return self._percentile_of_value(float((np.asarray(c) - center) @ v_long), si_samples)

        def lr_q_pca(c):
            if pf is None: return np.nan
            return self._percentile_of_value(float((np.asarray(c) - center) @ v_lr), lr_samples)

        rows = []
        for i in shape_stats.GetLabels():
            centroid = shape_stats.GetCentroid(i)
            
            si_q     = f_si_geom(centroid) if f_si_geom is not None else si_q_pca(centroid)
            
            lr_q     = lr_q_pca(centroid)
            eed      = shape_stats.GetEquivalentEllipsoidDiameter(i)
            if all(v == 0.0 for v in eed):
                eed = None
            rows.append({
                "Volume (mm^3)":                          shape_stats.GetPhysicalSize(i),
                "Number Of Voxels":                       shape_stats.GetNumberOfPixels(i),
                "Oriented Bounding Box Minimum Size(mm)": shape_stats.GetOrientedBoundingBoxSize(i)[0],
                "Oriented Bounding Box Median Size(mm)":  shape_stats.GetOrientedBoundingBoxSize(i)[1],
                "Oriented Bounding Box Maximum Size(mm)": shape_stats.GetOrientedBoundingBoxSize(i)[2],
                "Centroid":                               centroid,
                "Equivalent Ellipsoid Diameter (mm)":     eed,
                "Equivalent Spherical Radius (mm)":       shape_stats.GetEquivalentSphericalRadius(i),
                "Roundness":                              shape_stats.GetRoundness(i),
                "Elongation":                             shape_stats.GetElongation(i),
                "Flatness":                               shape_stats.GetFlatness(i),
                "Intensity Mean":                         intensity_stats.GetMean(i),
                "Intensity Std":                          intensity_stats.GetStandardDeviation(i),
                "Intensity Maximum":                      intensity_stats.GetMaximum(i),
                "Intensity Minimum":                      intensity_stats.GetMinimum(i),
                "Intensity Median":                       intensity_stats.GetMedian(i),
                "SI_quantile":                            si_q,
                "LR_quantile":                            lr_q,
            })

        stats = pd.DataFrame(rows).sort_values("Number Of Voxels", ascending=False)

        # ── False positive filter ─────────────────────────────────────────
        n_before = len(stats)
        stats = stats[
            (stats["Flatness"] != 0.0) &
            (~stats["SI_quantile"].isin([0.0, 1.0])) &
            (~stats["LR_quantile"].isin([0.0, 1.0]))
        ].copy()
        if len(stats) != n_before:
            print(f"  False positive filter: removed {n_before - len(stats)} "
                  f"component(s) (flatness=0 or SI/LR quantile at boundary)")

        # ── Voxel count filter ────────────────────────────────────────────
        n_before = len(stats)
        stats = stats[stats["Number Of Voxels"] >= self.min_voxels].copy()
        if len(stats) != n_before:
            print(f"  Voxel filter: removed {n_before - len(stats)} "
                  f"component(s) with fewer than {self.min_voxels} voxels")

        # ── Aspect ratio filter ───────────────────────────────────────────
        n_before = len(stats)

        def _aspect_ratio(row):
            eed = row["Equivalent Ellipsoid Diameter (mm)"]
            try:
                if isinstance(eed, tuple) and len(eed) == 3:
                    diams = list(eed)
                elif isinstance(eed, str):
                    diams = list(map(float, eed.strip("()[] ").split(",")))
                else:
                    raise ValueError("no ellipsoid")
                d_min = min(diams)
                d_max = max(diams)
                if d_min <= 0:
                    raise ValueError("zero min diameter")
                return d_max / d_min
            except Exception:
                try:
                    d_min = float(row["Oriented Bounding Box Minimum Size(mm)"])
                    d_max = float(row["Oriented Bounding Box Maximum Size(mm)"])
                    return float("inf") if d_min <= 0 else d_max / d_min
                except Exception:
                    return float("nan")

        aspect_ratios = stats.apply(_aspect_ratio, axis=1)
        ar_mask = aspect_ratios.isna() | (aspect_ratios <= self.max_aspect_ratio)
        stats   = stats[ar_mask].copy()
        if len(stats) != n_before:
            worst = aspect_ratios[~ar_mask].max()
            print(f"  Aspect ratio filter: removed {n_before - len(stats)} "
                  f"component(s) with aspect ratio > {self.max_aspect_ratio} "
                  f"(worst={worst:.1f})")

        if stats.empty:
            return pd.DataFrame({"No stone (> 8mm^3) is identified": []})

        return stats

    # ------------------------------------------------------------------ #
    #  Traversal stent filter                                              #
    # ------------------------------------------------------------------ #
    def _voxel_radius_from_mm(self, spacing, mm):
        if mm <= 0:
            return (0, 0, 0)
        return tuple(max(1, int(round(mm / float(s)))) for s in spacing)

    def traversal_stent_filter(self, label_img, kidney_mask_filled, full_image, label="unknown"):
        arr_labels = sitk.GetArrayFromImage(label_img)
        arr_mask   = sitk.GetArrayFromImage(sitk.Cast(kidney_mask_filled > 0, sitk.sitkUInt8))
        arr_img    = sitk.GetArrayFromImage(sitk.Cast(full_image, sitk.sitkFloat32))

        if self.boundary_buffer_mm > 0:
            rad    = self._voxel_radius_from_mm(full_image.GetSpacing(), self.boundary_buffer_mm)
            struct = np.ones([2 * r + 1 for r in rad], dtype=bool)
            arr_mask_buffered = scipy.ndimage.binary_dilation(
                arr_mask.astype(bool), structure=struct).astype(np.uint8)
        else:
            arr_mask_buffered = arr_mask

        kidney_voxels = arr_img[(arr_mask.astype(bool)) & (arr_img > 1e-6)]
        if kidney_voxels.size == 0:
            print(f"  WARNING [{label}]: empty kidney mask — skipping stent filter.")
            return label_img

        mu          = float(kidney_voxels.mean())
        sigma       = float(kidney_voxels.std())
        connect_thr = mu + self.stent_intensity_connect_sigma * sigma
        arr_bright  = (arr_img >= connect_thr).astype(np.uint8)
        full_cc, _  = scipy.ndimage.label(arr_bright)

        shp = sitk.LabelShapeStatisticsImageFilter()
        shp.Execute(label_img)

        to_remove = []
        for comp_id in shp.GetLabels():
            seed_mask   = (arr_labels == comp_id)
            touched_ids = np.unique(full_cc[seed_mask])
            touched_ids = touched_ids[touched_ids != 0]
            if touched_ids.size == 0:
                continue
            connected_bright = np.isin(full_cc, touched_ids)
            total_voxels     = int(connected_bright.sum())
            outside_voxels   = int((connected_bright & (arr_mask_buffered == 0)).sum())
            if total_voxels == 0:
                continue
            outside_fraction = outside_voxels / total_voxels
            if outside_fraction > self.stent_outside_fraction:
                print(f"  [{label}] Stone {comp_id} REMOVED — "
                      f"{outside_fraction * 100:.1f}% outside kidney. Classified as stent.")
                to_remove.append(comp_id)
            else:
                print(f"  [{label}] Stone {comp_id} KEPT — "
                      f"{outside_fraction * 100:.1f}% outside kidney.")

        if not to_remove:
            return label_img

        filtered = sitk.ConnectedComponentImageFilter().Execute(
            sitk.ChangeLabel(label_img, changeMap={i: 0 for i in to_remove}))

        # Revert guard
        if (sitk.GetArrayFromImage(filtered).max() == 0
                and sitk.GetArrayFromImage(label_img).max() > 0):
            print(f"  WARNING [{label}]: stent filter removed ALL stones — reverting.")
            return label_img

        return filtered

    # ------------------------------------------------------------------ #
    #  Per-kidney pipeline                                                 #
    # ------------------------------------------------------------------ #
    def compute_stone_measures(self, image, kidney_mask, nsigma=4.0):
        kidney_label = self.binary_to_labelmap(kidney_mask)
        shape_stats  = sitk.LabelShapeStatisticsImageFilter()
        shape_stats.ComputeOrientedBoundingBoxOn()
        shape_stats.Execute(kidney_label)
        kidney_label = self.mask_fill(kidney_label, shape_stats, image)
        stone_label  = self.segment_stones(image, kidney_label, nsigma)
        n_before     = int(sitk.GetArrayFromImage(stone_label).max())
        if n_before > 0:
            stone_label = self.traversal_stent_filter(
                stone_label, kidney_label, image, label="kidney")
        print(f"  Stent filter: {n_before} → "
              f"{int(sitk.GetArrayFromImage(stone_label).max())} stone components")
        stone_features = self.stone_measures(image, stone_label, kidney_label)
        return kidney_label, stone_label, stone_features

    # ------------------------------------------------------------------ #
    #  Ellipsoid extraction (robust)                                       #
    # ------------------------------------------------------------------ #
    @staticmethod
    def extract_ellipsoid(value):
        """
        Unpack GetEquivalentEllipsoidDiameter output in any form.
        Returns (None, None, None) for degenerate (0,0,0) or unparseable input.
        Returns (Orthogonal, Width, Length) = (index[2], index[1], index[0]).
        """
        try:
            if isinstance(value, str):
                value = value.strip()
                if value.startswith('[') and value.endswith(']'):
                    value = value[1:-1].strip()
                if value.startswith('(') and value.endswith(')'):
                    extracted = tuple(map(float, value.strip('()').split(',')))
                    if len(extracted) >= 3:
                        if all(v == 0.0 for v in extracted):
                            return None, None, None
                        return extracted[2], extracted[1], extracted[0]
                return None, None, None
            if isinstance(value, list) and len(value) > 0:
                value = value[0]
            if isinstance(value, tuple) and len(value) >= 3:
                if all(v == 0.0 for v in value):
                    return None, None, None
                return value[2], value[1], value[0]
        except Exception as e:
            print(f"  Error extracting ellipsoid values: {e}")
        return None, None, None

    # ------------------------------------------------------------------ #
    #  Helper: process one kidney side                                     #
    # ------------------------------------------------------------------ #
    def _process_one_kidney(self, roi, mask, laterality, study_id,
                             input_file, nsigma):
        """
        Run the full stone-measure pipeline for a single kidney ROI.

        Returns a list of row dicts ready to be concatenated into the
        output DataFrame.  Returns an empty list if roi/mask is None
        (absent kidney — caller should not insert a blank row for it).
        """
        if roi is None or mask is None:
            print(f"\n--- {laterality} kidney absent (solitary kidney) — skipping. ---")
            return []

        print(f"\n--- {laterality} kidney ---")

        # Isolate the kidney's own label from the cropped mask
        # (the cropped mask may still contain the other label value)
        mask_binary = sitk.Cast(mask > 0, sitk.sitkUInt8)
        arr = sitk.GetArrayFromImage(mask_binary)
        if arr.max() == 0:
            print(f"  WARNING: {laterality} kidney mask is empty — skipping.")
            return []

        _, _, features = self.compute_stone_measures(roi, mask_binary, nsigma)

        # No stones found — return a single blank row for this side
        if features.empty or "No stone" in features.columns[0]:
            return [{
                "study_id":   study_id,
                "laterality": laterality,
                "file":       input_file,
            }]

        rows = []
        for _, srow in features.iterrows():
            row = srow.to_dict()
            row["study_id"]   = study_id
            row["laterality"] = laterality
            row["file"]       = input_file

            # Unpack ellipsoid
            eed = row.get("Equivalent Ellipsoid Diameter (mm)")
            orth, width, length = self.extract_ellipsoid(eed)
            row["Orthogonal"] = orth
            row["Width"]      = width
            row["Length"]     = length

            rows.append(row)

        return rows

    # ------------------------------------------------------------------ #
    #  Main entry point                                                    #
    # ------------------------------------------------------------------ #
    def run(self, input_file: str, output_folder: str, nsigma: float = 4.0) -> pd.DataFrame:
        maybe_mkdir(output_folder)

        name     = os.path.basename(input_file).split(".")[0]
        study_id = name.split("_")[0]

        kidney_file = os.path.join(os.path.dirname(input_file), name + "_kidney.nii.gz")
        if not os.path.exists(kidney_file):
            raise FileNotFoundError(f"Kidney mask not found: {kidney_file}")

        reader = sitk.ImageFileReader()
        reader.SetFileName(input_file);  img  = sitk.DICOMOrient(reader.Execute(), "RAS")
        reader.SetFileName(kidney_file); mask = sitk.DICOMOrient(reader.Execute(), "RAS")
        mask.CopyInformation(img)
        mask = self.refine_labelmap(mask)

        # crop_kidneys returns (None, None) for an absent kidney side —
        # no ValueError for solitary kidneys
        roi1, mask1, roi2, mask2 = self.crop_kidneys(img, mask)

        # Process each side; absent sides return [] (no row inserted)
        rows_left  = self._process_one_kidney(roi1, mask1, "Left",  study_id, input_file, nsigma)
        rows_right = self._process_one_kidney(roi2, mask2, "Right", study_id, input_file, nsigma)

        all_rows = rows_left + rows_right

        if not all_rows:
            print("No kidneys could be processed — returning empty DataFrame.")
            results = pd.DataFrame()
        else:
            results = pd.DataFrame(all_rows)

            # ── Bounding box fallback when ellipsoid genuinely unavailable ──
            if (
                "Orthogonal" in results.columns
                and "Oriented Bounding Box Minimum Size(mm)" in results.columns
            ):
                eed_col      = results.get("Equivalent Ellipsoid Diameter (mm)")
                eed_present  = (eed_col.notna() & (eed_col != "")) if eed_col is not None \
                               else pd.Series([False] * len(results))
                needs_fill   = (
                    results["Orthogonal"].isna() &
                    ~eed_present &
                    results["Oriented Bounding Box Minimum Size(mm)"].notna()
                )
                if needs_fill.any():
                    results.loc[needs_fill, "Orthogonal"] = \
                        results.loc[needs_fill, "Oriented Bounding Box Minimum Size(mm)"]
                    results.loc[needs_fill, "Width"]  = \
                        results.loc[needs_fill, "Oriented Bounding Box Median Size(mm)"]
                    results.loc[needs_fill, "Length"] = \
                        results.loc[needs_fill, "Oriented Bounding Box Maximum Size(mm)"]
                    print(f"  Bounding box fallback applied to {needs_fill.sum()} stone(s) "
                          f"with missing ellipsoid diameters.")

            # ── Reorder front columns ────────────────────────────────────────
            front_cols  = ["study_id", "laterality", "file"]
            other_cols  = [c for c in results.columns if c not in front_cols]
            results     = results[front_cols + other_cols].reset_index(drop=True)

        out_path = os.path.join(output_folder, f"{name}_stone_measures.csv")
        results.to_csv(out_path, index=False)
        print(f"\nSaved: {out_path}  ({len(results)} row(s))")

        if not results.empty:
            print(f"Shape: {results.shape}")
            sides_processed = results["laterality"].dropna().unique().tolist()
            print(f"Sides processed: {sides_processed}")

        return results


# --------------------------------------------------------------------------- #
#  CLI                                                                         #
# --------------------------------------------------------------------------- #
def main():
    parser = argparse.ArgumentParser(
        description="Single-scan kidney stone measurement (no registration). "
                    "Solitary kidney safe."
    )
    parser.add_argument("-i",  "--input",   required=True,  help="CT NIfTI file (.nii.gz)")
    parser.add_argument("-o",  "--output",  required=True,  help="Output folder")
    parser.add_argument("-s",  "--nsigma",  type=float, default=4.0,
                        help="Sigmas above kidney mean for stone detection (default 4.0)")
    parser.add_argument("--stent_outside_fraction",        type=float, default=0.2)
    parser.add_argument("--stent_intensity_connect_sigma", type=float, default=2.0)
    parser.add_argument("--boundary_buffer_mm",            type=float, default=0.0)
    parser.add_argument("--min_voxels",                    type=int,   default=6,
                        help="Minimum voxel count to keep a stone (default: 6)")
    parser.add_argument("--max_aspect_ratio",              type=float, default=7.0,
                        help="Max ellipsoid diameter ratio to keep a stone (default: 7.0)")
    args = parser.parse_args()

    runner = KidneystoneMeasures(
        boundary_buffer_mm=args.boundary_buffer_mm,
        stent_outside_fraction=args.stent_outside_fraction,
        stent_intensity_connect_sigma=args.stent_intensity_connect_sigma,
        min_voxels=args.min_voxels,
        max_aspect_ratio=args.max_aspect_ratio,
    )
    runner.run(args.input, args.output, nsigma=args.nsigma)


if __name__ == "__main__":
    main()
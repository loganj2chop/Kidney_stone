#!/usr/bin/env python3
import argparse
import os
import timeit
import ast
import heapq
import numpy as np
import scipy
import scipy.ndimage
import pandas as pd
from scipy.spatial.distance import euclidean
import SimpleITK as sitk


def maybe_mkdir(p):
    os.makedirs(p, exist_ok=True)


class KidneyStoneRegRemoveStents:
    def __init__(self,
                 boundary_buffer_mm: float = 0.0,
                 stent_outside_fraction: float = 0.2,
                 stent_intensity_connect_sigma: float = 2.0,
                 min_voxels: int = 6,               # ← NEW
                 max_aspect_ratio: float = 7.0):    # ← NEW
        self.boundary_buffer_mm            = float(boundary_buffer_mm)
        self.stent_outside_fraction        = float(stent_outside_fraction)
        self.stent_intensity_connect_sigma = float(stent_intensity_connect_sigma)
        self.min_voxels                    = int(min_voxels)        # ← NEW
        self.max_aspect_ratio              = float(max_aspect_ratio)  # ← NEW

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
            idx = np.stack(np.indices(image.shape), axis=-1)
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
        nmask = mask * 0
        nmask = caster.Execute(nmask)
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
        kidney_contour = kidney_label * 0
        kidney_contour = caster.Execute(kidney_contour)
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
    #  Stone segmentation                                                  #
    # ------------------------------------------------------------------ #
    def segment_stones(self, rimage, nmask, nsigma):
        label_intensity_stats = sitk.LabelStatisticsImageFilter()
        label_intensity_stats.SetUseHistograms(True)
        label_intensity_stats.Execute(rimage, (nmask > 0) & (rimage > 1.0e-6))
        mean_value  = label_intensity_stats.GetMean(1)
        sigma_value = label_intensity_stats.GetSigma(1)
        threshold   = mean_value + nsigma * sigma_value
        potential_stones = (rimage > threshold)
        labeled_stones   = sitk.ConnectedComponent(potential_stones)
        shape_stats      = sitk.LabelShapeStatisticsImageFilter()
        shape_stats.Execute(labeled_stones)
        kidney_mask_np = sitk.GetArrayFromImage(nmask)
        stones_np      = sitk.GetArrayFromImage(labeled_stones)
        relabelMap = {}
        for lbl in shape_stats.GetLabels():
            stone_mask               = (stones_np == lbl)
            num_voxels_total         = np.sum(stone_mask)
            num_voxels_inside_kidney = np.sum(stone_mask & (kidney_mask_np > 0))
            if num_voxels_inside_kidney > 0 and num_voxels_inside_kidney < num_voxels_total:
                num_voxels_outside = num_voxels_total - num_voxels_inside_kidney
                if num_voxels_outside > 0:
                    relabelMap[lbl] = 0
                    print(f"Excluding object {lbl}: moved into kidney mask from outside "
                          f"({num_voxels_outside} voxels were outside)")
                    continue
            if shape_stats.GetPhysicalSize(lbl) < 8.0:
                relabelMap[lbl] = 0
        filtered_stones = sitk.ChangeLabel(labeled_stones, changeMap=relabelMap)
        filtered_stones = sitk.ConnectedComponent(filtered_stones)
        return sitk.Cast(filtered_stones, sitk.sitkUInt8)

    # ------------------------------------------------------------------ #
    #  SI / LR location quantiles                                          #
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
                step = np.array([abs(dx) * spacing[0],
                                 abs(dy) * spacing[1],
                                 abs(dz) * spacing[2]], dtype=np.float64)
                w = float(np.linalg.norm(step))
                neighbors[i].append((j, w))
        return idxs[:, ::-1].astype(np.float64), neighbors

    def _indices_to_physical(self, xyz_idx, image: sitk.Image):
        spacing = np.asarray(image.GetSpacing(), dtype=np.float64)
        origin  = np.asarray(image.GetOrigin(),  dtype=np.float64)
        D       = np.asarray(image.GetDirection(), dtype=np.float64).reshape(3, 3)
        return (D @ (xyz_idx * spacing).T).T + origin

    def _dijkstra(self, neighbors, start):
        N = len(neighbors)
        dist = [np.inf] * N
        parent = [-1] * N
        dist[start] = 0.0
        pq = [(0.0, start)]
        while pq:
            d, u = heapq.heappop(pq)
            if d != dist[u]:
                continue
            for v, w in neighbors[u]:
                nd = d + w
                if nd < dist[v]:
                    dist[v] = nd
                    parent[v] = u
                    heapq.heappush(pq, (nd, v))
        return dist, parent

    def _extract_longest_path(self, neighbors):
        if not neighbors:
            return None
        d0, _ = self._dijkstra(neighbors, 0)
        a = int(np.nanargmax(d0))
        d1, _ = self._dijkstra(neighbors, a)
        b = int(np.nanargmax(d1))
        _, parent = self._dijkstra(neighbors, a)
        path = []
        cur = b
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
        lab    = ls.GetLabels()[0]
        axes   = np.array(ls.GetPrincipalAxes(lab)).reshape(3, 3)
        # SimpleITK returns eigenvectors as ROWS, ascending eigenvalue:
        # row 2 = long axis, row 1 = width/LR axis
        v_long = axes[2, :].astype(np.float64)
        v_lr   = axes[1, :].astype(np.float64)
        v_long /= (np.linalg.norm(v_long) + 1e-12)
        v_lr    = v_lr - (v_lr @ v_long) * v_long      # de-couple LR from long axis
        v_lr   /= (np.linalg.norm(v_lr) + 1e-12)      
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
        lo   = np.searchsorted(s, value, side='left')
        hi   = np.searchsorted(s, value, side='right')
        rank = 0.5 * (lo + hi)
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
            seglen    = seglen[::-1].copy()
            cum       = np.concatenate([[0.0], np.cumsum(seglen)])

        def f(centroid_phys):
            c  = np.asarray(centroid_phys, dtype=np.float64)
            d2 = np.sum((line_phys - c) ** 2, axis=1)
            j  = int(np.argmin(d2))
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

    def stone_measures(self, rimage, mask, kidney_mask_for_axis: sitk.Image):
        shape_stats = sitk.LabelShapeStatisticsImageFilter()
        shape_stats.ComputeOrientedBoundingBoxOn()
        shape_stats.Execute(mask)
        intensity_stats = sitk.LabelIntensityStatisticsImageFilter()
        intensity_stats.Execute(mask, rimage)
        if shape_stats.GetLabels() == ():
            return pd.DataFrame({'No stone (> 8mm^3) is identified': []})
        print("number of stones is " + str(max(shape_stats.GetLabels())))
        

        f_si_geom = self._si_quantile_geometric(kidney_mask_for_axis)
        pf        = self._principal_frame_and_samples(kidney_mask_for_axis)

        
        if pf is not None:
            center, v_long, v_lr, si_samples, lr_samples = pf
        else:
            center = v_long = v_lr = si_samples = lr_samples = None

        def si_quantile_from_pca(centroid_phys):
            if pf is None: return np.nan
            c = np.asarray(centroid_phys, dtype=np.float64) - center
            return self._percentile_of_value(float(c @ v_long), si_samples)

        def lr_quantile_from_pca(centroid_phys):
            if pf is None: return np.nan
            c = np.asarray(centroid_phys, dtype=np.float64) - center
            return self._percentile_of_value(float(c @ v_lr), lr_samples)

        stats_list = []
        for i in shape_stats.GetLabels():
            centroid = shape_stats.GetCentroid(i)
            
            si_q     = f_si_geom(centroid) if f_si_geom is not None else si_quantile_from_pca(centroid)
            lr_q     = lr_quantile_from_pca(centroid)
            eed      = shape_stats.GetEquivalentEllipsoidDiameter(i)
            if all(v == 0.0 for v in eed):
                eed = None
            stats_list.append((
                shape_stats.GetPhysicalSize(i),
                shape_stats.GetNumberOfPixels(i),
                shape_stats.GetOrientedBoundingBoxSize(i)[0],
                shape_stats.GetOrientedBoundingBoxSize(i)[1],
                shape_stats.GetOrientedBoundingBoxSize(i)[2],
                centroid, eed,
                shape_stats.GetEquivalentSphericalRadius(i),
                shape_stats.GetRoundness(i),
                shape_stats.GetElongation(i),
                shape_stats.GetFlatness(i),
                intensity_stats.GetMean(i),
                intensity_stats.GetStandardDeviation(i),
                intensity_stats.GetMaximum(i),
                intensity_stats.GetMinimum(i),
                intensity_stats.GetMedian(i),
                si_q, lr_q,
            ))

        cols = ["Volume (mm^3)", "Number Of Voxels",
                "Oriented Bounding Box Minimum Size(mm)",
                "Oriented Bounding Box Median Size(mm)",
                "Oriented Bounding Box Maximum Size(mm)",
                "Centroid", "Equivalent Ellipsoid Diameter (mm)",
                "Equivalent Spherical Radius (mm)",
                "Roundness", "Elongation", "Flatness",
                "Intensity Mean", "Intensity Standard Deviation",
                "Intensity Maximum", "Intensity Minimum", "Intensity Median",
                "SI_quantile", "LR_quantile"]

        stats = pd.DataFrame(data=stats_list, index=shape_stats.GetLabels(), columns=cols)
        stats = stats.sort_values("Number Of Voxels", ascending=False)

        # ── False positive filter ─────────────────────────────────────────
        n_before = len(stats)
        stats = stats[
            (stats["Flatness"] != 0.0) &
            (~stats["SI_quantile"].isin([0.0, 1.0])) &
            (~stats["LR_quantile"].isin([0.0, 1.0]))
        ].copy()
        if len(stats) != n_before:
            print(f"  False positive filter: removed {n_before - len(stats)} component(s) "
                  f"(flatness=0 or SI/LR quantile at boundary)")

        # ── Voxel count filter ── NEW ─────────────────────────────────────
        n_before = len(stats)
        stats = stats[stats["Number Of Voxels"] >= self.min_voxels].copy()
        if len(stats) != n_before:
            print(f"  Voxel filter: removed {n_before - len(stats)} component(s) "
                  f"with fewer than {self.min_voxels} voxels")

        # ── Aspect ratio filter ── NEW ────────────────────────────────────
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
            print(f"  Aspect ratio filter: removed {n_before - len(stats)} component(s) "
                  f"with aspect ratio > {self.max_aspect_ratio} (worst={worst:.1f})")

        if stats.empty:
            return pd.DataFrame({"No stone (> 8mm^3) is identified": []})

        return stats

    def compute_stone_measures(self, image, kidney_mask, nsigma=5.0):
        kidney_label = self.binary_to_labelmap(kidney_mask)
        shape_stats  = sitk.LabelShapeStatisticsImageFilter()
        shape_stats.ComputeOrientedBoundingBoxOn()
        shape_stats.Execute(kidney_label)
        kidney_label  = self.mask_fill(kidney_label, shape_stats, image)
        stone_label   = self.segment_stones(image, kidney_label, nsigma)
        stone_feature = self.stone_measures(image, stone_label, kidney_label)
        pixelID       = kidney_label.GetPixelIDValue()
        caster        = sitk.CastImageFilter()
        caster.SetOutputPixelType(pixelID)
        kidney_contour = caster.Execute(kidney_label * 0)
        return kidney_label, kidney_contour, stone_label, stone_feature

    # ------------------------------------------------------------------ #
    #  Crop kidneys — solitary kidney safe ── NEW                          #
    # ------------------------------------------------------------------ #
    def crop_kidneys(self, rimage, nmask):
        """
        Returns (roi1, mask1, roi2, mask2).
        Solitary kidney: 1 kidney found → slot 1 filled, slot 2 is (None, None).
        0 kidneys → raises ValueError.
        >2 kidneys → uses first two with a warning.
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
            tmp = dilate_img.Execute(dilate_img.Execute(dilate_img.Execute(tmp)))
            tmp = dilate_img.Execute(dilate_img.Execute(dilate_img.Execute(tmp)))
            tnmask = tnmask + x * tmp

        label_stats = sitk.LabelStatisticsImageFilter()
        label_stats.Execute(rimage, tnmask)

        cropper = sitk.RegionOfInterestImageFilter()

        def _crop(label_id):
            """Returns (roi, mask) or (None, None) if label is absent."""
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
    #  Registration                                                        #
    # ------------------------------------------------------------------ #
    def img_reg(self, fixed_image, fixed_image_mask, moving_image, moving_image_mask):
        registration_method = sitk.ImageRegistrationMethod()
        registration_method.SetMetricAsANTSNeighborhoodCorrelation(3)
        registration_method.SetMetricSamplingStrategy(registration_method.RANDOM)
        registration_method.SetMetricSamplingPercentage(0.95)
        registration_method.SetMetricFixedMask(fixed_image_mask)
        registration_method.SetInterpolator(sitk.sitkLinear)
        registration_method.SetOptimizerAsGradientDescent(
            learningRate=1.0, numberOfIterations=300,
            convergenceMinimumValue=1e-6, convergenceWindowSize=10)
        registration_method.SetOptimizerScalesFromPhysicalShift()
        registration_method.SetShrinkFactorsPerLevel(shrinkFactors=[3, 2, 1])
        registration_method.SetSmoothingSigmasPerLevel(smoothingSigmas=[2, 1, 1])
        registration_method.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
        fix_mask = (sitk.Cast(fixed_image > 1.0e-6, sitk.sitkFloat32) *
                    sitk.Cast(fixed_image_mask > 0,  sitk.sitkFloat32))
        mov_mask = (sitk.Cast(moving_image > 1.0e-6, sitk.sitkFloat32) *
                    sitk.Cast(moving_image_mask > 0,  sitk.sitkFloat32))
        fix = sitk.Cast(fixed_image,  sitk.sitkFloat32) * fix_mask
        mov = sitk.Cast(moving_image, sitk.sitkFloat32) * mov_mask
        try:
            initial_transform = sitk.CenteredTransformInitializer(
                fix_mask, mov_mask, sitk.Euler3DTransform(),
                sitk.CenteredTransformInitializerFilter.MOMENTS)
        except RuntimeError as e:
            print(f"WARNING: MOMENTS initializer failed ({e}). "
                  f"Falling back to GEOMETRY initializer.")
            initial_transform = sitk.CenteredTransformInitializer(
                sitk.Cast(fixed_image_mask > 0,  sitk.sitkFloat32),
                sitk.Cast(moving_image_mask > 0, sitk.sitkFloat32),
                sitk.Euler3DTransform(),
                sitk.CenteredTransformInitializerFilter.GEOMETRY)
        registration_method.SetOptimizerScales([0.2, 0.2, 0.2, 0.5, 0, 5, 0.5])
        registration_method.SetInitialTransform(initial_transform, inPlace=True)
        min_size = min(fix.GetSize())
        if min_size < 4:
            print(f"WARNING: ROI too small (min size={min_size}) — "
                  f"falling back to single-resolution registration (no pyramid).")
            registration_method.SetShrinkFactorsPerLevel(shrinkFactors=[1])
            registration_method.SetSmoothingSigmasPerLevel(smoothingSigmas=[0])
        try:
            final_transform = registration_method.Execute(fix, mov)
        except RuntimeError as e:
            print(f"WARNING: Registration failed ({e}). Returning identity transform.")
            final_transform = sitk.Euler3DTransform()
        print('Final metric value: {0}'.format(registration_method.GetMetricValue()))
        print("Optimizer's stopping condition, {0}".format(
            registration_method.GetOptimizerStopConditionDescription()))
        return final_transform, registration_method

    # ------------------------------------------------------------------ #
    #  Traversal-based stent filter                                        #
    # ------------------------------------------------------------------ #
    def _voxel_radius_from_mm(self, spacing, mm):
        if mm <= 0:
            return (0, 0, 0)
        return tuple(max(1, int(round(mm / float(s)))) for s in spacing)

    def traversal_stent_filter(self, label_img, kidney_mask_filled,
                                full_image, label="unknown"):
        arr_labels = sitk.GetArrayFromImage(label_img)
        arr_mask   = sitk.GetArrayFromImage(
            sitk.Cast(kidney_mask_filled > 0, sitk.sitkUInt8))
        arr_img    = sitk.GetArrayFromImage(
            sitk.Cast(full_image, sitk.sitkFloat32))
        if self.boundary_buffer_mm > 0:
            rad    = self._voxel_radius_from_mm(
                full_image.GetSpacing(), self.boundary_buffer_mm)
            struct = np.ones([2 * r + 1 for r in rad], dtype=bool)
            arr_mask_buffered = scipy.ndimage.binary_dilation(
                arr_mask.astype(bool), structure=struct).astype(np.uint8)
        else:
            arr_mask_buffered = arr_mask
        kidney_voxels = arr_img[(arr_mask.astype(bool)) & (arr_img > 1e-6)]
        if kidney_voxels.size == 0:
            print(f"WARNING [{label}]: empty kidney mask — skipping stent filter.")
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
                print(f"  [{label}] Component {comp_id} REMOVED — "
                      f"{outside_fraction * 100:.1f}% outside kidney "
                      f"(threshold {self.stent_outside_fraction * 100:.0f}%). "
                      f"Classified as traversing stent.")
                to_remove.append(comp_id)
            else:
                print(f"  [{label}] Component {comp_id} KEPT — "
                      f"{outside_fraction * 100:.1f}% outside kidney.")
        if not to_remove:
            return label_img
        cc = sitk.ConnectedComponentImageFilter()
        return cc.Execute(
            sitk.ChangeLabel(label_img, changeMap={i: 0 for i in to_remove}))

    # ------------------------------------------------------------------ #
    #  stone_overlapping  — original verbose loop from Doc 14 preserved   #
    # ------------------------------------------------------------------ #
    def stone_overlapping(self, img1, mask1, img2, mask2,
                          original_img2, original_mask2,
                          inverse_transform, nsigma=4.0):

        mask1 = self.binary_to_labelmap(mask1)
        shape_stats1 = sitk.LabelShapeStatisticsImageFilter()
        shape_stats1.ComputeOrientedBoundingBoxOn()
        shape_stats1.Execute(mask1)
        mask1 = self.mask_fill(mask1, shape_stats1, img1)

        mask2 = self.binary_to_labelmap(mask2)
        shape_stats2 = sitk.LabelShapeStatisticsImageFilter()
        shape_stats2.ComputeOrientedBoundingBoxOn()
        shape_stats2.Execute(mask2)
        mask2 = self.mask_fill(mask2, shape_stats2, img2)

        label_intensity_stats = sitk.LabelStatisticsImageFilter()
        label_intensity_stats.SetUseHistograms(True)
        label_intensity_stats.UseHistogramsOn()
        label_intensity_stats.Execute(img1, (mask1 > 0) & (img1 > 1.0e-6))
        threshold1 = (label_intensity_stats.GetMean(1)
                      + nsigma * label_intensity_stats.GetSigma(1))
        label_intensity_stats.Execute(img2, (mask2 > 0) & (img2 > 1.0e-6))
        threshold2 = (label_intensity_stats.GetMean(1)
                      + nsigma * label_intensity_stats.GetSigma(1))

        stones_mask1    = (img1 > threshold1)
        stones_mask2    = (img2 > threshold2)
        stones1         = (mask1 > 0) & (img1 > threshold1)
        stones2         = (mask2 > 0) & (img2 > threshold2)
        combined_stones = (stones1 | stones2) > 0
        label           = sitk.ConnectedComponentImageFilter()
        stones          = label.Execute(combined_stones)

        shape_stats = sitk.LabelShapeStatisticsImageFilter()
        shape_stats.ComputeOrientedBoundingBoxOn()
        shape_stats.Execute(stones)

        stones_np = sitk.GetArrayFromImage(stones)
        mask1_np  = sitk.GetArrayFromImage(mask1)
        mask2_np  = sitk.GetArrayFromImage(mask2)

        relabel_map = {}
        for lbl in shape_stats.GetLabels():
            stone_mask   = (stones_np == lbl)
            total_voxels = np.sum(stone_mask)
            inside1      = np.sum(stone_mask & (mask1_np > 0))
            inside2      = np.sum(stone_mask & (mask2_np > 0))
            if (0 < inside1 < total_voxels) or (0 < inside2 < total_voxels):
                print(f"Excluding object {lbl}: crossed into or out of kidney mask")
                relabel_map[lbl] = 0
                continue
            if shape_stats.GetPhysicalSize(lbl) < 8.0:
                relabel_map[lbl] = 0

        stones = sitk.ChangeLabel(stones, changeMap=relabel_map)
        stones = label.Execute(stones)
        shape_stats.Execute(stones)
        nstones = shape_stats.GetLabels()

        if not nstones:
            stats = pd.DataFrame({'No stone (>2x2x2mm3) is identified': []})
            print('No stone (>2x2x2mm3) is identified')
            return stats, None, None

        # Traversal stent filter — PRE
        print("Running traversal stent filter on PRE components...")
        stones1_labeled  = label.Execute(stones1)
        stones1_filtered = self.traversal_stent_filter(
            stones1_labeled, mask1, img1, label="Pre")
        if (sitk.GetArrayFromImage(stones1_filtered).max() == 0
                and sitk.GetArrayFromImage(stones1_labeled).max() > 0):
            print("WARNING [Pre]: stent filter removed ALL pre stones. Reverting.")
            stones1_filtered = stones1_labeled

        # Traversal stent filter — POST
        print("Running traversal stent filter on POST components (original post space)...")
        stones2_labeled = label.Execute(stones2)
        stones2_in_post = sitk.Resample(
            stones2_labeled, original_mask2,
            inverse_transform, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt16)
        post_mask_binary  = sitk.Cast(original_mask2 > 0, sitk.sitkUInt8)
        post_mask_lm_orig = self.binary_to_labelmap(post_mask_binary)
        st3 = sitk.LabelShapeStatisticsImageFilter()
        st3.ComputeOrientedBoundingBoxOn()
        st3.Execute(post_mask_lm_orig)
        post_mask_filled_orig = self.mask_fill(post_mask_lm_orig, st3, original_img2)
        stones2_in_post_filtered = self.traversal_stent_filter(
            sitk.Cast(stones2_in_post, sitk.sitkUInt8),
            post_mask_filled_orig, original_img2, label="Post")

        arr_before  = sitk.GetArrayFromImage(stones2_in_post)
        arr_after   = sitk.GetArrayFromImage(stones2_in_post_filtered)
        ids_removed = (set(np.unique(arr_before).tolist())
                       - set(np.unique(arr_after).tolist()) - {0})
        if ids_removed:
            stones2_filtered = label.Execute(
                sitk.ChangeLabel(stones2_labeled,
                                 changeMap={int(i): 0 for i in ids_removed}))
        else:
            stones2_filtered = stones2_labeled
        if (sitk.GetArrayFromImage(stones2_filtered).max() == 0
                and sitk.GetArrayFromImage(stones2_labeled).max() > 0):
            print("WARNING [Post]: stent filter removed ALL post stones. Reverting.")
            stones2_filtered = stones2_labeled

        stones1_bin_filtered = sitk.Cast(stones1_filtered > 0, sitk.sitkUInt8)
        stones2_bin_filtered = sitk.Cast(stones2_filtered > 0, sitk.sitkUInt8)

        cols = [
            'Combined Stone Size', 'Pre Stone Size', 'Pre centroid',
            'Pre bounding_box_mm', "Pre Number Of Voxels",
            "Pre Oriented Bounding Box Minimum Size(mm)",
            "Pre Oriented Bounding Box Median Size(mm)",
            "Pre Oriented Bounding Box Maximum Size(mm)",
            "Pre Equivalent Ellipsoid Diameter (mm)",
            "Pre Equivalent Spherical Radius (mm)",
            "Pre Roundness", "Pre Elongation", "Pre Flatness",
            "Pre Intensity Mean", "Pre Intensity Standard Deviation",
            "Pre Intensity Maximum", "Pre Intensity Minimum", "Pre Intensity Median",
            'Post Stone Size', 'Post centroid', "Post bounding_box_mm",
            "Post Number Of Voxels",
            "Post Oriented Bounding Box Minimum Size(mm)",
            "Post Oriented Bounding Box Median Size(mm)",
            "Post Oriented Bounding Box Maximum Size(mm)",
            "Post Equivalent Ellipsoid Diameter (mm)",
            "Post Equivalent Spherical Radius (mm)",
            "Post Roundness", "Post Elongation", "Post Flatness",
            "Post Intensity Mean", "Post Intensity Standard Deviation",
            "Post Intensity Maximum", "Post Intensity Minimum", "Post Intensity Median"
        ]

        shape_stats1     = sitk.LabelShapeStatisticsImageFilter()
        shape_stats2     = sitk.LabelShapeStatisticsImageFilter()
        intensity_stats1 = sitk.LabelIntensityStatisticsImageFilter()
        intensity_stats2 = sitk.LabelIntensityStatisticsImageFilter()

        stats_list = []
        for x in nstones:
            print('Stone ID:', x, ', Combined Stone Size:', shape_stats.GetPhysicalSize(x))

            intensity_stats1.Execute(stones_mask1, img1)
            shape_stats1.ComputeOrientedBoundingBoxOn()
            shape_stats1.Execute(label.Execute(
                (stones == x) & (stones1_bin_filtered > 0)))

            stone1_present = len(shape_stats1.GetLabels()) > 0
            if stone1_present:
                stone1       = [shape_stats1.GetPhysicalSize(i)              for i in shape_stats1.GetLabels()]
                centroid1    = [shape_stats1.GetCentroid(i)                  for i in shape_stats1.GetLabels()]
                boundingbox1 = [shape_stats1.GetBoundingBox(i)               for i in shape_stats1.GetLabels()]
                voxels1      = [shape_stats1.GetNumberOfPixels(i)            for i in shape_stats1.GetLabels()]
                oriented_bounding_box_minimum_size1 = [shape_stats1.GetOrientedBoundingBoxSize(i)[0] for i in shape_stats1.GetLabels()]
                oriented_bounding_box_median_size1  = [shape_stats1.GetOrientedBoundingBoxSize(i)[1] for i in shape_stats1.GetLabels()]
                oriented_bounding_box_maximum_size1 = [shape_stats1.GetOrientedBoundingBoxSize(i)[2] for i in shape_stats1.GetLabels()]
                equivalent_ellipsoid_diameter_mm1   = []
                for i in shape_stats1.GetLabels():
                    eed = shape_stats1.GetEquivalentEllipsoidDiameter(i)
                    equivalent_ellipsoid_diameter_mm1.append(None if all(v == 0.0 for v in eed) else eed)
                equivalent_spherical_radius_mm1 = [shape_stats1.GetEquivalentSphericalRadius(i) for i in shape_stats1.GetLabels()]
                roundness1   = [shape_stats1.GetRoundness(i)   for i in shape_stats1.GetLabels()]
                elongation1  = [shape_stats1.GetElongation(i)  for i in shape_stats1.GetLabels()]
                flatness1    = [shape_stats1.GetFlatness(i)    for i in shape_stats1.GetLabels()]
                intensity_mean1               = [intensity_stats1.GetMean(i)              if i in intensity_stats1.GetLabels() else None for i in shape_stats1.GetLabels()]
                intensity_standard_deviation1 = [intensity_stats1.GetStandardDeviation(i) if i in intensity_stats1.GetLabels() else None for i in shape_stats2.GetLabels()]
                intensity_maximum1            = [intensity_stats1.GetMaximum(i)           if i in intensity_stats1.GetLabels() else None for i in shape_stats1.GetLabels()]
                intensity_minimum1            = [intensity_stats1.GetMinimum(i)           if i in intensity_stats1.GetLabels() else None for i in shape_stats1.GetLabels()]
                intensity_median1             = [intensity_stats1.GetMedian(i)            if i in intensity_stats1.GetLabels() else None for i in shape_stats1.GetLabels()]
            else:
                stone1 = centroid1 = boundingbox1 = voxels1 = [None]
                oriented_bounding_box_minimum_size1 = oriented_bounding_box_median_size1  = [None]
                oriented_bounding_box_maximum_size1 = equivalent_ellipsoid_diameter_mm1   = [None]
                equivalent_spherical_radius_mm1     = roundness1 = elongation1 = flatness1 = [None]
                intensity_mean1 = intensity_standard_deviation1 = intensity_maximum1       = [None]
                intensity_minimum1 = intensity_median1 = [None]

            intensity_stats2.Execute(stones_mask2, img2)
            shape_stats2.ComputeOrientedBoundingBoxOn()
            shape_stats2.Execute(label.Execute(
                (stones == x) & (stones2_bin_filtered > 0)))

            stone2_present = len(shape_stats2.GetLabels()) > 0
            if stone2_present:
                stone2       = [shape_stats2.GetPhysicalSize(i)              for i in shape_stats2.GetLabels()]
                centroid2    = [shape_stats2.GetCentroid(i)                  for i in shape_stats2.GetLabels()]
                boundingbox2 = [shape_stats2.GetBoundingBox(i)               for i in shape_stats2.GetLabels()]
                voxels2      = [shape_stats2.GetNumberOfPixels(i)            for i in shape_stats2.GetLabels()]
                oriented_bounding_box_minimum_size2 = [shape_stats2.GetOrientedBoundingBoxSize(i)[0] for i in shape_stats2.GetLabels()]
                oriented_bounding_box_median_size2  = [shape_stats2.GetOrientedBoundingBoxSize(i)[1] for i in shape_stats2.GetLabels()]
                oriented_bounding_box_maximum_size2 = [shape_stats2.GetOrientedBoundingBoxSize(i)[2] for i in shape_stats2.GetLabels()]
                equivalent_ellipsoid_diameter_mm2   = []
                for i in shape_stats2.GetLabels():
                    eed = shape_stats2.GetEquivalentEllipsoidDiameter(i)
                    equivalent_ellipsoid_diameter_mm2.append(None if all(v == 0.0 for v in eed) else eed)
                equivalent_spherical_radius_mm2 = [shape_stats2.GetEquivalentSphericalRadius(i) for i in shape_stats2.GetLabels()]
                roundness2   = [shape_stats2.GetRoundness(i)   for i in shape_stats2.GetLabels()]
                elongation2  = [shape_stats2.GetElongation(i)  for i in shape_stats2.GetLabels()]
                flatness2    = [shape_stats2.GetFlatness(i)    for i in shape_stats2.GetLabels()]
                intensity_mean2               = [intensity_stats2.GetMean(i)              if i in intensity_stats2.GetLabels() else None for i in shape_stats2.GetLabels()]
                intensity_standard_deviation2 = [intensity_stats2.GetStandardDeviation(i) if i in intensity_stats2.GetLabels() else None for i in shape_stats2.GetLabels()]
                intensity_maximum2            = [intensity_stats2.GetMaximum(i)           if i in intensity_stats2.GetLabels() else None for i in shape_stats2.GetLabels()]
                intensity_minimum2            = [intensity_stats2.GetMinimum(i)           if i in intensity_stats2.GetLabels() else None for i in shape_stats2.GetLabels()]
                intensity_median2             = [intensity_stats2.GetMedian(i)            if i in intensity_stats2.GetLabels() else None for i in shape_stats2.GetLabels()]
            else:
                stone2 = centroid2 = boundingbox2 = voxels2 = [None]
                oriented_bounding_box_minimum_size2 = oriented_bounding_box_median_size2  = [None]
                oriented_bounding_box_maximum_size2 = equivalent_ellipsoid_diameter_mm2   = [None]
                equivalent_spherical_radius_mm2     = roundness2 = elongation2 = flatness2 = [None]
                intensity_mean2 = intensity_standard_deviation2 = intensity_maximum2       = [None]
                intensity_minimum2 = intensity_median2 = [None]
                original_centroid_post = [None]

            stats_list.append((
                shape_stats.GetPhysicalSize(x),
                stone1, centroid1, boundingbox1, voxels1,
                oriented_bounding_box_minimum_size1, oriented_bounding_box_median_size1,
                oriented_bounding_box_maximum_size1, equivalent_ellipsoid_diameter_mm1,
                equivalent_spherical_radius_mm1, roundness1, elongation1, flatness1,
                intensity_mean1, intensity_standard_deviation1,
                intensity_maximum1, intensity_minimum1, intensity_median1,
                stone2, centroid2, boundingbox2, voxels2,
                oriented_bounding_box_minimum_size2, oriented_bounding_box_median_size2,
                oriented_bounding_box_maximum_size2, equivalent_ellipsoid_diameter_mm2,
                equivalent_spherical_radius_mm2, roundness2, elongation2, flatness2,
                intensity_mean2, intensity_standard_deviation2,
                intensity_maximum2, intensity_minimum2, intensity_median2
            ))

        stats = pd.DataFrame(data=stats_list, columns=cols)
        stats = stats.sort_values("Combined Stone Size", ascending=False)
        return stats, label.Execute(stones1_bin_filtered), label.Execute(stones2_bin_filtered)

    # ------------------------------------------------------------------ #
    #  Centroid / merge helpers                                            #
    # ------------------------------------------------------------------ #
    def extract_centroid_as_index_method(self, centroid, transform):
        try:
            remapped_centroid = transform.TransformPoint(centroid)
        except Exception:
            return centroid
        return remapped_centroid

    @staticmethod
    def parse_centroid(centroid):
        if isinstance(centroid, str):
            try:
                centroid = eval(centroid)
            except Exception:
                return None
        if isinstance(centroid, (tuple, list)) and len(centroid) == 3:
            try:
                return tuple(map(float, centroid))
            except Exception:
                return None
        return None

    @staticmethod
    def compute_distance(centroid1, centroid2):
        centroid1 = KidneyStoneRegRemoveStents.parse_centroid(centroid1)
        centroid2 = KidneyStoneRegRemoveStents.parse_centroid(centroid2)
        if centroid1 is None or centroid2 is None:
            return np.inf
        return euclidean(np.array(centroid1), np.array(centroid2))

    def merge_stone_data(self, stonesf, stone_feature_df):
        stone_feature_pre  = stone_feature_df[stone_feature_df['type'] == 'Pre'].copy()
        stone_feature_post = stone_feature_df[stone_feature_df['type'] == 'Post'].copy()
        results = []
        for i, row in stonesf.iterrows():
            laterality = row['laterality']
            row_data   = row.to_dict()
            pre_centroid = row['Original Pre Centroid']
            if (pre_centroid is not None
                    and not (isinstance(pre_centroid, float) and np.isnan(pre_centroid))
                    and isinstance(pre_centroid, (tuple, list))):
                candidates = stone_feature_pre[
                    stone_feature_pre['laterality'] == laterality].copy()
                if not candidates.empty:
                    candidates['Distance'] = candidates['Centroid'].apply(
                        lambda x: self.compute_distance(pre_centroid, x))
                    best = candidates.nsmallest(1, 'Distance').iloc[0]
                    row_data['Pre_Matched_Centroid']   = best['Centroid'] if best['Distance'] != np.inf else ""
                    row_data['Pre_Euclidean_Distance'] = best['Distance'] if best['Distance'] != np.inf else ""
                else:
                    row_data['Pre_Matched_Centroid']   = ""
                    row_data['Pre_Euclidean_Distance'] = ""
            else:
                row_data['Pre_Matched_Centroid']   = ""
                row_data['Pre_Euclidean_Distance'] = ""
            post_centroid = row['Original Post Centroid']
            if (post_centroid is not None
                    and not (isinstance(post_centroid, float) and np.isnan(post_centroid))
                    and isinstance(post_centroid, (tuple, list))):
                candidates = stone_feature_post[
                    stone_feature_post['laterality'] == laterality].copy()
                if not candidates.empty:
                    candidates['Distance'] = candidates['Centroid'].apply(
                        lambda x: self.compute_distance(post_centroid, x))
                    best = candidates.nsmallest(1, 'Distance').iloc[0]
                    row_data['Post_Matched_Centroid']   = best['Centroid'] if best['Distance'] != np.inf else ""
                    row_data['Post_Euclidean_Distance'] = best['Distance'] if best['Distance'] != np.inf else ""
                else:
                    row_data['Post_Matched_Centroid']   = ""
                    row_data['Post_Euclidean_Distance'] = ""
            else:
                row_data['Post_Matched_Centroid']   = ""
                row_data['Post_Euclidean_Distance'] = ""
            results.append(row_data)
        return pd.DataFrame(results)

    @staticmethod
    def clean_value(df):
        def clean_cell(x):
            if isinstance(x, list) and len(x) == 1:
                return x[0]
            if isinstance(x, str):
                x = x.strip()
                if x.startswith('[') and x.endswith(']'):
                    try:
                        evaluated = ast.literal_eval(x)
                        if isinstance(evaluated, list) and len(evaluated) == 1:
                            return evaluated[0]
                    except Exception:
                        return x
            return x
        return df.map(clean_cell)

    # ------------------------------------------------------------------ #
    #  Final column list                                                   #
    # ------------------------------------------------------------------ #
    FINAL_COLS = [
        'study_id', 'laterality', 'stone_label',
        'Pre_Centroid', 'pre_Volume (mm^3)', 'pre_Number Of Voxels',
        'pre_Oriented Bounding Box Minimum Size(mm)',
        'pre_Oriented Bounding Box Median Size(mm)',
        'pre_Oriented Bounding Box Maximum Size(mm)',
        'pre_Equivalent Ellipsoid Diameter (mm)',
        'pre_Orthogonal', 'pre_Width', 'pre_Length',
        'pre_Equivalent Spherical Radius (mm)',
        'pre_Roundness', 'pre_Elongation', 'pre_Flatness',
        'pre_SI_quantile', 'pre_LR_quantile',
        'Post_Centroid', 'post_Volume (mm^3)', 'post_Number Of Voxels',
        'post_Oriented Bounding Box Minimum Size(mm)',
        'post_Oriented Bounding Box Median Size(mm)',
        'post_Oriented Bounding Box Maximum Size(mm)',
        'post_Equivalent Ellipsoid Diameter (mm)',
        'post_Orthogonal', 'post_Width', 'post_Length',
        'post_Equivalent Spherical Radius (mm)',
        'post_Roundness', 'post_Elongation', 'post_Flatness',
        'post_SI_quantile', 'post_LR_quantile',
        'pre_file', 'post_file',
    ]

    # ------------------------------------------------------------------ #
    #  Isotropic resampling                                                #
    # ------------------------------------------------------------------ #
    @staticmethod
    def maybe_resample_isotropic(image, mask,
                                  target_spacing: float = 1.0,
                                  thickness_threshold: float = 2.0):
        spacing = image.GetSpacing()
        if max(spacing) <= thickness_threshold:
            print(f"Spacing {tuple(round(s,2) for s in spacing)} — near-isotropic, skipping resample.")
            return image, mask
        print(f"Spacing {tuple(round(s,2) for s in spacing)} — resampling to {target_spacing}mm isotropic.")
        original_size = image.GetSize()
        new_size = [int(round(original_size[i] * spacing[i] / target_spacing)) for i in range(3)]
        img_resampled = sitk.Resample(
            image, new_size, sitk.Transform(), sitk.sitkBSpline,
            image.GetOrigin(), (target_spacing,) * 3, image.GetDirection(),
            0.0, image.GetPixelID())
        mask_resampled = sitk.Resample(
            mask, new_size, sitk.Transform(), sitk.sitkNearestNeighbor,
            mask.GetOrigin(), (target_spacing,) * 3, mask.GetDirection(),
            0, mask.GetPixelID())
        return img_resampled, mask_resampled

    # ------------------------------------------------------------------ #
    #  Single-scan fallback — original from Doc 14, preserved             #
    # ------------------------------------------------------------------ #
    def _single_scan_fallback(self, image, mask, study_id,
                               input1, input2, output_folder,
                               nsigma, scan_label="Pre"):
        """Run single-scan stone measures on whichever scan has a valid kidney mask."""
        print(f"Running single-scan fallback on {scan_label} scan...")
        maybe_mkdir(output_folder)
        try:
            roi1, mask1, roi2, mask2 = self.crop_kidneys(image, mask)
        except ValueError as e:
            print(f"Single-scan fallback also failed kidney crop: {e}")
            rows = []
            for side in ["Left", "Right"]:
                blank = {col: None for col in self.FINAL_COLS}
                blank.update({"study_id": study_id, "laterality": side,
                               "stone_label": "No Stone",
                               "pre_file": input1, "post_file": input2})
                rows.append(blank)
            return pd.DataFrame(rows)

        prefix       = "pre" if scan_label == "Pre" else "post"
        results_rows = []

        for roi, mask_roi, side, kidney_label_id in [
                (roi1, mask1, "Left",  1),
                (roi2, mask2, "Right", 2)]:

            if roi is None or mask_roi is None:
                print(f"  {side} kidney absent — inserting blank row.")
                blank = {col: None for col in self.FINAL_COLS}
                blank.update({"study_id": study_id, "laterality": side,
                               "stone_label": "No Stone",
                               "pre_file": input1, "post_file": input2})
                results_rows.append(blank)
                continue

            mask_binary = sitk.Cast(mask_roi == kidney_label_id, sitk.sitkUInt8)
            arr = sitk.GetArrayFromImage(mask_binary)
            if arr.max() == 0:
                print(f"  WARNING: {side} kidney mask is empty — inserting blank row.")
                blank = {col: None for col in self.FINAL_COLS}
                blank.update({"study_id": study_id, "laterality": side,
                               "stone_label": "No Stone",
                               "pre_file": input1, "post_file": input2})
                results_rows.append(blank)
                continue

            _, _, _, stone_features = self.compute_stone_measures(roi, mask_binary, nsigma)

            if stone_features.empty or "No stone" in stone_features.columns[0]:
                blank = {col: None for col in self.FINAL_COLS}
                blank.update({"study_id": study_id, "laterality": side,
                               "stone_label": "No Stone",
                               "pre_file": input1, "post_file": input2})
                results_rows.append(blank)
                continue

            for _, srow in stone_features.iterrows():
                row = {col: None for col in self.FINAL_COLS}
                row.update({"study_id": study_id, "laterality": side,
                             "stone_label": "Stone Loss" if scan_label == "Pre" else "New Stone",
                             "pre_file": input1, "post_file": input2})
                centroid_col = "Pre_Centroid" if scan_label == "Pre" else "Post_Centroid"
                row[centroid_col] = srow.get("Centroid")
                col_map = {
                    "Volume (mm^3)":                          f"{prefix}_Volume (mm^3)",
                    "Number Of Voxels":                       f"{prefix}_Number Of Voxels",
                    "Oriented Bounding Box Minimum Size(mm)": f"{prefix}_Oriented Bounding Box Minimum Size(mm)",
                    "Oriented Bounding Box Median Size(mm)":  f"{prefix}_Oriented Bounding Box Median Size(mm)",
                    "Oriented Bounding Box Maximum Size(mm)": f"{prefix}_Oriented Bounding Box Maximum Size(mm)",
                    "Equivalent Ellipsoid Diameter (mm)":     f"{prefix}_Equivalent Ellipsoid Diameter (mm)",
                    "Equivalent Spherical Radius (mm)":       f"{prefix}_Equivalent Spherical Radius (mm)",
                    "Roundness":   f"{prefix}_Roundness",
                    "Elongation":  f"{prefix}_Elongation",
                    "Flatness":    f"{prefix}_Flatness",
                    "SI_quantile": f"{prefix}_SI_quantile",
                    "LR_quantile": f"{prefix}_LR_quantile",
                }
                for src, dst in col_map.items():
                    if src in srow.index and dst in row:
                        row[dst] = srow[src]
                eed = srow.get("Equivalent Ellipsoid Diameter (mm)")
                if eed is not None and isinstance(eed, tuple) and not all(v == 0.0 for v in eed):
                    row[f"{prefix}_Orthogonal"] = eed[2]
                    row[f"{prefix}_Width"]      = eed[1]
                    row[f"{prefix}_Length"]     = eed[0]
                results_rows.append(row)

        result = pd.DataFrame(results_rows)

        # Ensure both sides present (only for sides where kidneys existed)
        present_sides = set()
        if roi1 is not None: present_sides.add("Left")
        if roi2 is not None: present_sides.add("Right")
        for side in present_sides:
            if side not in result["laterality"].values:
                blank = {col: None for col in self.FINAL_COLS}
                blank.update({"study_id": study_id, "laterality": side,
                               "stone_label": "No Stone",
                               "pre_file": input1, "post_file": input2})
                result = pd.concat([result, pd.DataFrame([blank])], ignore_index=True)

        result = result[self.FINAL_COLS].drop_duplicates()
        print(f"Single-scan fallback complete: {len(result)} rows")
        return result

    # ------------------------------------------------------------------ #
    #  main — original Doc 14 bilateral pipeline, solitary kidney safe    #
    # ------------------------------------------------------------------ #
    def main(self, input1, input2, output_folder, nsigma=4.0):
        maybe_mkdir(output_folder)

        name1        = input1.split('/')[-1].split('.')[0]
        name2        = input2.split('/')[-1].split('.')[0]
        studynameid1 = name1.split("_")[0]

        kidney1 = os.path.join(os.path.dirname(input1), name1 + '_kidney.nii.gz')
        kidney2 = os.path.join(os.path.dirname(input2), name2 + '_kidney.nii.gz')

        reader = sitk.ImageFileReader()
        reader.SetFileName(input1); img1 = reader.Execute()
        img1 = sitk.DICOMOrient(img1, 'RAS')
        reader.SetFileName(input2); img2 = reader.Execute()
        img2 = sitk.DICOMOrient(img2, 'RAS')
        reader.SetFileName(kidney1); mask1 = reader.Execute()
        mask1 = sitk.DICOMOrient(mask1, 'RAS'); mask1.CopyInformation(img1)
        reader.SetFileName(kidney2); mask2 = reader.Execute()
        mask2 = sitk.DICOMOrient(mask2, 'RAS'); mask2.CopyInformation(img2)

        mask1 = self.refine_labelmap(mask1)
        mask2 = self.refine_labelmap(mask2)

        # crop_kidneys now returns None for absent kidneys (solitary kidney safe)
        roi11, mask11, roi12, mask12 = self.crop_kidneys(img1, mask1)
        roi21, mask21, roi22, mask22 = self.crop_kidneys(img2, mask2)

        # ── Registration — skip if either side is missing ───────────────
        def _maybe_reg(r1, m1, r2, m2, side_label):
            if any(x is None for x in (r1, m1, r2, m2)):
                print(f"  {side_label}: skipping registration (solitary kidney).")
                identity = sitk.Euler3DTransform()
                return identity, identity
            start = timeit.default_timer()
            tf, _ = self.img_reg(r1, m1, r2, m2)
            print(f"  {side_label}: {timeit.default_timer() - start:.1f}s")
            return tf, tf.GetInverse()

        final_transform1, inverse_transform1 = _maybe_reg(roi11, mask11, roi21, mask21, "Left")
        final_transform2, inverse_transform2 = _maybe_reg(roi12, mask12, roi22, mask22, "Right")

        # ── Resample post→pre — skip if either side is missing ──────────
        def _maybe_resample(src_img, src_mask, ref_img, tf):
            if src_img is None or ref_img is None:
                return None, None
            ri = sitk.Resample(src_img,  ref_img, tf, sitk.sitkLinear,          0.0, src_img.GetPixelID())
            rm = sitk.Resample(src_mask, ref_img, tf, sitk.sitkNearestNeighbor, 0.0, src_mask.GetPixelID())
            return ri, rm

        moved_roi21,  moved_mask21  = _maybe_resample(roi21,  mask21,  roi11, final_transform1)
        moved_roi22,  moved_mask22  = _maybe_resample(roi22,  mask22,  roi12, final_transform2)

        # ── stone_overlapping — only run when both sides present ─────────
        def _maybe_overlapping(r1, m1, r2, m2, r2_orig, m2_orig, inv_tf, lat):
            """Run stone_overlapping or return empty DataFrame if a side is absent."""
            if r1 is None and r2_orig is None:
                print(f"  {lat}: kidney absent in both scans — skipping.")
                return pd.DataFrame(), None, None
            if any(x is None for x in (r1, m1, r2, m2)):
                print(f"  {lat}: solitary kidney — running single-scan fallback.")
                present_r   = r1   if r1   is not None else r2_orig
                present_m   = m1   if m1   is not None else m2_orig
                scan_label  = "Pre" if r1 is not None else "Post"
                fallback = self._single_scan_fallback(
                    present_r, present_m, studynameid1,
                    input1, input2, output_folder, nsigma, scan_label)
                # keep this side only (the fallback also adds a blank row for the other)
                return fallback[fallback['laterality'] == lat], None, None
            return self.stone_overlapping(r1, m1, r2, m2, r2_orig, m2_orig, inv_tf, nsigma)

        stones1, pre1, post1 = _maybe_overlapping(
            roi11, mask11, moved_roi21, moved_mask21, roi21, mask21,
            inverse_transform1, "Left")
        stones2, pre2, post2 = _maybe_overlapping(
            roi12, mask12, moved_roi22, moved_mask22, roi22, mask22,
            inverse_transform2, "Right")

        # If stones1 or stones2 already has FINAL_COLS shape (from fallback), handle directly
        def _is_final_cols(df):
            return isinstance(df, pd.DataFrame) and 'stone_label' in df.columns

        if _is_final_cols(stones1) and _is_final_cols(stones2):
            merged_results = pd.concat([stones1, stones2], ignore_index=True)
            for col in self.FINAL_COLS:
                if col not in merged_results.columns:
                    merged_results[col] = None
            merged_results['pre_file']  = input1
            merged_results['post_file'] = input2
            merged_results = merged_results[self.FINAL_COLS].drop_duplicates()
            out_path = os.path.join(output_folder,
                                    name1 + '_' + name2 + '_registration_results_measures.csv')
            print("Saved:", out_path)
            return merged_results

        # One side came from the fallback: it is already final, so set it aside
        # and add it back after the other side is done
        fallback_rows = [s for s in (stones1, stones2) if _is_final_cols(s)]
        if _is_final_cols(stones1): stones1 = pd.DataFrame()
        if _is_final_cols(stones2): stones2 = pd.DataFrame()

        stones1['laterality'] = 'Left'
        stones1['study_id']   = studynameid1

        print('image convergence start')
        c_roi21  = sitk.Resample(moved_roi21,  roi21,  inverse_transform1, sitk.sitkLinear, 0.0, moved_roi21.GetPixelID())  if moved_roi21  is not None else None
        c_mask21 = sitk.Resample(moved_mask21, mask21, inverse_transform1, sitk.sitkLinear, 0.0, moved_mask21.GetPixelID()) if moved_mask21 is not None else None
        c_roi22  = sitk.Resample(moved_roi22,  roi22,  inverse_transform2, sitk.sitkLinear, 0.0, moved_roi22.GetPixelID())  if moved_roi22  is not None else None
        c_mask22 = sitk.Resample(moved_mask22, mask22, inverse_transform2, sitk.sitkLinear, 0.0, moved_mask22.GetPixelID()) if moved_mask22 is not None else None
        print('end convergence')

        if "Post centroid" not in stones1.columns:
            stones1["Original Post Centroid"] = ""
        else:
            stones1["Original Post Centroid"] = stones1["Post centroid"].apply(
                lambda centroid: self.extract_centroid_as_index_method(
                    centroid[0], final_transform1))

        if "Post centroid" not in stones2.columns:
            stones2["Original Post Centroid"] = ""
        else:
            stones2["Original Post Centroid"] = stones2["Post centroid"].apply(
                lambda centroid: self.extract_centroid_as_index_method(
                    centroid[0], final_transform2))

        if "Pre centroid" not in stones1.columns:
            stones1["Pre centroid"] = ""
        if "Pre centroid" not in stones2.columns:
            stones2["Pre centroid"] = ""

        stones2['laterality'] = 'Right'
        stones2['study_id']   = studynameid1

        stonesf = pd.concat([stones1, stones2])

        def modify_list(value):
            if isinstance(value, list) and len(value) > 1:
                return [value[0]]
            return value
        stonesf = stonesf.map(modify_list)

        def _features(roi, mask):
            """compute_stone_measures, or 'no stone' if this kidney is absent."""
            if roi is None or mask is None:
                return pd.DataFrame({'No stone (> 8mm^3) is identified': []})
            return self.compute_stone_measures(roi, mask, nsigma)[3]

        stone_featurepre1  = _features(roi11, mask11)
        stone_featurepre1["laterality"] = 'Left'
        stone_featurepre1["Study"]      = studynameid1
        stone_featurepre1["type"]       = 'Pre'

        stone_featurepre2  = _features(roi12, mask12)
        stone_featurepre2["laterality"] = 'Right'
        stone_featurepre2["Study"]      = studynameid1
        stone_featurepre2["type"]       = 'Pre'

        stone_featurepost1 = _features(roi21, mask21)
        stone_featurepost1["laterality"] = 'Left'
        stone_featurepost1["Study"]      = studynameid1
        stone_featurepost1["type"]       = 'Post'

        stone_featurepost2 = _features(roi22, mask22)
        stone_featurepost2["laterality"] = 'Right'
        stone_featurepost2["Study"]      = studynameid1
        stone_featurepost2["type"]       = 'Post'

        stone_feature_df = pd.concat(
            [stone_featurepre1, stone_featurepre2,
             stone_featurepost1, stone_featurepost2])
        stone_feature_df = stone_feature_df.map(modify_list)

        stonesf.rename(columns={'Pre centroid': 'Original Pre Centroid'}, inplace=True)
        stonesf = self.clean_value(stonesf.copy())
        stonesf.columns = stonesf.columns.astype(str)

        if "Post Stone Size" not in stonesf.columns: stonesf["Post Stone Size"] = ""
        if "Pre Stone Size"  not in stonesf.columns: stonesf["Pre Stone Size"]  = ""

        stonesf["Post Stone Size"] = pd.to_numeric(stonesf["Post Stone Size"], errors='coerce')
        stonesf["Pre Stone Size"]  = pd.to_numeric(stonesf["Pre Stone Size"],  errors='coerce')

        post_columns = [col for col in stonesf.columns if 'Post' in col]
        stonesf.loc[stonesf['Post Stone Size'].notna() & (stonesf['Post Stone Size'] < 8), post_columns] = None
        pre_columns  = [col for col in stonesf.columns if 'Pre'  in col]
        stonesf.loc[stonesf['Pre Stone Size'].notna()  & (stonesf['Pre Stone Size']  < 8), pre_columns]  = None

        merged_results = self.merge_stone_data(stonesf, stone_feature_df)

        if merged_results.empty or not {'study_id', 'laterality',
                                         'Pre_Matched_Centroid',
                                         'Post_Matched_Centroid'}.issubset(merged_results.columns):
            print("No stones detected on either kidney — inserting blank rows for both sides.")
            rows = []
            fallback_sides = {side for f in fallback_rows for side in f['laterality']}
            for side in ['Left', 'Right']:
                if side in fallback_sides:
                    continue
                blank = {col: None for col in self.FINAL_COLS}
                blank.update({'study_id': studynameid1, 'laterality': side,
                               'stone_label': 'No Stone',
                               'pre_file': input1, 'post_file': input2})
                rows.append(blank)
            merged_results = pd.concat([pd.DataFrame(rows)] + fallback_rows, ignore_index=True)
            out_path = os.path.join(output_folder,
                                    name1 + '_' + name2 + '_registration_results_measures.csv')
            print("Saved:", out_path)
            return merged_results

        merged_results = merged_results[['study_id', 'laterality',
                                         'Pre_Matched_Centroid', 'Post_Matched_Centroid']]

        stone_feature_df_pre  = stone_feature_df[stone_feature_df['type'] == 'Pre'].copy()
        stone_feature_df_pre  = stone_feature_df_pre.rename(columns=lambda col: f"pre_{col}")
        stone_feature_df_post = stone_feature_df[stone_feature_df['type'] == 'Post'].copy()
        stone_feature_df_post = stone_feature_df_post.rename(columns=lambda col: f"post_{col}")

        if "pre_Centroid"  not in stone_feature_df_pre.columns:  stone_feature_df_pre["pre_Centroid"]   = ""
        if "post_Centroid" not in stone_feature_df_post.columns: stone_feature_df_post["post_Centroid"] = ""

        merged_results = merged_results.merge(
            stone_feature_df_pre,
            left_on=['laterality', 'Pre_Matched_Centroid'],
            right_on=['pre_laterality', 'pre_Centroid'], how='left')
        merged_results = merged_results.merge(
            stone_feature_df_post,
            left_on=['laterality', 'Post_Matched_Centroid'],
            right_on=['post_laterality', 'post_Centroid'], how='left')
        merged_results = merged_results.rename(columns={
            'Pre_Matched_Centroid':  'Pre_Centroid',
            'Post_Matched_Centroid': 'Post_Centroid'})

        def extract_values(value):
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
                print(f"Error extracting values: {e}")
            return None, None, None

        if "pre_Equivalent Ellipsoid Diameter (mm)"  not in merged_results.columns:
            merged_results["pre_Equivalent Ellipsoid Diameter (mm)"]  = None
        if "post_Equivalent Ellipsoid Diameter (mm)" not in merged_results.columns:
            merged_results["post_Equivalent Ellipsoid Diameter (mm)"] = None

        merged_results[['pre_Orthogonal',  'pre_Width',  'pre_Length']]  = merged_results[
            'pre_Equivalent Ellipsoid Diameter (mm)'].apply(
            lambda x: pd.Series(extract_values(x))
            if pd.notna(x) and x != '' else pd.Series([None, None, None]))
        merged_results[['post_Orthogonal', 'post_Width', 'post_Length']] = merged_results[
            'post_Equivalent Ellipsoid Diameter (mm)'].apply(
            lambda x: pd.Series(extract_values(x))
            if pd.notna(x) and x != '' else pd.Series([None, None, None]))

        for prefix, bb_min, bb_med, bb_max in [
            ("pre",  "pre_Oriented Bounding Box Minimum Size(mm)",
                     "pre_Oriented Bounding Box Median Size(mm)",
                     "pre_Oriented Bounding Box Maximum Size(mm)"),
            ("post", "post_Oriented Bounding Box Minimum Size(mm)",
                     "post_Oriented Bounding Box Median Size(mm)",
                     "post_Oriented Bounding Box Maximum Size(mm)"),
        ]:
            orth_col   = f"{prefix}_Orthogonal"
            width_col  = f"{prefix}_Width"
            length_col = f"{prefix}_Length"
            needs_fill = (merged_results[orth_col].isna() &
                          merged_results[bb_min].notna())
            if needs_fill.any():
                merged_results.loc[needs_fill, orth_col]   = merged_results.loc[needs_fill, bb_min]
                merged_results.loc[needs_fill, width_col]  = merged_results.loc[needs_fill, bb_med]
                merged_results.loc[needs_fill, length_col] = merged_results.loc[needs_fill, bb_max]
                print(f"  Bounding box fallback applied to {needs_fill.sum()} "
                      f"{prefix} stone(s) with missing ellipsoid diameters.")

        for col in self.FINAL_COLS:
            if col not in merged_results.columns:
                merged_results[col] = None

        def update_stone_label(row):
            pre_empty  = pd.isna(row['Pre_Centroid'])  or row['Pre_Centroid']  == ''
            post_empty = pd.isna(row['Post_Centroid']) or row['Post_Centroid'] == ''
            if pre_empty and post_empty:   return 'No Stone'
            elif pre_empty:                return 'New Stone'
            elif post_empty:               return 'Stone Loss'
            else:                          return 'Stone'

        try:
            merged_results['stone_label'] = merged_results.apply(update_stone_label, axis=1)
        except Exception as e:
            print(f"Error updating stone labels: {e}")
            merged_results['stone_label'] = 'stone'

        merged_results['pre_file']  = input1
        merged_results['post_file'] = input2
        merged_results['study_id']  = merged_results['study_id'].fillna(studynameid1)

        real_sides = merged_results.loc[
            merged_results['stone_label'] != 'No Stone', 'laterality'].unique()
        merged_results = merged_results[~(
            (merged_results['stone_label'] == 'No Stone') &
            (merged_results['laterality'].isin(real_sides)))]

        if fallback_rows:
            merged_results = pd.concat([merged_results] + fallback_rows, ignore_index=True)

        # Only insert blank rows for sides that had a kidney in at least one scan
        present_sides = set()
        if roi11 is not None or roi21 is not None: present_sides.add('Left')
        if roi12 is not None or roi22 is not None: present_sides.add('Right')

        for side in present_sides:
            if side not in merged_results['laterality'].values:
                print(f"No stones found for {side} kidney — inserting blank row.")
                blank = {col: None for col in self.FINAL_COLS}
                blank.update({'study_id': studynameid1, 'laterality': side,
                               'stone_label': 'No Stone',
                               'pre_file': input1, 'post_file': input2})
                merged_results = pd.concat(
                    [merged_results, pd.DataFrame([blank])], ignore_index=True)

        merged_results = merged_results[self.FINAL_COLS].drop_duplicates()

        out_path = os.path.join(output_folder,
                                name1 + '_' + name2 + '_registration_results_measures.csv')
        print("Saved:", out_path)
        return merged_results


# --------------------------------------------------------------------------- #
#  CLI                                                                         #
# --------------------------------------------------------------------------- #
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-i1", '--input1', required=True, help="PRE CT image (.nii.gz)")
    parser.add_argument("-i2", '--input2', required=True, help="POST CT image (.nii.gz)")
    parser.add_argument('-o',  "--output", required=True, help="output folder")
    parser.add_argument('-s',  "--nsigma", type=float, default=4.0,
                        help="Sigmas above kidney mean for stone detection (default 4.0)")
    parser.add_argument("--stent_outside_fraction",        type=float, default=0.2)
    parser.add_argument("--stent_intensity_connect_sigma", type=float, default=2.0)
    parser.add_argument("--boundary_buffer_mm",            type=float, default=0.0)
    parser.add_argument("--min_voxels",                    type=int,   default=6,
                        help="Minimum voxel count to keep a stone (default: 6)")
    parser.add_argument("--max_aspect_ratio",              type=float, default=7.0,
                        help="Max ellipsoid diameter ratio to keep a stone (default: 7.0)")
    args = parser.parse_args()

    runner = KidneyStoneRegRemoveStents(
        boundary_buffer_mm=args.boundary_buffer_mm,
        stent_outside_fraction=args.stent_outside_fraction,
        stent_intensity_connect_sigma=args.stent_intensity_connect_sigma,
        min_voxels=args.min_voxels,
        max_aspect_ratio=args.max_aspect_ratio,
    )
    runner.main(args.input1, args.input2, args.output, nsigma=args.nsigma)


if __name__ == "__main__":
    main()
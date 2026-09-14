# Side-Scan Sonar (SSS) Dataset Research & Modality Verification

**Document Version:** 1.0  
**Date:** September 2026  
**Status:** Completed Verification Report  
**Author:** MarineEye Acoustic Verification & Machine Learning Team  

---

## Executive Summary

MarineEye requires real, acoustic Side-Scan Sonar (SSS) data to train and validate object detection models for marine debris, specifically starting with **Ship Debris** (historic shipwrecks and submerged vessel structure). Prior audits revealed that many candidate "sonar" datasets either lack annotations entirely (e.g., SeabedObjects-KLSG), mix Synthetic Aperture Sonar (SAS) with SSS without per-image sensor metadata (e.g., SCTD), or employ Forward-Looking Sonar (FLS) with polar geometry incompatible with linear waterfall swaths.

This report evaluates all known public and academic candidate datasets against strict acoustic physics, sensor provenance, annotation fidelity, and licensing terms.

---

## 1. Comparative Dataset Evaluation Matrix

| Dataset | Modality | Images / Swaths | Annotation Type | License | Access | Suitability Rating |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **AI4Shipwrecks** | **Pure SSS** (Klein 3000 / EdgeTech 4125) | 286 high-res survey swaths | Binary raster segmentation masks (`.png`) | CC BY 4.0 | Public (Deep Blue Data DOI; Cloudflare protected) | **B** — Potentially suitable after expert mask-to-box review |
| **SCTD** | **Mixed Sonar** (SSS + SAS; unlabelled) | 357 images (327 unique) | Native PASCAL VOC XML bounding boxes | Open Academic (GitHub) | Direct download | **C** — Acoustic transfer learning / benchmark only |
| **SeabedObjects-KLSG** | **Pure SSS** | 447 cropped chips (385 ship, 62 plane) | None (Unannotated classification crops) | Open Academic (GitHub) | Direct download | **C** — Classification / acoustic pre-training only |
| **NOAA NCEI SSS Archive** | **Pure SSS** (Hydrographic Dual-Frequency) | Tens of thousands of survey lines (Petabytes) | None (Raw XTF/JSF sonar records + bathymetry) | Public Domain (U.S. Govt) | Direct via NOAA HTTPS / GIS Server | **D** — Raw source only; requires full de novo annotation campaign |
| **SSUTD** | **Pure SSS** (Claimed in literature) | ~1,000+ images (documented) | Bounding boxes (literature) | Non-permissive / Closed | Restricted / Institutional request only | **D** — Unsuitable (public download unavailable) |
| **Marine Debris FLS** (Valdenegro-Toro) | **Forward-Looking Sonar (FLS)** | ~4,000 acoustic frames | Bounding boxes / masks | CC BY-SA 4.0 | Direct download | **D** — Unsuitable (incompatible acoustic geometry) |
| **Watertank / ARIS Acoustic** | **FLS / Dual-Frequency Identification** | Frame sequences | Bounding boxes | Academic / Open | Direct download | **D** — Unsuitable (not side-scan waterfall geometry) |

### Suitability Rating Scale
- **A — Directly suitable:** Native SSS imagery + native, verified bounding-box annotations ready for YOLO.
- **B — Potentially suitable:** Pure SSS imagery with ground-truth labels (e.g., semantic masks) requiring expert-guided, scientifically legitimate conversion to bounding boxes.
- **C — Transfer learning / benchmark only:** Real acoustic imagery with limitations (mixed modality, tightly cropped classification chips, or duplicate labeling discrepancies).
- **D — Unsuitable:** Incompatible sensor modality (FLS, multibeam, radar, optical), restricted/closed access, or unannotated raw survey swaths.

---

## 2. Detailed Review: Top Candidate Datasets

### Candidate 1: AI4Shipwrecks (University of Michigan / NOAA TBNMS)
* **Official Source:** University of Michigan Deep Blue Data  
* **DOI:** [10.7302/dmf4-x492](https://doi.org/10.7302/dmf4-x492)  
* **Citation:** Sethuraman, S. C., Wang, Z., Skinner, M., et al., *"Machine Learning for Shipwreck Segmentation from Side Scan Sonar Imagery: Dataset and Benchmark"*, *The International Journal of Robotics Research* (IJRR), 2024.  
* **Project Portal:** `https://umfieldrobotics.github.io/ai4shipwrecks/`  
* **Modality Evidence:** **100% Confirmed Pure SSS.** Data was captured along linear survey tracks using commercial dual-frequency Klein 3000 and EdgeTech 4125 Side-Scan Sonar towfish across the Thunder Bay National Marine Sanctuary (Lake Huron). Images exhibit characteristic waterfall geometry, central nadir water columns, seabed reverberation, and acoustic shadows.  
* **Scale & Content:** 286 full-resolution raw acoustic survey swaths. Each swath contains verified historic shipwreck wrecks (wooden schooners, steel freighters, barges).  
* **Annotation Evidence:** 286 pixel-accurate binary segmentation masks (`.png`). Pixel value `1` corresponds to verified shipwreck structure and acoustic shadow; pixel value `0` represents background lakebed and water column. Every mask was produced and ground-truthed by State of Michigan maritime archaeologists and NOAA historians.  
* **Licensing:** Creative Commons Attribution 4.0 International (**CC BY 4.0**). Allows academic, commercial, and derivative ML training with scholarly citation.  
* **MarineEye Class Mapping:**
  - `shipwreck` $\longrightarrow$ **`Ship Debris` (MarineEye Class 3 / YOLO Class 0)**
  - `other / seafloor` $\longrightarrow$ **EXCLUDED / Background**
* **Technical & Scientific Limitations:**
  1. **Mask vs. Bounding Box:** Annotations are binary raster masks, not native object bounding boxes. Naive automated extraction via connected components is vulnerable to severe artifact generation:
     - Broken or deteriorating wooden hulls frequently separate into 3–12 disjoint positive mask islands.
     - Separating high-reflectance acoustic returns from trailing acoustic shadows can generate two disjoint boxes per object unless morphological dilation or expert grouping is applied.
     - Over-dilating masks risks fusing independent nearby seabed anomalies into an artificial giant box.
  2. **Access Gating:** The primary Deep Blue Data download endpoint is behind Cloudflare Turnstile bot verification, preventing automated headless CLI scraping and requiring interactive browser verification to download the primary archive (~1.2 GB compressed).
* **Recommended Use:** **Primary candidate for supervised SSS training.** Requires an expert-reviewed, contour-convex-hull bounding box derivation pipeline that merges associated acoustic highlights and shadows into single object bounding boxes per wreck.

---

### Candidate 2: SCTD (Sonar Common Target Detection Dataset)
* **Official Source:** Harbin Engineering University / Public Research Repository  
* **Repository:** `https://github.com/freepoet/SCTD`  
* **Citations:**
  - Ning, M., Tang, J., Wu, H., et al., *"An Efficient Subswath-Subband Chirp Z Transform Algorithm for Multiple-Receiver SAS..."*, *IEEE Transactions on Geoscience and Remote Sensing*, vol. 63, 2025.
  - Zhang, P., Tang, J., Zhong, H., et al., *"Self-Trained Target Detection of Radar and Sonar Images Using Automatic Deep Learning"*, *IEEE Transactions on Geoscience and Remote Sensing*, vol. 60, 2021.
* **Modality Evidence:** **`MIXED / UNKNOWN` (SSS and SAS acoustic data).** The literature specifically emphasizes Synthetic Aperture Sonar (SAS) algorithms alongside side-scan sonar. The dataset files contain **zero per-image sensor metadata** (`<database>` is generic boilerplate; `<folder>` tags are simple class names). Individual images cannot be scientifically separated into pure SSS versus SAS.
* **Scale & Content:** 357 images (327 unique by MD5 hash) across 3 target classes: `ship` (271 instances), `aircraft` (57 instances), `human` (35 instances).
* **Annotation Evidence:** Native PASCAL VOC XML annotations with exact `<bndbox>` coordinates (`xmin`, `ymin`, `xmax`, `ymax`). All 271 `ship` bounding boxes are non-degenerate and geometrically valid.
* **Licensing:** Open public research repository. No explicit commercial license provided; intended for open academic benchmark evaluation.
* **MarineEye Class Mapping:**
  - `ship` $\longrightarrow$ **`Ship Debris` (MarineEye Class 3 / YOLO Class 0)**
  - `aircraft` $\longrightarrow$ **EXCLUDED** (strictly forbidden to map to Metal Debris)
  - `human` $\longrightarrow$ **EXCLUDED**
* **Technical Limitations:**
  1. Undocumented acoustic sensor modality (contains SAS).
  2. 25 duplicate groups (55 images) exhibit 1–10 pixel human labeling disagreements across duplicate files, with 1 group (`SHIP_DUP_03`) showing a material disagreement ($\text{IoU} = 0.7596$).
* **Recommended Use:** **Acoustic pre-training and transfer-learning benchmark source only.** Useful to pre-train YOLO feature extractors on sonar backscatter and shadow geometry (excluding conflicting duplicates: 235 unique images / 240 clean boxes), but cannot be marketed as an SSS-validated model.

---

### Candidate 3: NOAA NCEI Side-Scan Sonar Archive
* **Official Source:** National Oceanic and Atmospheric Administration (NOAA) National Centers for Environmental Information (NCEI)  
* **Portal:** `https://www.ncei.noaa.gov/products/bathymetry/side-scan-sonar`  
* **Map Service:** `https://gis.ngdc.noaa.gov/arcgis/rest/services/web_mercator/nos_hydro/`  
* **Modality Evidence:** **100% Confirmed Pure SSS.** Decades of official hydrographic surveys conducted by NOAA ships and contracted survey vessels utilizing dual-frequency Klein and EdgeTech towfish systems for navigational hazard detection and nautical chart updates.
* **Scale & Content:** Petabytes of continuous survey swaths in raw eXtended Triton Format (`.xtf`), Sonar Data Format (`.sdf`), and JSF, along with processed geo-referenced GeoTIFF mosaics covering coastal U.S. waters.
* **Annotation Evidence:** **NONE (0 object detection annotations).** Data consists of raw hydrographic acoustic signals with navigation/positioning logs. While NOAA maintains the Automated Wreck and Obstruction Information System (AWOIS), coordinates correspond to broad geographic point markers, not image-pixel bounding boxes.
* **Licensing:** **Public Domain** (U.S. Government Work). Unrestricted commercial and academic usage with no royalties.
* **MarineEye Class Mapping:**
  - Requires manual annotation against AWOIS records.
* **Technical Limitations:** Requires extensive specialized geodetic pre-processing (slant-range correction, beam angle normalization, mosaic tiling) followed by a manual human annotation campaign.
* **Recommended Use:** **Long-term production scaling source.** Ideal for generating custom, proprietary, high-volume SSS training sets for MarineEye, but unusable for immediate training without an annotation sprint.

---

## 3. Strict Modality Rejections: Why FLS and SAS Cannot Be Called Pure SSS

### Forward-Looking Sonar (FLS) Rejection
* **Examples:** Marine Debris FLS (Valdenegro-Toro), ARIS 2D acoustic imaging, BlueView FLS datasets.
* **Physics Reason:** FLS uses a multi-element 2D acoustic lens with a forward-projecting fan beam. The coordinate system is polar (range vs. azimuth angle), frame rates are continuous (10–20 Hz video), and acoustic shadows fall radially away from the stationary or slow-moving vehicle. In contrast, SSS uses a towfish moving at survey speed, transmitting lateral port/starboard fan beams perpendicular to travel, recording linear range lines into continuous waterfall swaths. Shadows in SSS fall strictly perpendicular to the trackline. Training on FLS acoustic geometry causes acute false-positive cascades on linear SSS waterfall swaths.

### Unlabeled Synthetic Aperture Sonar (SAS) Rejection
* **Physics Reason:** SAS synthesizes a large virtual acoustic antenna using coherent pulse-to-pulse processing across vehicle travel lines, achieving range-independent millimeter/centimeter-level resolution across the entire swath. In conventional SSS, resolution degrades significantly as range increases due to beam divergence. Mixing SAS with SSS without sensor labels obscures the sensor resolution profile and causes synthetic acoustic expectations that uncalibrated commercial SSS towfish cannot satisfy.

---

## 4. Scientific Grounding on Annotation Conversion (Masks vs. Bounding Boxes)

Converting segmentation masks into bounding boxes appears deceptively simple ($xmin = \min(X)$, $xmax = \max(X)$), but in underwater side-scan acoustics, naive automated conversion introduces severe ML errors:

```
[ Conventional Vision Assumption ]          [ Side-Scan Sonar Acoustic Reality ]
+--------------------------------+          +-----------------------------------+
| Continuous, solid object mask  |          | High-reflectance facet (highlight)|
| [======== Object Hull ========] |          |  [### Hull structure ###]         |
|                                |          |                 \                 |
| Bounding box fits tightly      |          |                  \ Acoustic Shadow|
| around a single connected blob |          |                   [=== Shadow ===]|
+--------------------------------+          +-----------------------------------+
                                            * Fragmented hull pieces produce 3-8 blobs.
                                            * Shadow is detached from highlight by seabed gap.
                                            * Naive connectedComponents() creates 8 tiny boxes
                                              or splits highlight from its shadow!
```

### Protocol for Legitimate Mask-to-Box Conversion (AI4Shipwrecks):
1. **Convex Hull / Morphological Association:** High-intensity acoustic highlights and their corresponding trailing acoustic shadows must be merged using oriented bounding boxes aligned with the sonar swath look-angle.
2. **Object Disambiguation:** Disconnected wreckage fields belonging to a single vessel must be bounded as a single `Ship Debris` target if within typical vessel length parameters, verified against historical sanctuary vessel blueprints.
3. **Archaeological Validation:** STATE / NOAA archaeological metadata must govern the target extent, preventing arbitrary heuristic dilation.

---

## 5. MarineEye Target Ontology Mapping

| Source Dataset | Source Class | MarineEye Class ID | MarineEye Class Name | Action / Justification |
| :--- | :--- | :--- | :--- | :--- |
| **AI4Shipwrecks** | `shipwreck` | **Class 3 (Local 0)** | **Ship Debris** | **MAP DIRECTLY.** Verified historic shipwrecks in acoustic SSS. |
| AI4Shipwrecks | `other / seafloor` | — | Background | **EXCLUDE.** Natural seabed; used as negative background pixels. |
| **SCTD** | `ship` | **Class 3 (Local 0)** | **Ship Debris** | **MAP DIRECTLY** for acoustic transfer learning. |
| SCTD | `aircraft` | — | EXCLUDED | **DO NOT MAP.** Aircraft is not MarineEye Metal Debris. |
| SCTD | `human` | — | EXCLUDED | **DO NOT MAP.** Incompatible with debris ontology. |
| **SeabedObjects-KLSG**| `ship` | **Class 3 (Local 0)** | **Ship Debris** | Classification chip only. |
| SeabedObjects-KLSG| `airplane` | — | EXCLUDED | **DO NOT MAP.** |
| **NOAA NCEI** | `AWOIS Wreck` | **Class 3 (Local 0)** | **Ship Debris** | Requires pixel annotation before mapping. |

---

## 6. Recommended First Machine Learning Model

* **Target Class:** **One-Class `Ship Debris` (MarineEye Class 3, YOLO Class 0)**.
* **Why One-Class First?**
  1. Real underwater acoustic data for small plastics and fishing nets is virtually non-existent in public SSS archives (plastics have near-water acoustic impedance, producing minimal backscatter).
  2. Large structural shipwrecks produce pronounced acoustic highlights and deep acoustic shadows, providing strong, physically validated acoustic features.
  3. Establishing a validated single-class baseline proves the MarineEye dual-threshold inference architecture (`YoloDetector`) before expanding to 5 classes.

---

## 7. Strategic Decision

### Selected Option: **OPTION B**
**A genuine, modality-confirmed Side-Scan Sonar (SSS) dataset exists (AI4Shipwrecks), but it requires legitimate, expert-reviewed annotation conversion (segmentation mask $\longrightarrow$ bounding box) before YOLO training.**

### Rationale
1. **AI4Shipwrecks** is the **only** publicly accessible, peer-reviewed dataset with 100% verified Side-Scan Sonar (SSS) acoustic towfish provenance (Klein 3000 / EdgeTech 4125), full survey swaths, and ground-truth shipwreck labels validated by marine archaeologists.
2. Direct YOLO training requires bounding boxes. Converting AI4Shipwrecks' binary segmentation masks into high-fidelity YOLO bounding boxes must be done via an expert acoustic conversion pipeline that unites acoustic highlight and shadow without arbitrary box invention.
3. In parallel, **SCTD** (filtered to its 235 conflict-free ship images) can serve as an exploratory acoustic pre-training weight source, provided it is transparently labeled as a general sonar benchmark rather than pure SSS.

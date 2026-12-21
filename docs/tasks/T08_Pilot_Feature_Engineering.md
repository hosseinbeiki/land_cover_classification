---
title: "T08 — Pilot Feature Engineering (Supplementary)"
project: "Tehran Land-Cover Classification"
version: "v1.0"
status: "Completed"
date: "2026-10-09"

---

# T08 — Pilot Feature Engineering

**Project:** Tehran Land-Cover Classification  

**Version:** v1.0  

**Date:** 2026-10-09  

**Reference:** T02 v1.1, T03 v1.1, T06, T07, T08

---

## 1. Purpose

This document reports the **Pilot Experiments** conducted after the initial EDA (T08) revealed a critical issue: the classes `built_up` and `bare_land` were nearly inseparable (Fisher's Ratio = 0.24).

The pilot experiments evaluated whether adding specialized spectral indices, Red Edge bands, and texture features could improve classification performance, particularly for the `bare_land` class.

**Outcome:** Feature Stack was expanded from **16 features → 31 features**, improving Macro F1 from **0.7381 → 0.7942**.

---

## 2. Trigger: Why Pilots Were Needed

The initial EDA (T08) identified three critical findings:

| # | Finding | Impact |
| :---: | :--- | :--- |
| 1 | Fisher Ratio for `built_up` vs `bare_land` = **0.24** | Nearly inseparable |
| 2 | `bare_land` F1 in preliminary RF test = **0.29** | Very poor |
| 3 | 4-class Macro F1 projected at **~0.74** | Below publication threshold |

**Decision:** Before committing to T09 (Model Training), a series of controlled pilot experiments were conducted to test feature enrichment strategies.

---

## 3. Pilot 1 — Specialized Spectral Indices

**Location:** `data/interim/pilot/`

### 3.1 Setup

Added 6 new features to the baseline 10:

| Feature | Formula | Purpose |
| :--- | :--- | :--- |
| **BAEI** | `(B4 + 0.3) / (B3 + B11)` | Built-up Area Extraction |
| **DBSI** | `((B11 - B3) / (B11 + B3)) - NDVI` | Dry Bare-Soil Index |
| **BSI** | `((B11 + B4) - (B8 + B2)) / ((B11 + B4) + (B8 + B2))` | Bare Soil Index |
| **MNDBaI** | `(B4 - B2) / (B4 + B2)` | Modified Bareness Index |
| **NDBI_NDVI_ratio** | `NDBI / (NDVI + 1)` | Combined urban index |
| **DEM_elevation** | Copernicus DEM GLO-30 | Topographic context |

### 3.2 Results

| Feature Set | N | Macro F1 | water | vegetation | built_up | bare_land |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 10 | 0.7180 | 0.9852 | 0.7483 | 0.8886 | 0.2500 |
| New | 16 | **0.7381** | 0.9855 | 0.7690 | 0.9093 | 0.2886 |
| **Δ** | +6 | **+0.0201** | +0.0003 | +0.0207 | +0.0207 | +0.0386 |

**Conclusion:** Moderate improvement. `bare_land` still problematic (F1 = 0.29).

---

## 4. Pilot 2 — Hierarchical Classification

**Location:** `data/interim/pilot2/`

### 4.1 Setup

Tested a 3-stage hierarchical classifier:

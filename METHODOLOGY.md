# Methodology — Chhattisgarh Rice Methane MRV (`METHODOLOGY.md`)

**Software Version:** `0.2.0`  
**Branch:** `audit/scientific-and-technical-correction`

---

## 1. Accounting Equations & Units

Seasonal block-level rice methane emissions are modelled in `src/mrv/process_model.py` using an **IPCC 2019 Refinement-style process calculation** (not Tier 2, because Chhattisgarh-specific country emission factors have not yet been calibrated from field measurements):

$$EF_i = EF_c \cdot SF_w \cdot SF_p \cdot SF_o \cdot SF_s \cdot Q_{10}^{(T - 28.0)/10.0}$$

$$E_{\text{seasonal}, \text{kg/ha}} = EF_i \cdot D$$

$$E_{\text{CH}_4, \text{tonnes}} = \frac{E_{\text{seasonal}, \text{kg/ha}} \cdot A_{\text{rice}}}{1000}$$

$$E_{\text{CO}_2\text{e}, \text{tonnes}} = E_{\text{CH}_4, \text{tonnes}} \cdot \text{GWP}_{100}(\text{CH}_4)$$

where $A_{\text{rice}}$ is classified active rice area (`ha`, strictly bounded by `0 <= rice_area_ha <= field_area_ha`), $D$ is seasonal inundation duration (`days`, derived from Sentinel-1 IW flooded passes rather than total crop calendar days), and $T$ is seasonal daytime MODIS LST (`°C`, bounded to `[15, 45] °C`).

---

## 2. Parameter Provenance, Units, Ranges & Applicability

| Parameter | Symbol | Value / Mapping | Unit | Range / Uncertainty | Source | Chhattisgarh Applicability |
|---|---|---|---|---|---|---|
| Baseline emission factor | $EF_c$ | `0.85` (South Asia default); `1.19` global | $\text{kg CH}_4\text{ ha}^{-1}\text{ d}^{-1}$ | `[0.58, 1.26]` 95% CI | IPCC 2019 Refinement Vol. 4 Ch. 5 Table 5.11 | Regional South Asia Tier 1 baseline; requires local IGKV/ICAR chamber calibration. |
| Water regime scaling | $SF_w$ | `continuously_flooded: 1.00`, `single_drainage: 0.71`, `multiple_drainage: 0.55`, `rainfed_regular: 0.54`, `rainfed_drought_prone: 0.16`, `upland: 0.00` | dimensionless | Table 5.12 error ranges | IPCC 2019 Refinement Vol. 4 Ch. 5 Table 5.12 | Distinguishes canal/tubewell continuous flooding from single/multiple drainage and rainfed bunded rice. |
| Pre-season flooding | $SF_p$ | `1.00` (non-flooded `<180 d`) | dimensionless | Table 5.13 | IPCC 2019 Refinement Vol. 4 Ch. 5 Table 5.13 | Appropriate for single/double-cropped paddy rotations; requires adjustment if flooded `>30 d` pre-season. |
| Organic amendment | $SF_o$ | $(1 + \sum \text{ROA}_i \cdot \text{CFOA}_i)^{0.59}$; `CFOA`: `straw_lt_30d=1.00`, `straw_gt_30d=0.19`, `compost=0.17`, `fym=0.21`, `green_manure=0.45` | dimensionless (`ROA` in `t ha^-1`) | Table 5.14 | IPCC 2019 Refinement Vol. 4 Ch. 5 Table 5.14 | Default `1.0` when amendment rate is unobserved; must not be assumed without survey/residue data. |
| Soil modifier | $SF_s$ | Smooth centered function of `soil_ph`, `clay_pct`, `soc_g_kg` around Dorsa reference (`1.0`) | dimensionless | Exploratory sensitivity | Process parameterization (`src/mrv/process_model.py`) | Captures qualitative Kanhar > Dorsa > Matasi > Bhata clay/SOC gradient pending field calibration. |
| Temperature response | $f_T$ | $2.2^{(T - 28.0)/10.0}$ | dimensionless | $Q_{10} \approx 2.0\text{–}2.5$ | Arrhenius microbial methanogenesis kinetics | Captures warmer Rabi summer (*Garma Dhan*) thermal amplification when water is present. |
| GWP₁₀₀ (CH₄) | $\text{GWP}_{100}$ | `27.0` (non-fossil biogenic CH₄); `29.8` fossil; `27.9` WGI intermediate table | $\text{t CO}_2\text{e}/\text{t CH}_4$ | AR6 WG1 Table 7.15 | IPCC AR6 WG1 (2021) | Rice paddy CH₄ is biogenic non-fossil (`27.0`); legacy code used `27.9`. Configured in `config.yaml`. |
| GWP₁₀₀ (N₂O) | $\text{GWP}_{100}$ | `273.0` | $\text{t CO}_2\text{e}/\text{t N}_2\text{O}$ | AR6 WG1 Table 7.15 | IPCC AR6 WG1 (2021) | Used for AWD/DSR N₂O trade-off accounting. |

---

## 3. Carbon Standards Comparison & Crediting Boundaries (Phase 8)

| Standard | Scope & Status | Eligibility for Chhattisgarh Rice AWD / DSR |
|---|---|---|
| **IPCC 2006 / 2019 Refinement** | National/subnational GHG inventory accounting | Basis for `src/mrv/process_model.py` (`EF_c = 0.85` South Asia regional default). |
| **Verra VM0051** (*Improved Management in Rice Production Systems*) | Dedicated VCS methodology for flooded rice (AWD, drainage, DSR) | Applies **strictly to irrigated lowland rice** with water control; **excludes rainfed/upland rice**. |
| **Verra VM0042** (*Improved Agricultural Land Management*) | Broad IALM methodology focused on SOC removals | **Superseded by VM0051** for standalone rice-paddy methane projects; legacy VM0042 badges were removed. |
| **CDM AMS-III.AU** | Legacy CDM small-scale rice methane methodology | Inactive/superseded; retained only as historical reference. |

**Crediting vs. Modelling Boundary:** Methane estimation (`t CH4`) is NOT equivalent to verified emission reductions or issued carbon credits. Any registry claim requires a documented project baseline, project scenario, additionality demonstration, leakage deduction, uncertainty deduction, field monitoring (e.g., water-level tubes / remote sensing), and third-party validation/verification. Accordingly, `src/mrv/scenarios.py` labels all abatement outputs strictly as **`MODELLED_MITIGATION_POTENTIAL_NOT_CERTIFIED_CREDITS`** and models **Low / Central / High** AWD & DSR tiers including N₂O trade-offs and yield/water safeguards.

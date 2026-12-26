# Nested Iterative Habitat Radiomics and Digital Twin Simulation for Rectal Cancer

This repository contains the code used in our study on pretreatment prediction of pathological complete response (pCR) following neoadjuvant chemoradiotherapy in locally advanced rectal cancer.

## Overview

The framework combines nested iterative habitat radiomics based on pretreatment T2-weighted MRI with an ADC-based digital twin model. Whole-tumor radiomic features are first used to construct a baseline classifier. Local patch features are then used to generate spatial probability maps, from which high-risk subregions and micro-habitats are iteratively identified using k-means clustering. Features extracted from the final micro-habitats are used to construct the habitat radiomic signature (Hab_sign).

The resulting habitat probability maps are further coupled with pretreatment ADC-derived tumor cellularity in a reaction–diffusion digital twin model to simulate patient-specific tumor evolution during chemoradiotherapy.

## Main Components

- Image preprocessing and isotropic resampling
- Whole-tumor radiomic feature extraction using PyRadiomics
- Patient-level out-of-fold habitat map generation
- Two-level nested habitat localization
- Clinical, radiomics, nested habitat, and combined model evaluation
- Calibration, discrimination, and survival analyses
- ADC-based reaction–diffusion digital twin simulation

## Requirements

- Python 3.11
- NumPy
- pandas
- SciPy
- scikit-learn
- PyRadiomics
- Matplotlib


## Data Availability

Patient-level imaging and clinical data are not publicly available because of patient privacy and institutional data-use restrictions. Analysis scripts are provided for methodological transparency and reproducibility.

## Citation

Please cite the accompanying manuscript when using this code:

**Response-Guided Micro-Habitat Radiomics Coupled with Digital Twin Simulation for Individualized Prediction of Pathological Complete Response Following Neoadjuvant Chemoradiotherapy in Rectal Cancer.**

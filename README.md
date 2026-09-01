Land Cover Classification

A GeoAI-based project for land-cover classification using remote sensing data, machine learning, and deep learning methods.

---

1. Project Overview

This project aims to develop a reproducible and scientifically defensible workflow for land-cover classification using remote sensing data and GeoAI methods.

The project covers the complete workflow from data acquisition and preprocessing to model development, evaluation, and final land-cover mapping.

---

2. Objectives

- Acquire and document suitable remote sensing and ancillary datasets.
- Preprocess and harmonize spatial data.
- Prepare reliable training, validation, and test datasets.
- Extract and engineer relevant features.
- Develop machine learning and deep learning classification models.
- Evaluate model performance using appropriate accuracy metrics.
- Generate the final land-cover classification map.
- Maintain a reproducible and well-documented workflow.

---

3. Project Workflow

Data Acquisition
       ↓
Data Documentation
       ↓
Preprocessing
       ↓
Training / Validation / Test Data
       ↓
Feature Engineering
       ↓
Model Development
       ↓
Model Evaluation
       ↓
Final Classification
       ↓
Accuracy Assessment
       ↓
Final Land-Cover Map

---

4. Repository Structure

├── configs/        Project configuration and class definitions
├── data/           Project datasets and data documentation
├── docs/           Project documentation and reports
├── notebooks/      Exploratory analysis and experiments
├── outputs/        Generated figures, maps, metrics, and tables
├── src/            Main source code
└── tests/          Tests and validation

---

5. Data

The project may use remote sensing and ancillary geospatial datasets such as:

- Optical satellite imagery
- SAR data
- Digital Elevation Models
- Existing land-cover products
- Vector reference data
- Other relevant ancillary datasets

Detailed information about datasets, sources, spatial/temporal resolution, preprocessing, and licensing is maintained in:

"docs/data_description.md"

Raw and large processed datasets are not stored directly in the Git repository.

---

6. Classification System

The land-cover class definition will be determined during the project based on the selected classification standard and available reference data.

The final class definitions are maintained in:

"configs/classes.yaml"

---

7. Models

The project may evaluate multiple classification approaches, including:

- Random Forest
- Support Vector Machine
- Gradient Boosting / XGBoost
- Deep Learning models

The final model selection will be based on quantitative evaluation and scientific considerations rather than accuracy alone.

---

8. Evaluation

Model performance will be assessed using appropriate metrics, potentially including:

- Overall Accuracy (OA)
- Producer's Accuracy (PA)
- User's Accuracy (UA)
- F1-score
- Intersection over Union (IoU)
- Cohen's Kappa
- Confusion Matrix

The final evaluation methodology will be documented in:

"docs/methodology.md"

---

9. Reproducibility

The project follows a reproducible workflow.

Important parameters and configurations are maintained in:

"configs/"

Reusable processing and modeling code is maintained in:

"src/"

Experimental analysis is maintained in:

"notebooks/"

---

10. Contribution Workflow

Contributors work through role-specific branches.

Role Branch
     ↓
Development
     ↓
Pull Request
     ↓
Review
     ↓
review branch
     ↓
Project Lead Approval
     ↓
main

Direct changes to the "main" branch are not permitted.

---

11. Documentation

Project documentation is maintained in:

"docs/"

Key documents include:

- Project overview
- Data description
- Methodology
- Experiment documentation
- Final report

---

12. Project Status

Status: In Development

The repository structure and project workflow are currently being established.

---

13. Team

Role| Member
Project Lead| TBD
Data & Resource Acquisition| TBD
Data Preprocessing| TBD
Modeling| TBD
Evaluation| TBD
Geospatial Analysis| TBD
Documentation| TBD

---

14. License

License information will be added when the project licensing decision is finalized.

---

15. References

Relevant datasets, scientific papers, standards, software libraries, and other references will be documented here as the project develops

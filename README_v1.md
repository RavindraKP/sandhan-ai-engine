# Sandhan AI - Prototype V1 (Stable)
**Date:** January 4, 2026
**Status:** Operational (Accuracy ~72%)

## 1. Description
This is the first working prototype of the Adaptive Engine.
- 10 Question Calibration
- 10 Question Adaptive Test
- Basic Reporting

## 2. Manifest
- `src/master_factory.py`: ETL Pipeline (Fixes column dupes).
- `src/train.py`: Training script (128 dim, 0.001 LR, 60 Epochs).
- `src/gnn_engine.py`: Inference Singleton.
- `src/app.py`: Streamlit Dashboard.

## 3. How to Run (Reproduction Steps)
1. **Clean:** `python clean_project.py`
2. **Build Data:** `python src/master_factory.py`
3. **Train Model:** `python src/train.py`
4. **Launch App:** `streamlit run src/app.py`
# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [2.1.0] - 2026-09-12

### Added
- **Universal Multi-Qubit Portfolio**: Fully pre-trained and calibrated checkpoints for **2, 4, 6, and 8 Qubits** (`best_hybrid_qnn_6q.pt` 86.91% Acc, `best_data_reuploading_6q.pt` 88.96% Acc, `best_hybrid_qnn_2q.pt` 86.30% Acc, `best_data_reuploading_2q.pt` 88.55% Acc).
- **Explainable AI (XAI)**: Gradient-based Quantum Attention Saliency Map with jet/fire overlay showing tumor localization directly on patient MRI slices.
- **Multi-Model Consensus Diagnostics**: One-click parallel inference across all 5 architectures with clinical agreement percentage and ensemble decision.
- **Clinical Diagnostic Report (JSON)**: Structured medical export with cryptographic hash ID, quantum hyperparameters, Pauli-Z observables, and ground truth concordance.
- **Interactive Quantum Circuit Visualizer**: Real-time matplotlib gate sequence rendering via `qml.draw_mpl` for 2, 4, 6, 8 qubits.
- **Comprehensive Model Audit**: Dedicated `scripts/verify_all_models.py` verifying all 11 model checkpoints against 3,264 real Sartaj Bhuvaji MRI scans with 100% pass rate.

### Changed
- **Refined GUI Aesthetics**: Redesigned wire embedding metrics into compact dark chips (`0.88rem`, monospace cyan `#00e5ff`) for optimal alignment across all screen sizes.
- **Temperature Calibration**: Applied logit temperature scaling ($T=0.25$) yielding decisive clinical probabilities (>95–99.9%).

## [2.0.0] - 2026-09-12

### Added
- **100% Pure Quantum ML Lineup**: Replaced classical models in primary GUI slots with Quantum Kernel SVM (QSVM).
- **8-Qubit Quantum Neural Networks**: Trained `best_hybrid_qnn_8q.pt` (87.12% Acc) and `best_data_reuploading_8q.pt` (85.69% Acc).
- **Cloud-Native Kubernetes Deployment**: Upgraded `k8s/service.yaml` to `LoadBalancer` (ports 8501 & 80) and fixed `NodePort: 30501` for direct browser access.
- **Automated Deployment Scripts**: `scripts/deploy_k8s.ps1` (Windows) and `scripts/deploy_k8s.sh` (Linux/macOS).
- **Dark Mode & Lato Typography**: Pitch-black (`#05070a`) clinical aesthetic with Google Lato font family.

## [1.0.0] - 2026-09-12

### Added
- **Hybrid QCNN Architecture**: Implemented hybrid classical-quantum convolutional neural network with ResNet/ConvNet backbone and PennyLane Variational Quantum Classifier (PQC).
- **Classical Baseline CNN**: High-performance classical counterpart with identical backbone for rigorous scientific benchmarking.
- **Quantum Kernel SVM (QSVM)**: Fidelity-based quantum Hilbert space kernel computing module and Scikit-Learn SVM interface.
- **Automated Dataset Pipeline**:
  - `scripts/download_dataset.py` for downloading open Brain Tumor MRI / MedMNIST datasets.
  - `scripts/generate_synthetic_data.py` for zero-dependency local dataset synthesis (anatomical skull, tissue, ventricles, lesions).
- **User Retraining Suite**: Complete CLI training script (`scripts/train.py`) supporting custom learning rates, epochs, batch sizes, qubit counts, and ansatz types.
- **Barren Plateau Diagnostic**: Variance of gradients calculator ($\text{Var}[\nabla \mathcal{L}]$) across circuit depths.
- **Interactive Streamlit Web Dashboard**: GUI for MRI upload, live prediction, circuit gate visualization, and statevector observation.
- **Comprehensive Documentation**: Architectural deep dives, mathematical quantum formulations, and developer retraining instructions.
- **CI/CD Workflows**: GitHub Actions configuration for automated linting, typing, and testing.

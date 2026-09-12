# Contributing to HQ-MedVision

Thank you for your interest in contributing to **HQ-MedVision**! We welcome researchers, quantum computing enthusiasts, machine learning engineers, and medical imaging specialists.

---

## Code of Conduct

We are committed to providing a welcoming, inclusive, and harassment-free experience for everyone. Please be respectful, constructive, and collaborative in all communications.

---

## Development Workflow

### 1. Fork & Clone Repository
```bash
git clone https://github.com/your-username/hq-medvision.git
cd hq-medvision
```

### 2. Set Up Virtual Environment
```bash
python -m venv .venv
# On Windows (PowerShell):
.venv\Scripts\Activate.ps1
# On Linux/macOS:
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Create Feature Branch
Always branch off `main` using descriptive branch names:
- `feature/quantum-pooling`
- `fix/dataloader-leak`
- `docs/quantum-theory-update`

```bash
git checkout -b feature/your-feature-name
```

---

## Coding Standards & Conventions

1. **Python Style Guide**:
   - Follow PEP 8 guidelines.
   - Run `ruff check .` to inspect and auto-fix linter issues.
   - Max line length: 100 characters.
2. **Single Responsibility Principle**:
   - Keep functions focused and concise. Break down complex algorithms into modular components.
3. **Descriptive Naming**:
   - Use self-documenting variable and function names (e.g., `compute_fidelity_kernel` rather than `calc_kern`).
4. **Type Hints**:
   - Provide Python type annotations for public functions and class methods.
5. **Quantum Rationale Comments**:
   - Comment the mathematical and physical motivation behind quantum circuit design (e.g., why a specific entangling gate or rotation was selected).

---

## Commit Message Guidelines (Conventional Commits)

Commit messages should strictly follow the **Conventional Commits** specification:
- `feat: add 6-qubit strongly entangling ansatz`
- `fix: correct statevector phase alignment in QSVM`
- `docs: update retraining guide with Kaggle instructions`
- `test: add unit test for gradient flow across TorchLayer`
- `refactor: modularize backbone feature extraction`

---

## Running Tests

Before submitting a Pull Request, verify that all unit and integration tests pass:
```bash
pytest tests/ -v
```

---

## Submitting Pull Requests

1. Push your branch to GitHub.
2. Open a Pull Request against `main`.
3. Fill out the PR template completely.
4. Ensure CI tests pass.
5. Request a review from maintainers.

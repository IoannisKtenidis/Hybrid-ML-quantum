# 🐳 Cloud-Native Deployment Guide: Docker & Kubernetes Orchestration

This guide outlines the production deployment architecture for **HQ-MedVision** (Quantum-Enhanced Brain Tumor MRI Diagnostic Suite) using **Docker**, **Docker Compose**, and **Kubernetes (K8s)**.

---

## 🏗️ 1. Architecture Overview

```
                        [ Internet / Hospital Network ]
                                      │
                                      ▼
                        [ Ingress Controller (NGINX) ]
                         (WebSocket & HTTP Routing)
                                      │
                                      ▼
                           [ ClusterIP Service ]
                               (Port 80:8501)
                                      │
                 ┌────────────────────┴────────────────────┐
                 ▼                                         ▼
     ┌───────────────────────┐                 ┌───────────────────────┐
     │  Pod 1: HQ-MedVision  │                 │  Pod 2: HQ-MedVision  │
     │  - Streamlit UI       │                 │  - Streamlit UI       │
     │  - PyTorch Engine     │                 │  - PyTorch Engine     │
     │  - PennyLane QPU/Sim  │                 │  - PennyLane QPU/Sim  │
     └───────────┬───────────┘                 └───────────┬───────────┘
                 │                                         │
                 └────────────────────┬────────────────────┘
                                      ▼
                       [ PersistentVolumeClaim (5Gi) ]
                        - checkpoints/best_*.pt
                        - data/processed/
```

### Key Highlights
- **Stateless Application Layer**: Streamlit web workers handle concurrent inference requests.
- **Horizontal Pod Autoscaling (HPA)**: Automatically scales between 2 and 8 replicas based on CPU/Memory load.
- **Persistent Storage**: Model checkpoints (`.pt` files) are decoupled from ephemeral container filesystems via `PersistentVolumeClaim` (PVC).
- **Health Probing**: Real-time liveness and readiness monitoring via Streamlit's internal `/_stcore/health` endpoint.

---

## 📦 2. Standalone Docker Deployment

### Prerequisites
- Docker Engine 24.0+ or Docker Desktop installed.

### Build the Image
```bash
# Build the optimized production image
docker build -t hq-medvision:latest .
```

### Run Container
```bash
# Run standalone with port forwarding and checkpoint persistence
docker run -d \
  --name hq-medvision \
  -p 8501:8501 \
  -v $(pwd)/checkpoints:/app/checkpoints \
  -v $(pwd)/data/processed:/app/data/processed:ro \
  --restart unless-stopped \
  hq-medvision:latest
```

Access the dashboard in your browser:
👉 **`http://localhost:8501`**

### Check Container Health & Logs
```bash
docker ps
docker logs -f hq-medvision
```

---

## 🐙 3. Local Multi-Service with Docker Compose

Docker Compose manages volume bindings, container restart policies, and resource limits in a declarative manner.

### Start Service
```bash
docker compose up -d --build
```

### View Status & Live Logs
```bash
docker compose ps
docker compose logs -f hq-medvision-app
```

### Stop Service
```bash
docker compose down
```

---

## ☸️ 4. Kubernetes Deployment

All Kubernetes manifests are organized cleanly inside the [`k8s/`](file:///c:/Users/jokte/OneDrive%20-%20uowm.gr/%CE%95%CF%80%CE%B9%CF%86%CE%AC%CE%BD%CE%B5%CE%B9%CE%B1%20%CE%B5%CF%81%CE%B3%CE%B1%CF%83%CE%AF%CE%B1%CF%82/New%20Quantum%20ML%20-%20Project/k8s) directory.

### Structure
| File | Role |
|---|---|
| [`namespace.yaml`](file:///c:/Users/jokte/OneDrive%20-%20uowm.gr/%CE%95%CF%80%CE%B9%CF%86%CE%AC%CE%BD%CE%B5%CE%B9%CE%B1%20%CE%B5%CF%81%CE%B3%CE%B1%CF%83%CE%AF%CE%B1%CF%82/New%20Quantum%20ML%20-%20Project/k8s/namespace.yaml) | Isolates deployment in the `hq-medvision` namespace |
| [`configmap.yaml`](file:///c:/Users/jokte/OneDrive%20-%20uowm.gr/%CE%95%CF%80%CE%B9%CF%86%CE%AC%CE%BD%CE%B5%CE%B9%CE%B1%20%CE%B5%CF%81%CE%B3%CE%B1%CF%83%CE%AF%CE%B1%CF%82/New%20Quantum%20ML%20-%20Project/k8s/configmap.yaml) | Environment configurations (ports, simulation backends) |
| [`pvc.yaml`](file:///c:/Users/jokte/OneDrive%20-%20uowm.gr/%CE%95%CF%80%CE%B9%CF%86%CE%AC%CE%BD%CE%B5%CE%B9%CE%B1%20%CE%B5%CF%81%CE%B3%CE%B1%CF%83%CE%AF%CE%B1%CF%82/New%20Quantum%20ML%20-%20Project/k8s/pvc.yaml) | Allocates persistent storage for model checkpoints |
| [`deployment.yaml`](file:///c:/Users/jokte/OneDrive%20-%20uowm.gr/%CE%95%CF%80%CE%B9%CF%86%CE%AC%CE%BD%CE%B5%CE%B9%CE%B1%20%CE%B5%CF%81%CE%B3%CE%B1%CF%83%CE%AF%CE%B1%CF%82/New%20Quantum%20ML%20-%20Project/k8s/deployment.yaml) | 2-pod RollingUpdate deployment with non-root security |
| [`service.yaml`](file:///c:/Users/jokte/OneDrive%20-%20uowm.gr/%CE%95%CF%80%CE%B9%CF%86%CE%AC%CE%BD%CE%B5%CE%B9%CE%B1%20%CE%B5%CF%81%CE%B3%CE%B1%CF%83%CE%AF%CE%B1%CF%82/New%20Quantum%20ML%20-%20Project/k8s/service.yaml) | LoadBalancer service exposing ports 8501 & 80, with NodePort 30501 |
| [`ingress.yaml`](file:///c:/Users/jokte/OneDrive%20-%20uowm.gr/%CE%95%CF%80%CE%B9%CF%86%CE%AC%CE%BD%CE%B5%CE%B9%CE%B1%20%CE%B5%CF%81%CE%B3%CE%B1%CF%83%CE%AF%CE%B1%CF%82/New%20Quantum%20ML%20-%20Project/k8s/ingress.yaml) | NGINX routing with Streamlit WebSocket timeouts |
| [`hpa.yaml`](file:///c:/Users/jokte/OneDrive%20-%20uowm.gr/%CE%95%CF%80%CE%B9%CF%86%CE%AC%CE%BD%CE%B5%CE%B9%CE%B1%20%CE%B5%CF%81%CE%B3%CE%B1%CF%83%CE%AF%CE%B1%CF%82/New%20Quantum%20ML%20-%20Project/k8s/hpa.yaml) | Dynamic autoscaling between 2 and 8 pods |
| [`kustomization.yaml`](file:///c:/Users/jokte/OneDrive%20-%20uowm.gr/%CE%95%CF%80%CE%B9%CF%86%CE%AC%CE%BD%CE%B5%CE%B9%CE%B1%20%CE%B5%CF%81%CE%B3%CE%B1%CF%83%CE%AF%CE%B1%CF%82/New%20Quantum%20ML%20-%20Project/k8s/kustomization.yaml) | Declarative single-command cluster deployment |

---

### Automated One-Click Deployment Script
For instant deployment on Windows (PowerShell):
```powershell
.\scripts\deploy_k8s.ps1
```
For Linux / macOS (Bash):
```bash
chmod +x scripts/deploy_k8s.sh
./scripts/deploy_k8s.sh
```

---

### Step 4.1: Manual Deployment with Kustomize (One Command)
```bash
# Apply all resources in order
kubectl apply -k k8s/
```

Alternatively, apply manifests individually:
```bash
kubectl apply -f k8s/namespace.yaml
kubectl apply -f k8s/configmap.yaml
kubectl apply -f k8s/pvc.yaml
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml
kubectl apply -f k8s/ingress.yaml
kubectl apply -f k8s/hpa.yaml
```

---

### Step 4.2: Verify Cluster State
```bash
# Check running pods in namespace
kubectl get pods -n hq-medvision

# Check deployment and replicas
kubectl get deployment -n hq-medvision

# Check service endpoints
kubectl get svc -n hq-medvision

# Check persistent volume claims
kubectl get pvc -n hq-medvision
```

---

### Step 4.3: Port-Forwarding (Local Testing on Minikube / Kind)
If running without a cloud LoadBalancer or Ingress Controller:
```bash
kubectl port-forward svc/hq-medvision-service 8501:80 -n hq-medvision
```
Then visit:
👉 **`http://localhost:8501`**

---

### Step 4.4: Ingress Domain Setup
If using Ingress, map `hq-medvision.local` in your hosts file (`/etc/hosts` on Linux/macOS or `C:\Windows\System32\drivers\etc\hosts` on Windows):
```text
127.0.0.1 hq-medvision.local
```
Then access:
👉 **`http://hq-medvision.local`**

---

## ☁️ 5. Cloud Kubernetes Environments (AWS EKS, GCP GKE, Azure AKS)

When pushing to production cloud clusters:

1. **Tag & Push Image to Container Registry**:
   ```bash
   # AWS ECR
   aws ecr get-login-password --region us-east-1 | docker login --username AWS --password-stdin <ACCOUNT_ID>.dkr.ecr.us-east-1.amazonaws.com
   docker tag hq-medvision:latest <ACCOUNT_ID>.dkr.ecr.us-east-1.amazonaws.com/hq-medvision:latest
   docker push <ACCOUNT_ID>.dkr.ecr.us-east-1.amazonaws.com/hq-medvision:latest

   # GCP GCR/Artifact Registry
   docker tag hq-medvision:latest gcr.io/<PROJECT_ID>/hq-medvision:latest
   docker push gcr.io/<PROJECT_ID>/hq-medvision:latest
   ```

2. **Update Image in `k8s/deployment.yaml`** to reference your remote repository.

3. **StorageClass for PVC**:
   Ensure your cloud cluster has a CSI provisioner configured:
   - AWS: `gp3` (EBS) or `efs-sc` (EFS for ReadWriteMany)
   - GCP: `standard-rwo` (Persistent Disk) or `filestore`
   - Azure: `managed-csi` or `azurefile-csi`

---

## ⚡ 6. Production Streamlit WebSocket Notes

Streamlit relies heavily on real-time **WebSockets** (`/_stcore/stream`) for client-server state synchronization. When deploying behind Kubernetes Ingress or reverse proxies:
- **Proxy Timeouts**: Set `proxy-read-timeout` and `proxy-send-timeout` to at least `3600` seconds (configured in [`k8s/ingress.yaml`](file:///c:/Users/jokte/OneDrive%20-%20uowm.gr/%CE%95%CF%80%CE%B9%CF%86%CE%AC%CE%BD%CE%B5%CE%B9%CE%B1%20%CE%B5%CF%81%CE%B3%CE%B1%CF%83%CE%AF%CE%B1%CF%82/New%20Quantum%20ML%20-%20Project/k8s/ingress.yaml)) so long sessions do not randomly disconnect.
- **Session Affinity**: For multi-replica deployments without sticky sessions, Streamlit's WebSocket connection should be bound with cookie affinity or sticky sessions if session state is maintained on individual pod instances.

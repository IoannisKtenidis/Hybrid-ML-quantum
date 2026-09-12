#!/usr/bin/env bash
# ==============================================================================
# HQ-MedVision: Automated Kubernetes Deployment & Access Script (Bash)
# ==============================================================================

set -e

echo "======================================================================"
echo "  HQ-MedVision: Cloud-Native Kubernetes Deployment & Verification     "
echo "======================================================================"

# 1. Check for kubectl
if ! command -v kubectl &> /dev/null; then
    echo "[!] Error: 'kubectl' command line tool was not found in PATH."
    exit 1
fi

# 2. Check cluster connection
echo "[*] Checking Kubernetes cluster connectivity..."
if ! kubectl cluster-info &> /dev/null; then
    echo "[!] Kubernetes cluster is not currently responding."
    echo "    Please ensure your Kubernetes cluster (Minikube, Kind, Docker Desktop, or Cloud) is running."
    exit 1
fi
echo "[+] Kubernetes cluster is active and reachable!"

# 3. Build image if docker is present
if command -v docker &> /dev/null; then
    echo "[*] Building local Docker image 'hq-medvision:latest'..."
    docker build -t hq-medvision:latest . || true
fi

# 4. Deploy via Kustomize
echo "[*] Applying Kubernetes manifests (k8s/kustomization.yaml)..."
kubectl apply -k k8s/

# 5. Wait for rollout
echo "[*] Waiting for HQ-MedVision pods to achieve Ready state..."
kubectl rollout status deployment/hq-medvision-deployment -n hq-medvision --timeout=120s

# 6. Display Endpoints
echo ""
echo "======================================================================"
echo "  HQ-MedVision Kubernetes Service is Live and Accessible!             "
echo "======================================================================"
kubectl get pods -n hq-medvision
echo ""
kubectl get svc -n hq-medvision
echo ""
echo "🌐 Browser Access Endpoints:"
echo "  • LoadBalancer (Docker Desktop/Cloud): http://localhost:8501"
echo "  • NodePort:                            http://localhost:30501"
echo "  • Port-Forward:                        kubectl port-forward svc/hq-medvision-service 8501:8501 -n hq-medvision"

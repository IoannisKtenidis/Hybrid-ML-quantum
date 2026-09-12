# ==============================================================================
# HQ-MedVision: Automated Kubernetes Deployment & Access Script (PowerShell)
# ==============================================================================

Write-Host "======================================================================" -ForegroundColor Cyan
Write-Host "  HQ-MedVision: Cloud-Native Kubernetes Deployment & Verification     " -ForegroundColor Cyan
Write-Host "======================================================================" -ForegroundColor Cyan

# 1. Check for kubectl
if (-not (Get-Command kubectl -ErrorAction SilentlyContinue)) {
    Write-Host "[!] Error: 'kubectl' command line tool was not found in PATH." -ForegroundColor Red
    Write-Host "    Please install kubectl or Docker Desktop with Kubernetes enabled." -ForegroundColor Yellow
    exit 1
}

# 2. Check cluster connection
Write-Host "[*] Checking Kubernetes cluster connectivity..." -ForegroundColor Cyan
$clusterInfo = kubectl cluster-info 2>&1
if ($LASTEXITCODE -ne 0) {
    Write-Host "[!] Kubernetes cluster is not currently responding." -ForegroundColor Yellow
    Write-Host "    How to activate Kubernetes on your machine:" -ForegroundColor White
    Write-Host "    1. Open Docker Desktop" -ForegroundColor Gray
    Write-Host "    2. Click Settings (gear icon) -> 'Kubernetes'" -ForegroundColor Gray
    Write-Host "    3. Check 'Enable Kubernetes' -> Click 'Apply & restart'" -ForegroundColor Gray
    Write-Host "    4. Wait for the Kubernetes status indicator in Docker Desktop to turn green." -ForegroundColor Gray
    Write-Host "    5. Re-run this script: .\scripts\deploy_k8s.ps1" -ForegroundColor Gray
    exit 1
}
Write-Host "[+] Kubernetes cluster is active and reachable!" -ForegroundColor Green

# 3. Build docker image if docker daemon is up
if (Get-Command docker -ErrorAction SilentlyContinue) {
    Write-Host "[*] Checking Docker daemon status..." -ForegroundColor Cyan
    $dockerCheck = docker info 2>&1
    if ($LASTEXITCODE -eq 0) {
        Write-Host "[*] Building local Docker image 'hq-medvision:latest'..." -ForegroundColor Cyan
        docker build -t hq-medvision:latest .
        if ($LASTEXITCODE -ne 0) {
            Write-Host "[!] Docker build encountered issues. Continuing with cluster manifests..." -ForegroundColor Yellow
        } else {
            Write-Host "[+] Docker image built successfully." -ForegroundColor Green
        }
    }
}

# 4. Deploy all resources via Kustomize
Write-Host "[*] Applying Kubernetes manifests (k8s/kustomization.yaml)..." -ForegroundColor Cyan
kubectl apply -k k8s/

# 5. Wait for deployment rollout
Write-Host "[*] Waiting for HQ-MedVision pods to achieve Ready state..." -ForegroundColor Cyan
kubectl rollout status deployment/hq-medvision-deployment -n hq-medvision --timeout=120s

# 6. Display Service Endpoints
Write-Host ""
Write-Host "======================================================================" -ForegroundColor Green
Write-Host "  HQ-MedVision Kubernetes Service is Live and Accessible!             " -ForegroundColor Green
Write-Host "======================================================================" -ForegroundColor Green

Write-Host "Cluster Pods:" -ForegroundColor White
kubectl get pods -n hq-medvision

Write-Host ""
Write-Host "Exposed Service Endpoints:" -ForegroundColor White
kubectl get svc -n hq-medvision

Write-Host ""
Write-Host "🌐 How to Access HQ-MedVision in your Browser:" -ForegroundColor Cyan
Write-Host "  Option 1 (LoadBalancer / Docker Desktop): http://localhost:8501" -ForegroundColor White
Write-Host "  Option 2 (NodePort):                      http://localhost:30501" -ForegroundColor White
Write-Host "  Option 3 (Port Forwarding):" -ForegroundColor White
Write-Host "            kubectl port-forward svc/hq-medvision-service 8501:8501 -n hq-medvision" -ForegroundColor Yellow
Write-Host ""

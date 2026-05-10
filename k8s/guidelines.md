# k8s/ - Kubernetes Manifests

## Structure

```
k8s/
└── base/                   # Base manifests (kustomize)
    ├── namespace.yaml      # medical-rag namespace
    ├── configmap.yaml      # Non-sensitive config (env vars, prompts)
    ├── secrets.yaml        # Secret template (DO NOT commit real values)
    ├── deployment.yaml     # App deployment (3 replicas, security hardened)
    ├── service.yaml        # ClusterIP service
    ├── ingress.yaml        # ALB + WAF + SSL
    ├── hpa.yaml            # Auto-scaling (2-10 pods)
    └── kustomization.yaml  # Kustomize config
```

## Deploy

```bash
# First time
make k8s-deploy

# Or manually
kubectl apply -k k8s/base/

# Check status
make k8s-status

# View logs
make k8s-logs

# Remove
make k8s-destroy
```

## Secrets Management

**DO NOT** put real secrets in `secrets.yaml`. Use one of:

1. **AWS Secrets Manager + External Secrets Operator** (recommended)
2. **kubectl create secret** (manual)
3. **Sealed Secrets** (GitOps-friendly)

```bash
# Option: Create secret manually
kubectl create secret generic medical-rag-secrets \
  --from-literal=openai-api-key=sk-... \
  --from-literal=pinecone-api-key=pcsk-... \
  --from-literal=database-url=postgresql://... \
  -n medical-rag
```

## Required AWS Resources

Before deploying, ensure these exist:
- EKS cluster
- ACM certificate for your domain
- WAFv2 WebACL
- IAM role for service account (IRSA)
- RDS PostgreSQL instance
- ElastiCache Redis cluster

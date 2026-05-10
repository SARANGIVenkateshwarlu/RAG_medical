#!/bin/bash
# Health check for Docker/K8s
curl -fsS http://localhost:8080/health || exit 1

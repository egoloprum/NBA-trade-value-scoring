# System Architecture

This document describes both the MVP architecture and the target production architecture.

---

# 1. MVP Architecture

## Architecture Diagram

## ![Current Architecture](current.png)

# 2. Target Production Architecture

![Production Architecture](future.png)

## Architecture Diagram

---

# MVP vs Production

| Area        | MVP                 | Production                |
| ----------- | ------------------- | ------------------------- |
| Storage     | Local Parquet       | Distributed Data Lake     |
| Serving     | Single API instance | Kubernetes deployment     |
| Features    | Static files        | Central feature store     |
| Monitoring  | Basic logs          | Metrics + drift detection |
| Scalability | Local only          | Horizontally scalable     |

---

# Design Goals

- Low-latency inference
- Reproducible training
- Point-in-time correctness
- Modular architecture
- Future streaming support

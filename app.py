from fastapi import FastAPI
from fastapi import HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Any
import numpy as np
import uvicorn
import os

from src.models.hybrid_model import HybridModel

app = FastAPI(title="Hybrid IDS API")

# CORS: allow local HTML pages to call the API during development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # TODO: restrict in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load the trained hybrid model (robust path handling)
model = HybridModel()
MODEL_LOADED = False
candidate_dirs = [
    "saved_hybrid_model",
    os.path.join("notebooks", "saved_hybrid_model"),
]
for d in candidate_dirs:
    try:
        if os.path.isdir(d):
            model.load(d)
            MODEL_LOADED = True
            print(f"[API] HybridModel loaded from: {d}")
            break
    except Exception as e:
        print(f"[API][WARN] Failed to load model from {d}: {e}")
if not MODEL_LOADED:
    print("[API][WARN] No model directory found. /dashboard will work, but /predict will return 503 until you save a model (e.g., 'saved_hybrid_model').")


class PredictRequest(BaseModel):
    samples: List[List[float]]


@app.get("/")
def root() -> Dict[str, Any]:
    return {"status": "ok", "service": "Hybrid IDS API", "endpoints": [
        "/dashboard", 
        "/predict", 
        "/devices", 
        "/threats", 
        "/analytics",
        "/threats_map",
        "/prediction_series",
        "/blockchain",
        "/alerts",
        "/events/recent",
    ]}


@app.get("/dashboard")
def get_dashboard() -> Dict[str, Any]:
    # Static example values for now. Replace with live aggregates as needed.
    return {
        "totals": {"devices": 247, "online": 231, "critical_alerts": 12, "security_score": 94.2},
        "trends": {
            "devices": [235, 240, 242, 245, 244, 246, 247],
            "alerts": [15, 12, 18, 14, 10, 12, 8],
            "network_health": [97.2, 98.1, 97.8, 98.5, 98.2, 98.9, 98.7],
        },
        "distribution": {"online": 231, "warning": 8, "offline": 8},
        "last_sync": "2025-09-07T20:00:00Z",
        "model_version": "hybrid-v1.0",
        # New aggregates for UI sections
        "alerts_by_severity": {"critical": 12, "medium": 5, "low": 12},
        "last_incident": {
            "time": "2025-09-07T22:15:00Z",
            "summary": "Unusual network traffic on Router-001",
        },
    }


@app.get("/devices")
def get_devices() -> Dict[str, Any]:
    devices = [
        {
            "id": "dev-001",
            "name": "Security Camera 01",
            "type": "camera",
            "ip": "192.168.1.15",
            "status": "online",
            "security": "secure",
            "location": "building-a",
            "last_activity": "2025-09-08T00:02:00Z",
        },
        {
            "id": "dev-002",
            "name": "Main Router",
            "type": "router",
            "ip": "192.168.1.1",
            "status": "online",
            "security": "warning",
            "location": "building-a",
            "last_activity": "2025-09-08T00:01:00Z",
        },
        {
            "id": "dev-003",
            "name": "Temperature Sensor 05",
            "type": "sensor",
            "ip": "192.168.1.42",
            "status": "offline",
            "security": "critical",
            "location": "outdoor",
            "last_activity": "2025-09-07T23:40:00Z",
        },
    ]

    return {
        "devices": devices,
        "counts_by_type": {"cameras": 89, "sensors": 76, "routers": 45, "smart_locks": 37},
        "counts_by_status": {"online": 231, "offline": 16},
        "counts_by_security": {"secure": 198, "warning": 37, "critical": 12},
        "counts_by_location": {"building_a": 98, "building_b": 87, "outdoor": 62},
        "pagination": {"page": 1, "page_size": 20, "total": 247},
    }


@app.get("/threats")
def get_threats() -> Dict[str, Any]:
    incidents = [
        {
            "id": "inc-1001",
            "timestamp": "2025-09-08T00:01:00Z",
            "device_id": "dev-003",
            "device_name": "Camera-015",
            "type": "Unauthorized Access Attempt",
            "severity": "critical",
            "anomaly_score": 3.42,
            "decision": 1,
            "class_probs": {"DoS": 0.12, "Probe": 0.06, "Normal": 0.01, "Other": 0.81},
            "status": "open",
            "notes": "Multiple failed login attempts detected.",
        },
        {
            "id": "inc-1002",
            "timestamp": "2025-09-07T23:50:00Z",
            "device_id": "dev-002",
            "device_name": "Main Router",
            "type": "Unusual Network Traffic",
            "severity": "warning",
            "anomaly_score": 2.15,
            "decision": 1,
            "class_probs": {"DoS": 0.22, "Probe": 0.31, "Normal": 0.10, "Other": 0.37},
            "status": "investigating",
            "notes": "Spike detected in outbound traffic.",
        },
    ]

    return {
        "totals": {"open_incidents": 12, "critical_today": 3, "warnings_today": 5, "resolved_today": 7},
        "timeline": {
            "times": ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
            "critical": [2, 1, 3, 2, 1, 2, 1],
            "warning": [5, 4, 6, 5, 3, 4, 3],
            "resolved": [8, 6, 9, 7, 5, 6, 4],
        },
        "incidents": incidents,
    }


@app.get("/analytics")
def get_analytics() -> Dict[str, Any]:
    return {
        "kpis": {
            "total_active_devices": 247,
            "security_score": 94.2,
            "critical_alerts": 8,
            "network_health": 98.7,
        },
        "performance_series": {
            "time_labels": ["00:00", "04:00", "08:00", "12:00", "16:00", "20:00", "24:00"],
            "cpu_usage": [25, 30, 45, 65, 70, 55, 35],
            "memory_usage": [40, 42, 48, 58, 62, 50, 45],
            "network_usage": [15, 20, 35, 80, 85, 60, 25],
        },
        "threat_timeline": {
            "times": ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
            "critical": [2, 1, 3, 2, 1, 2, 1],
            "warning": [5, 4, 6, 5, 3, 4, 3],
            "resolved": [8, 6, 9, 7, 5, 6, 4],
        },
        "device_status_distribution": {"online": 231, "warning": 8, "offline": 8},
        "traffic_series": {
            "times": ["00:00", "04:00", "08:00", "12:00", "16:00", "20:00", "24:00"],
            "bandwidth": [1.2, 0.8, 1.5, 2.4, 2.1, 1.8, 1.0],
            "peak_traffic": {"value": "2.4 GB/h", "time": "14:30"},
            "avg_bandwidth": {"value": "1.8 GB/h", "window": "last 24h"},
        },
        "uptime_by_category": [
            {"category": "Cameras", "count": 89, "uptime": 99.2},
            {"category": "Sensors", "count": 76, "uptime": 97.8},
            {"category": "Routers", "count": 45, "uptime": 94.1},
            {"category": "Smart Locks", "count": 37, "uptime": 98.5},
        ],
    }


@app.get("/threats_map")
def get_threats_map() -> Dict[str, Any]:
    """Geospatial distribution of threats for the map visualization."""
    return {
        "generated_at": "2025-09-08T17:00:00Z",
        "points": [
            {"lat": 37.7749, "lon": -122.4194, "severity": "high", "count": 5},   # SF
            {"lat": 34.0522, "lon": -118.2437, "severity": "medium", "count": 8}, # LA
            {"lat": 40.7128, "lon": -74.0060,  "severity": "low", "count": 11},   # NYC
            {"lat": 51.5074, "lon": -0.1278,   "severity": "medium", "count": 7},  # London
            {"lat": 35.6895, "lon": 139.6917,  "severity": "high", "count": 3},   # Tokyo
        ],
    }


@app.get("/prediction_series")
def get_prediction_series() -> Dict[str, Any]:
    """Series for AI threat prediction chart (time vs predicted risk)."""
    return {
        "times": ["00:00", "04:00", "08:00", "12:00", "16:00", "20:00", "24:00"],
        "predicted_risk": [0.12, 0.18, 0.25, 0.41, 0.37, 0.29, 0.20],  # 0..1
        "confidence_band": {
            "low":  [0.08, 0.12, 0.19, 0.33, 0.28, 0.22, 0.15],
            "high": [0.16, 0.24, 0.31, 0.48, 0.44, 0.36, 0.26],
        },
        "model_version": "hybrid-v1.0",
    }


@app.get("/blockchain")
def get_blockchain_overview() -> Dict[str, Any]:
    """Summary for blockchain ledger, smart contracts, and consensus."""
    return {
        "latest_blocks": [
            {"number": 847291, "tx_count": 12, "status": "confirmed"},
            {"number": 847290, "tx_count": 8,  "status": "confirmed"},
            {"number": 847289, "tx_count": 15, "status": "confirmed"},
        ],
        "smart_contracts": [
            {"name": "Security Protocol v2.1", "status": "active"},
            {"name": "Device Authentication",   "status": "active"},
            {"name": "Audit Trail Logger",       "status": "active"},
        ],
        "consensus": {"agreement_pct": 99.8, "active_validators": 847},
    }


@app.get("/alerts")
def get_alerts() -> Dict[str, Any]:
    """Alert feed used by the sidebar (severity, title, message, time)."""
    return {
        "alerts": [
            {
                "severity": "critical",
                "title": "DDoS Attack Detected",
                "message": "Multiple devices showing unusual traffic patterns",
                "time": "2025-09-08T17:02:00Z",
            },
            {
                "severity": "warning",
                "title": "Unauthorized Access Attempt",
                "message": "Failed login attempts on Camera-007",
                "time": "2025-09-08T16:57:00Z",
            },
            {
                "severity": "info",
                "title": "New Device Connected",
                "message": "Smart thermostat added to network",
                "time": "2025-09-08T16:00:00Z",
            },
        ]
    }


@app.get("/events/recent")
def get_recent_events() -> Dict[str, Any]:
    """Recent security/system events for the activity feed."""
    return {
        "events": [
            {"level": "success", "message": "Device authentication successful", "time": "2025-09-08T10:32:00Z"},
            {"level": "info",    "message": "Blockchain sync completed",        "time": "2025-09-08T10:28:00Z"},
            {"level": "warning", "message": "Anomaly detected and resolved",    "time": "2025-09-08T10:15:00Z"},
            {"level": "success", "message": "Security scan completed",          "time": "2025-09-08T10:00:00Z"},
        ]
    }


@app.post("/predict")
def predict(req: PredictRequest) -> Dict[str, Any]:
    if not MODEL_LOADED:
        raise HTTPException(status_code=503, detail="Model not loaded. Please train/save the model to 'saved_hybrid_model' and restart the API.")
    X = np.array(req.samples, dtype=float)
    anom_preds, attack_preds, scores = model.predict_detailed(X)
    results = []
    for i in range(len(X)):
        results.append(
            {
                "anomaly_decision": int(anom_preds[i]),
                "anomaly_score": float(scores[i]),
                "attack_class": str(attack_preds[i]),
            }
        )
    return {
        "results": results,
        "threshold": float(getattr(model, "threshold", np.nan)),
        "model_version": "hybrid-v1.0",
    }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)

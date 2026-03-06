"""
Health Drift Engine - Constants
Mathematical constants, domain definitions, and system parameters
"""

from typing import Dict, List

# ==================== DOMAIN DEFINITIONS ====================

DOMAIN_FEATURES: Dict[str, List[str]] = {
    "Neuro": [
        "gaitSpeedMs",
        "walkingAsymmetry", 
        "reactionTimeMs",
        "memoryScore",
        "remSleepHours",
        "awakenings"  # Sleep fragmentation indicator
    ],
    "Cardio": [
        "heartRateAvg",
        "hrvSdnnMs",
        "bloodOxygenAvg",
        "stepCadence"
    ],
    "Frailty": [
        "gaitSpeedMs",
        "walkingAsymmetry",
        "steps",
        "deepSleepHours"
    ]
}

# ==================== HAZARD MAPPING PARAMETERS ====================

HAZARD_BETAS: Dict[str, float] = {
    "Neuro": 7.0,
    "Cardio": 5.0,
    "Frailty": 6.0
}

# ==================== DOMAIN FUSION WEIGHTS ====================

DOMAIN_FUSION_WEIGHTS: Dict[str, float] = {
    "Neuro": 0.40,
    "Cardio": 0.35,
    "Frailty": 0.25
}

# ==================== STATUS THRESHOLDS ====================

STATUS_THRESHOLDS: Dict[str, Dict[str, float]] = {
    "Stable": {"min": 0.75, "max": 1.0},
    "Warning": {"min": 0.50, "max": 0.75},
    "Critical": {"min": 0.0, "max": 0.50}
}

STATUS_COLORS: Dict[str, str] = {
    "Stable": "#4CAF50",
    "Warning": "#FF9800", 
    "Critical": "#F44336"
}

# ==================== TIME WINDOWS ====================

SLOPE_WINDOWS: Dict[str, int] = {
    "long_term": 180,  # days
    "short_term": 30   # days
}

# ==================== ANOMALY DETECTION PARAMETERS ====================

ANOMALY_ZSCORE_THRESHOLD: float = 2.5
ANOMALY_ACCELERATION_MULTIPLIER: float = 3.0

# ==================== MISSING VALUE HANDLING ====================

MAX_FORWARD_FILL_DAYS: int = 3

# ==================== DEMOGRAPHIC BINS ====================

AGE_BINS: List[tuple] = [
    (18, 30),
    (30, 40),
    (40, 50),
    (50, 60),
    (60, 70),
    (70, 150)
]

BMI_BINS: List[tuple] = [
    (0, 18.5),    # Underweight
    (18.5, 25),   # Normal
    (25, 30),     # Overweight
    (30, 100)     # Obese
]

# ==================== KALMAN FILTER PARAMETERS ====================

KALMAN_PROCESS_NOISE: float = 0.01
KALMAN_MEASUREMENT_NOISE: float = 0.1

# ==================== FATIGUE RISK CLASSIFICATION ====================

FATIGUE_RISK_THRESHOLDS: Dict[str, Dict[str, float]] = {
    "Low": {"min": 0.0, "max": 0.3},
    "Medium": {"min": 0.3, "max": 0.6},
    "High": {"min": 0.6, "max": 1.0}
}

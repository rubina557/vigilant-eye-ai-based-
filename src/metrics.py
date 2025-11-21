import numpy as np

def _normalize_eye(ear, open_ear=0.30, closed_ear=0.10):
    """Normalize eye aspect ratio to 0-1 scale (1 = fully closed)"""
    if ear >= open_ear:
        return 0.0
    if ear <= closed_ear:
        return 1.0
    return (open_ear - ear) / (open_ear - closed_ear)

def _normalize_yawn(mar, baseline_mar=0.30, max_mar=1.2):
    """Normalize mouth aspect ratio to 0-1 scale (1 = maximum yawn)"""
    if mar <= baseline_mar:
        return 0.0
    val = (mar - baseline_mar) / (max_mar - baseline_mar)
    return float(np.clip(val, 0.0, 1.0))

def _normalize_head_movement(head_down, looking_away, head_tilted):
    """
    Combined head movement score based on medical research
    Each abnormal head position contributes to fatigue score
    """
    score = 0.0
    
    if head_down:
        score += 0.6  # Head down is strongest indicator (nodding off)
    if looking_away:
        score += 0.3  # Looking away indicates distraction/loss of attention
    if head_tilted:
        score += 0.2  # Head tilt can indicate fatigue or discomfort
    
    return min(score, 1.0)

def fatigue_score(ear, mar, head_down, looking_away, head_tilted):
    """
    Medical-grade fatigue scoring based on multiple indicators
    Weighting based on clinical research on drowsiness detection
    """
    eye_norm = _normalize_eye(ear)
    yawn_norm = _normalize_yawn(mar)
    head_norm = _normalize_head_movement(head_down, looking_away, head_tilted)

    # Medical weighting based on research:
    # Eye closure: 50%, Head movement: 30%, Yawning: 20%
    eye_component = eye_norm * 100.0
    head_component = head_norm * 100.0  
    yawn_component = yawn_norm * 100.0

    fatigue = 0.50 * eye_component + 0.30 * head_component + 0.20 * yawn_component
    fatigue = float(np.clip(fatigue, 0.0, 100.0))
    return fatigue
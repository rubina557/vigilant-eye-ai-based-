import numpy as np

def euclidean(a, b):
    return np.linalg.norm(a - b)

def eye_aspect_ratio(eye):
    """
    eye: Nx2 array of 6 points (expected)
    EAR = (|p2-p6| + |p3-p5|) / (2 * |p1-p4|)
    """
    eye = np.array(eye, dtype=float)
    if eye.shape[0] < 6:
        return 0.3
    A = euclidean(eye[1], eye[5])
    B = euclidean(eye[2], eye[4])
    C = euclidean(eye[0], eye[3])
    if C == 0:
        return 0.3
    ear = (A + B) / (2.0 * C)
    return float(ear)

def mouth_aspect_ratio(mouth):
    """
    Simple MAR: vertical / width ratio using chosen mouth landmarks.
    Expects at least 6 mouth points.
    """
    mouth = np.array(mouth, dtype=float)
    if mouth.shape[0] < 6:
        return 0.3
    vertical = np.linalg.norm(mouth[2] - mouth[3])
    width = np.linalg.norm(mouth[0] - mouth[1])
    if width == 0:
        width = 1.0
    mar = vertical / width
    return float(mar)
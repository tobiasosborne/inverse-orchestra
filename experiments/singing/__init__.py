"""Estimate a dominant sung line in an orchestral mixture."""

RATE = 16000
FPS = 25
HOP = RATE // FPS
SECONDS = 8
SAMPLES = SECONDS * RATE
FRAMES = SECONDS * FPS
PITCH_MIN = 34
PITCH_MAX = 88
STEPS = 2
BINS = (PITCH_MAX - PITCH_MIN) * STEPS + 1

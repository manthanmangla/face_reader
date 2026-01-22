"""
Emotion labels for 7-class facial expression classification.
"""

EMOTION_LABELS = {
    0: 'angry',
    1: 'disgust',
    2: 'fear',
    3: 'happy',
    4: 'sad',
    5: 'surprise',
    6: 'neutral'
}

NUM_CLASSES = 7

def get_emotion_name(label_idx: int) -> str:
    """Get emotion name from label index."""
    return EMOTION_LABELS.get(label_idx, 'unknown')

def get_emotion_idx(emotion_name: str) -> int:
    """Get label index from emotion name."""
    for idx, name in EMOTION_LABELS.items():
        if name == emotion_name.lower():
            return idx
    return -1

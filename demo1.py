import mediapipe as mp
print(mp.__file__)
print(getattr(mp, "__version__", "no version"))
print(hasattr(mp, "solutions"))
"""Frozen CLIP prompt bank used by the v3 verifier."""
CLIP_TEXT = {
    "night": "a street photo at night with artificial street lights",
    "rainy_night": "a street photo on a rainy night with wet reflective road",
    "rain": "a street photo in the rain with wet road",
    "sun": "a street photo in harsh direct sunlight with hard shadows and glare",
    "snow": "a street photo in snow",
    "overcast": "a street photo on an overcast cloudy day",
    "fog": "a street photo in thick fog"
}
CLIP_NEUTRAL = {
    "night": "a street photo on a clear sunny day",
    "rainy_night": "a street photo on a clear sunny day",
    "rain": "a street photo on a clear sunny day",
    "sun": "a street photo in soft even daylight",
    "snow": "a street photo on a clear sunny day",
    "overcast": "a street photo on a clear sunny day",
    "fog": "a street photo on a clear sunny day"
}

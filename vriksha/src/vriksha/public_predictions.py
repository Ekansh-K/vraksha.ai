"""Score gates for suggestions from the pinned hosted bundle."""

BUNDLE_SHA256 = "8f283c0e203424ed09648e46390db1572054ed9ae0e779af74c8a5b62be58e88"
VERSION = "suggestions-2"

# Development score cutoffs. These scores are not calibrated probabilities.
MIN_SCORE = {
    "tomato": {
        "Tomato___Bacterial_spot": 0.50,
        "Tomato___Late_blight": 0.60,
        "Tomato___Septoria_leaf_spot": 0.70,
        "Tomato___healthy": 0.50,
    },
    "potato": {
        "Potato___Early_blight": 0.80,
        "Potato___Late_blight": 0.70,
        "Potato___healthy": 0.85,
    },
    "maize": {
        "Corn_(maize)___Common_rust_": 0.80,
        "Corn_(maize)___healthy": 0.80,
    },
    "rice": {
        "rice___brown_spot": 0.80,
        "rice___leaf_blast": 0.75,
        "rice___healthy": 0.95,
    },
    "pepper": {
        "pepper___bacterial_spot": 0.75,
        "pepper___healthy": 0.75,
    },
    "chilli": {
        "chilli___powdery_mildew": 0.65,
        "chilli___healthy": 0.75,
    },
    "cassava": {
        "cassava___cassava_bacterial_blight": 0.75,
        "cassava___cassava_mosaic_disease": 0.75,
        "cassava___healthy": 0.75,
    },
}


def suggest(models, crop, image):
    scores = models.scores(crop, image)
    best = int(scores.argmax())
    label = models.heads[crop].labels[best]
    minimum = MIN_SCORE[crop].get(label)
    if minimum is None or scores[best] < minimum:
        return None
    return models.match(crop, label)

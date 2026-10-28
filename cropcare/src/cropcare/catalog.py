"""Stable crop-condition identifiers shared by data, model, and application."""

CROPS = {
    "tomato": {"folder": "Tomato", "en": "Tomato", "hi": "टमाटर"},
    "potato": {"folder": "Potato", "en": "Potato", "hi": "आलू"},
    "maize": {"folder": "Corn_(maize)", "en": "Maize", "hi": "मक्का"},
    "pepper": {"folder": "Pepper,_bell", "en": "Bell pepper", "hi": "शिमला मिर्च"},
}

CONDITIONS = {
    "Bacterial_spot": ("Bacterial spot", "जीवाणु धब्बा", "bacterial"),
    "Early_blight": ("Early blight", "अगेती झुलसा", "fungal"),
    "Late_blight": ("Late blight", "पछेती झुलसा", "blight"),
    "Leaf_Mold": ("Leaf mold", "पत्ती फफूंद", "fungal"),
    "Septoria_leaf_spot": ("Septoria leaf spot", "सेप्टोरिया पत्ती धब्बा", "fungal"),
    "Spider_mites Two-spotted_spider_mite": (
        "Spider mite damage",
        "मकड़ी घुन का नुकसान",
        "mite",
    ),
    "Target_Spot": ("Target spot", "टारगेट स्पॉट", "fungal"),
    "Tomato_Yellow_Leaf_Curl_Virus": (
        "Yellow leaf curl virus",
        "पीली पत्ती मरोड़ वायरस",
        "virus",
    ),
    "Tomato_mosaic_virus": ("Tomato mosaic virus", "टमाटर मोज़ेक वायरस", "virus"),
    "healthy": ("No supported disease visible", "समर्थित रोग के लक्षण नहीं दिखे", "healthy"),
    "Cercospora_leaf_spot Gray_leaf_spot": (
        "Gray leaf spot",
        "धूसर पत्ती धब्बा",
        "fungal",
    ),
    "Common_rust_": ("Common rust", "रतुआ", "fungal"),
    "Northern_Leaf_Blight": ("Northern leaf blight", "उत्तरी पत्ती झुलसा", "fungal"),
}


def catalog():
    result = {}
    for crop, info in CROPS.items():
        keys = {
            "tomato": list(CONDITIONS)[:10],
            "potato": ["Early_blight", "Late_blight", "healthy"],
            "maize": [
                "Cercospora_leaf_spot Gray_leaf_spot",
                "Common_rust_",
                "Northern_Leaf_Blight",
                "healthy",
            ],
            "pepper": ["Bacterial_spot", "healthy"],
        }[crop]
        for key in keys:
            label = info["folder"] + "___" + key
            en, hi, family = CONDITIONS[key]
            result[label] = {
                "id": label,
                "crop": crop,
                "en": en,
                "hi": hi,
                "family": family,
            }
    return result


CATALOG = catalog()

# Exact mappings only. Broad 'Tomato leaf' and 'Corn leaf blight' are ambiguous.
PLANTDOC_LABELS = {
    "Tomato Early blight leaf": "Tomato___Early_blight",
    "Tomato Septoria leaf spot": "Tomato___Septoria_leaf_spot",
    "Tomato leaf bacterial spot": "Tomato___Bacterial_spot",
    "Tomato leaf late blight": "Tomato___Late_blight",
    "Tomato leaf mosaic virus": "Tomato___Tomato_mosaic_virus",
    "Tomato leaf yellow virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato mold leaf": "Tomato___Leaf_Mold",
    "Tomato two spotted spider mites leaf": "Tomato___Spider_mites Two-spotted_spider_mite",
    "Potato leaf early blight": "Potato___Early_blight",
    "Potato leaf late blight": "Potato___Late_blight",
    "Corn rust leaf": "Corn_(maize)___Common_rust_",
    "Corn Gray leaf spot": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Bell_pepper leaf spot": "Pepper,_bell___Bacterial_spot",
}

# Disease aliases only. Healthy plants and unsupported conditions are not inferred.
PLANTWILD_LABELS = {
    "tomato early blight": "Tomato___Early_blight",
    "tomato late blight": "Tomato___Late_blight",
    "tomato leaf mold": "Tomato___Leaf_Mold",
    "tomato septoria leaf spot": "Tomato___Septoria_leaf_spot",
    "tomato bacterial leaf spot": "Tomato___Bacterial_spot",
    "tomato yellow leaf curl virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "tomato mosaic virus": "Tomato___Tomato_mosaic_virus",
    "potato early blight": "Potato___Early_blight",
    "potato late blight": "Potato___Late_blight",
    "corn rust": "Corn_(maize)___Common_rust_",
    "corn gray leaf spot": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "corn northern leaf blight": "Corn_(maize)___Northern_Leaf_Blight",
    "bell pepper bacterial spot": "Pepper,_bell___Bacterial_spot",
}

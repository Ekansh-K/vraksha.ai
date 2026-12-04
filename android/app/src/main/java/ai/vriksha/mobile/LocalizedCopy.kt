package ai.vriksha.mobile

import android.content.res.Resources

// API text is kept for compatibility with older photo-check servers.
private val responseMessages = mapOf(
    "Leaf detection is unavailable. Take a close-up or try again." to R.string.leaf_detection_unavailable,
    "Move closer and photograph one leaf." to R.string.move_closer_one_leaf,
    "Try the photo check again." to R.string.try_photo_again,
    "Move closer and keep the marks on the leaf in focus." to R.string.move_closer_focus,
    "Move closer so the leaf and its marks fill more of the photo." to R.string.move_closer_fill,
    "Take another photo in even light with the marks in focus." to R.string.even_light_retake,
    "The leaf looks blurry. Move closer and keep the marks in focus." to R.string.blurry_retake,
    "Confirm the crop you chose for this photo." to R.string.confirm_crop,
    "Disease suggestions are off for this crop." to R.string.disease_off_crop,
    "The photo passed the quality check. A reliable condition suggestion is unavailable." to R.string.quality_uncertain,
    "Disease suggestions are off in this pilot." to R.string.disease_off_pilot,
    "Try the research photo check again." to R.string.retry_research,
    "The photo passed the quality checks. Classification is unavailable for this crop." to R.string.quality_classification_unavailable,
    "Choose the crop before checking the photo." to R.string.choose_crop_before_check,
    "Tap the tomato leaf you want to check." to R.string.select_tomato_leaf,
    "Check that the research models are loaded, then retry." to R.string.model_unavailable,
    "The research model could not check this photo. Try again." to R.string.model_check_failed,
    "The checked leaf shows no visible symptoms of the supported conditions." to R.string.qualified_healthy,
    "The checked leaf shows signs consistent with this condition." to R.string.qualified_condition,
    "The photo passed the quality checks." to R.string.photo_passed,
    "The zoomed leaf passed the quality checks." to R.string.photo_passed,
    "This photo could not support a reliable condition suggestion." to R.string.quality_uncertain,
)

private val conditionNames = mapOf(
    "Bacterial_spot" to R.string.bacterial_spot,
    "Early_blight" to R.string.early_blight,
    "Late_blight" to R.string.late_blight,
    "Leaf_Mold" to R.string.leaf_mold,
    "Septoria_leaf_spot" to R.string.septoria,
    "Spider_mites Two-spotted_spider_mite" to R.string.spider_mite,
    "Target_Spot" to R.string.target_spot,
    "Tomato_Yellow_Leaf_Curl_Virus" to R.string.yellow_leaf_curl,
    "Tomato_mosaic_virus" to R.string.tomato_mosaic,
    "Cercospora_leaf_spot Gray_leaf_spot" to R.string.gray_leaf_spot,
    "Common_rust_" to R.string.common_rust,
    "Northern_Leaf_Blight" to R.string.northern_blight,
    "bacterial_leaf_blight" to R.string.bacterial_leaf_blight,
    "brown_spot" to R.string.brown_spot,
    "leaf_blast" to R.string.leaf_blast,
    "bacterial_spot" to R.string.bacterial_spot,
    "frogeye_leaf_spot" to R.string.frogeye_leaf_spot,
    "powdery_mildew" to R.string.powdery_mildew,
    "cassava_bacterial_blight" to R.string.cassava_bacterial_blight,
    "cassava_mosaic_disease" to R.string.cassava_mosaic_disease,
    "healthy" to R.string.healthy,
)

private val translatedLanguages = setOf("hi", "te", "ta", "ml")

internal fun isLocalizedCondition(id: String, crop: String): Boolean {
    val prefix = when (crop) {
        "tomato" -> "Tomato"
        "potato" -> "Potato"
        "maize" -> "Corn_(maize)"
        "rice" -> "rice"
        "pepper", "chilli", "cassava" -> crop
        else -> return false
    }
    return id.startsWith("${prefix}___") && id.substringAfter("___") in conditionNames
}

internal fun Resources.localizedCondition(id: String?, fallback: String): String {
    val name = conditionNames[id?.substringAfter("___")]
    if (name != null) return getString(name)
    return if (configuration.locales[0].language in translatedLanguages) getString(R.string.unlisted_condition) else fallback
}

internal fun Resources.localizedDetail(result: CheckResult): String {
    val message = responseMessages[result.detail]
    if (message != null) return getString(message)
    if (configuration.locales[0].language !in translatedLanguages) return result.detail
    return when (result.outcome) {
        CheckOutcome.Retake -> getString(R.string.move_closer_focus)
        CheckOutcome.Unavailable -> getString(R.string.try_photo_again)
        CheckOutcome.PhotoPassed -> getString(R.string.photo_passed)
        else -> ""
    }
}

internal fun Resources.assistantResult(crop: String, result: CheckResult): AssistantResult? {
    val match = result.ranked.firstOrNull()
    val status = when (result.outcome) {
        CheckOutcome.Identified -> "suggested"
        CheckOutcome.Research -> when (match?.isHealthy) {
            true -> "healthy"
            false -> "suggested"
            null -> return null
        }
        CheckOutcome.Uncertain -> "uncertain"
        CheckOutcome.Retake -> "retake"
        CheckOutcome.CropMismatch -> "crop_mismatch"
        CheckOutcome.PhotoPassed -> "photo_passed"
        else -> return null
    }
    val id = match?.id ?: result.conditionId
    val name = match?.name ?: result.condition
    val condition = name?.takeIf { status == "suggested" }?.let { localizedCondition(id, it) }
    val care = conditionCare[id]?.takeIf { condition != null }?.steps?.joinToString(" ") { getString(it) }
    return AssistantResult(crop, status, condition, care)
}

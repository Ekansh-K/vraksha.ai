package ai.vriksha.mobile

import android.content.Context
import android.graphics.Bitmap
import android.graphics.ImageDecoder
import android.net.Uri
import android.os.SystemClock
import android.util.AtomicFile
import android.util.Log
import kotlinx.coroutines.suspendCancellableCoroutine
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URI
import java.security.MessageDigest
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream
import kotlin.concurrent.thread
import kotlin.coroutines.resume
import kotlin.coroutines.resumeWithException
import kotlin.math.roundToInt

internal const val DraftName = "leaf-draft.jpg"
internal const val CloseupName = "leaf-closeup.jpg"

internal fun decodePhoto(source: ImageDecoder.Source, maxSide: Int): Bitmap =
    ImageDecoder.decodeBitmap(source) { decoder, info, _ ->
        val size = info.size
        val scale = minOf(1.0, maxSide.toDouble() / maxOf(size.width, size.height))
        decoder.setTargetSize(
            (size.width * scale).roundToInt().coerceAtLeast(1),
            (size.height * scale).roundToInt().coerceAtLeast(1),
        )
        decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
    }

internal fun storePhoto(context: Context, uri: Uri, destination: File, replacing: File? = null): Bitmap {
    val source = ImageDecoder.createSource(context.contentResolver, uri)
    val image = decodePhoto(source, 2200)
    val jpeg = java.io.ByteArrayOutputStream()
    for (quality in listOf(94, 85, 72)) {
        jpeg.reset()
        if (!image.compress(Bitmap.CompressFormat.JPEG, quality, jpeg)) {
            throw IOException("Could not save the photo")
        }
        if (jpeg.size() <= 3 * 1024 * 1024) break
    }
    if (jpeg.size() > 3 * 1024 * 1024) throw IOException("The photo is too large")
    val draft = AtomicFile(destination)
    val output = draft.startWrite()
    try {
        jpeg.writeTo(output)
        if (replacing?.exists() == true && !replacing.delete()) {
            throw IOException("Could not remove the previous close-up")
        }
        draft.finishWrite(output)
    } catch (error: Exception) {
        draft.failWrite(output)
        throw error
    }
    return image
}

internal enum class CheckOutcome {
    PhotoPassed, Retake, CropMismatch, Uncertain, Identified, Research, Unavailable,
    SelectionRequired, ClassificationUnavailable,
}

internal data class ResearchMatch(val id: String, val name: String) {
    val isHealthy: Boolean get() = id.endsWith("___healthy")
}

internal data class LeafSuggestion(val box: FloatArray, val closeupReason: String?)

internal data class CheckResult(
    val outcome: CheckOutcome,
    val detail: String = "",
    val condition: String? = null,
    val ranked: List<ResearchMatch> = emptyList(),
    val modelVersion: String? = null,
    val leafSuggestions: List<LeafSuggestion>? = null,
    val conditionId: String? = null,
)

private fun JSONObject.nonBlankString(key: String) = (opt(key) as? String)?.trim()?.takeIf(String::isNotEmpty)

internal fun readCheckResult(response: JSONObject, classificationCrop: String?): CheckResult {
    val status = response.nonBlankString("status")
    val mode = response.nonBlankString("check_mode")
    val qualified = mode == "qualified" && response.nonBlankString("policy_version") != null
    val photoOnly = mode == "photo_quality_only" || !response.has("check_mode")
    val condition = response.optJSONObject("condition")
    val name = condition?.nonBlankString("name")
    if (BuildConfig.LEAF_STUDY && classificationCrop == "tomato" && mode == "tomato_research" &&
        status == "uncertain" && response.isNull("condition") && response.isNull("policy_version")) {
        val research = response.optJSONObject("research_prediction")
        val label = research?.nonBlankString("name")
        val id = research?.nonBlankString("id")
        if (label != null && id != null && id.startsWith("Tomato___")) {
            return CheckResult(CheckOutcome.Research, ranked = listOf(ResearchMatch(id, label)))
        }
    }
    val conditionId = condition?.nonBlankString("id")
    if (status == "identified" && classificationCrop != null && qualified && name != null &&
        condition.nonBlankString("crop") == classificationCrop && conditionId != null) {
        return CheckResult(CheckOutcome.Identified, response.nonBlankString("reason").orEmpty(), name, conditionId = conditionId)
    }
    val unavailable = CheckResult(CheckOutcome.Unavailable, "Try the photo check again.")
    if ((!qualified && !photoOnly) || !response.isNull("condition")) return unavailable
    return when (status) {
        "retake" -> CheckResult(CheckOutcome.Retake, response.nonBlankString("reason")
            ?: "Move closer and keep the marks on the leaf in focus.")
        "crop_mismatch" -> CheckResult(CheckOutcome.CropMismatch, "Confirm the crop you chose for this photo.")
        "uncertain" -> when {
            classificationCrop == null -> CheckResult(CheckOutcome.PhotoPassed, "Disease suggestions are off for this crop.")
            qualified -> CheckResult(CheckOutcome.Uncertain, "The photo passed the quality check. A reliable condition suggestion is unavailable.")
            else -> CheckResult(CheckOutcome.PhotoPassed, "Disease suggestions are off in this pilot.")
        }
        else -> unavailable
    }
}

private fun readLeafCheck(response: JSONObject, crop: String, view: String): CheckResult {
    val unavailable = CheckResult(
        CheckOutcome.Unavailable,
        if (BuildConfig.PUBLIC_APP) "Try the photo check again." else "Try the research photo check again.",
    )
    val mode = response.nonBlankString("check_mode")
    val expected = if (BuildConfig.PUBLIC_APP) setOf("suggestions", "photo_quality_only") else setOf("research")
    if (mode !in expected || !response.has("condition") ||
        !response.isNull("condition") || !response.isNull("policy_version") ||
        response.nonBlankString("crop") != crop || response.nonBlankString("photo_view") != view) return unavailable
    val reason = response.nonBlankString("reason") ?: return unavailable
    val status = response.nonBlankString("status")
    if (BuildConfig.PUBLIC_APP) {
        if (response.has("research_predictions")) return unavailable
        if (mode == "suggestions" && response.nonBlankString("suggestion_version") == null) return unavailable
        if (status == "suggested") {
            if (mode != "suggestions") return unavailable
            val match = response.optJSONObject("suggestion") ?: return unavailable
            val id = match.nonBlankString("id") ?: return unavailable
            val name = match.nonBlankString("name") ?: return unavailable
            if (match.nonBlankString("crop") != crop || !isLocalizedCondition(id, crop)) return unavailable
            return CheckResult(CheckOutcome.Research, ranked = listOf(ResearchMatch(id, name)))
        }
        if (response.has("suggestion")) return unavailable
    }
    val ranked = if (BuildConfig.PUBLIC_APP) JSONArray()
        else response.optJSONArray("research_predictions") ?: return unavailable
    return when (status) {
        "ranked" -> {
            if (BuildConfig.PUBLIC_APP) return unavailable
            val version = response.nonBlankString("model_version") ?: return unavailable
            if (ranked.length() !in 1..3) return unavailable
            val ids = mutableSetOf<String>()
            val matches = (0 until ranked.length()).map { index ->
                val entry = ranked.optJSONObject(index) ?: return unavailable
                val id = entry.nonBlankString("id") ?: return unavailable
                if (entry.nonBlankString("crop") != crop || !ids.add(id)) return unavailable
                val name = entry.nonBlankString("name") ?: return unavailable
                ResearchMatch(id, name)
            }
            CheckResult(CheckOutcome.Research, ranked = matches, modelVersion = version)
        }
        else -> if (ranked.length() == 0) when (status) {
            "photo_passed" -> if (mode == "photo_quality_only") CheckResult(CheckOutcome.PhotoPassed) else unavailable
            "selection_required" -> CheckResult(
                CheckOutcome.SelectionRequired, reason,
                leafSuggestions = response.optJSONArray("leaf_suggestions")?.let(::readLeafSuggestions),
            )
            "unsupported" -> CheckResult(CheckOutcome.ClassificationUnavailable, reason)
            "uncertain" -> if (mode == "suggestions") CheckResult(CheckOutcome.Uncertain) else unavailable
            "retake" -> CheckResult(CheckOutcome.Retake, reason)
            "unavailable" -> CheckResult(CheckOutcome.Unavailable, reason)
            "crop_required" -> CheckResult(CheckOutcome.CropMismatch, reason)
            else -> unavailable
        } else unavailable
    }
}

internal fun exportStudyPhoto(context: Context, destination: Uri, photo: File, closeup: File, crop: String, box: FloatArray?) {
    val bytes = photo.readBytes()
    fun digest(data: ByteArray) = MessageDigest.getInstance("SHA-256").digest(data).joinToString("") { "%02x".format(it) }
    val record = JSONObject()
        .put("original", "original.jpg")
        .put("original_sha256", digest(bytes))
        .put("crop_hint", crop.ifEmpty { null } ?: JSONObject.NULL)
        .put("tap_box", box?.let { JSONArray(it.map(Float::toDouble)) } ?: JSONObject.NULL)
    val photos = mutableListOf("original.jpg" to bytes)
    if (closeup.isFile) {
        val details = closeup.readBytes()
        record.put("closeup", "closeup.jpg").put("closeup_sha256", digest(details))
        photos.add("closeup.jpg" to details)
    }
    val output = context.contentResolver.openOutputStream(destination) ?: throw IOException("Cannot open destination")
    ZipOutputStream(output).use { zip ->
        for ((name, contents) in photos + ("selection.json" to record.toString().toByteArray())) {
            zip.putNextEntry(ZipEntry(name))
            zip.write(contents)
            zip.closeEntry()
        }
    }
}

internal class PhotoRejected : IOException()
internal class PhotoRouteUnavailable : IOException()
internal class PilotAccessRejected : IOException()
internal class PhotoCheckBusy : IOException()

internal suspend fun findTomatoLeaves(photo: File): List<FloatArray> {
    check(BuildConfig.LEAF_STUDY)
    val reply = uploadPhoto("/v1/leaf-proposals", photo, "tomato", null, "") {}
    return readLeafSuggestions(reply.getJSONArray("suggestions")).map { it.box }
}

private fun readLeafSuggestions(proposals: JSONArray): List<LeafSuggestion> {
    return (0 until minOf(4, proposals.length())).map { index ->
        val proposal = proposals.getJSONObject(index)
        val coords = proposal.getJSONArray("box")
        require(coords.length() == 4)
        val box = FloatArray(4) { coords.getDouble(it).toFloat() }
        require(box.all { it in 0f..1f } && box[0] < box[2] && box[1] < box[3])
        LeafSuggestion(box, proposal.nonBlankString("closeup_reason"))
    }
}

internal suspend fun checkPhoto(photo: File, classificationCrop: String?, box: FloatArray?, accessCode: String, onUploaded: () -> Unit): CheckResult =
    readCheckResult(uploadPhoto("/v1/photo-check", photo, classificationCrop, box, accessCode, onUploaded = onUploaded), classificationCrop)

internal suspend fun preparePublicCrop(crop: String) {
    uploadPhoto("/v1/app/prepare", null, crop, null, "", onUploaded = {})
}

internal suspend fun warmPhotoService() {
    uploadPhoto("/health", null, null, null, "", method = "GET", onUploaded = {})
}

internal suspend fun checkLeafPhoto(
    photo: File, crop: String, box: FloatArray?, closeup: Boolean, accessCode: String, onUploaded: () -> Unit,
    manualFraming: Boolean = false,
): CheckResult {
    check(BuildConfig.RESEARCH_APP || BuildConfig.PUBLIC_APP)
    val view = if (closeup) "closeup" else "original"
    if (BuildConfig.PUBLIC_APP) {
        try {
            val fullPhoto = floatArrayOf(0f, 0f, 1f, 1f)
            val region = box ?: fullPhoto.takeIf { crop == "tomato" && !closeup && !manualFraming }
            val reply = uploadPhoto("/v1/app/classify", photo, crop, region, accessCode, view,
                manualPreview = manualFraming, onUploaded = onUploaded)
            val result = readLeafCheck(reply, crop, view)
            if (manualFraming && result.outcome == CheckOutcome.SelectionRequired && result.leafSuggestions?.size == 1) {
                // An older backend returns coordinates for an unframed tomato.
                return readLeafCheck(uploadPhoto("/v1/app/classify", photo, crop, fullPhoto, accessCode, view,
                    onUploaded = onUploaded), crop, view)
            }
            return result
        } catch (_: PhotoRouteUnavailable) {
            return CheckResult(CheckOutcome.Unavailable)
        }
    }
    return readLeafCheck(uploadPhoto("/v1/research/photo-check", photo, crop, box, accessCode, view, onUploaded = onUploaded), crop, view)
}

internal suspend fun checkZoomedLeaf(photo: File, box: FloatArray, onUploaded: () -> Unit): CheckResult {
    check(BuildConfig.LEAF_STUDY)
    return readCheckResult(uploadPhoto("/v1/zoomed-leaf-check", photo, "tomato", box, "", onUploaded = onUploaded), "tomato")
}

private suspend fun uploadPhoto(
    path: String, photo: File?, classificationCrop: String?, box: FloatArray?, accessCode: String,
    photoView: String? = null, manualPreview: Boolean = false, method: String = "POST", onUploaded: () -> Unit,
): JSONObject =
    suspendCancellableCoroutine { continuation ->
        val address = URI.create(BuildConfig.PHOTO_ENDPOINT.trimEnd('/') + path)
        require(address.scheme == "https" ||
            (BuildConfig.DEBUG && address.scheme == "http" && address.host == "127.0.0.1" && address.port == 8877))
        val connection = address.toURL().openConnection() as HttpURLConnection
        connection.instanceFollowRedirects = false
        connection.connectTimeout = 8000
        connection.readTimeout = if (method == "GET") 20_000 else if (address.scheme == "https" || BuildConfig.RESEARCH_APP) 155_000 else 30_000
        connection.requestMethod = method
        connection.doOutput = method == "POST"
        if (method == "POST") connection.setFixedLengthStreamingMode(photo?.length() ?: 0L)
        if (photo != null) connection.setRequestProperty("Content-Type", "image/jpeg")
        if ((address.scheme == "https" || BuildConfig.RESEARCH_APP) && accessCode.isNotEmpty()) {
            connection.setRequestProperty("Authorization", "Bearer $accessCode")
        }
        classificationCrop?.let { connection.setRequestProperty("X-Crop", it) }
        photoView?.let { connection.setRequestProperty("X-Photo-View", it) }
        if (manualPreview) connection.setRequestProperty("X-Leaf-Framing", "manual")
        box?.let {
            connection.setRequestProperty("X-Leaf-Box", JSONArray(it.map(Float::toDouble)).toString())
        }
        continuation.invokeOnCancellation { connection.disconnect() }
        thread(name = "photo-check") {
            val started = SystemClock.elapsedRealtime()
            try {
                if (method == "POST") connection.outputStream.use { output ->
                    photo?.inputStream()?.use { input -> input.copyTo(output) }
                }
                val sent = SystemClock.elapsedRealtime()
                if (continuation.isActive) onUploaded()
                val status = connection.responseCode
                val response = SystemClock.elapsedRealtime()
                if (BuildConfig.DEBUG) {
                    val requestId = connection.getHeaderField("x-amzn-requestid").orEmpty()
                    Log.d("VrikshaPhotoTiming", "$path crop=$classificationCrop status=$status " +
                        "uploadMs=${sent - started} responseMs=${response - sent} requestId=$requestId")
                }
                when (status) {
                    200 -> Unit
                    401 -> throw PilotAccessRejected()
                    404 -> throw PhotoRouteUnavailable()
                    400, 413, 415 -> throw PhotoRejected()
                    429 -> throw PhotoCheckBusy()
                    else -> throw IOException("Photo check failed")
                }
                val result = connection.inputStream.bufferedReader().use { JSONObject(it.readText()) }
                continuation.resume(result)
            } catch (error: Exception) {
                if (BuildConfig.DEBUG && continuation.isActive) {
                    Log.d("VrikshaPhotoTiming", "$path crop=$classificationCrop error=${error.javaClass.simpleName} " +
                        "elapsedMs=${SystemClock.elapsedRealtime() - started}")
                }
                continuation.resumeWithException(error)
            } finally {
                connection.disconnect()
            }
        }
    }

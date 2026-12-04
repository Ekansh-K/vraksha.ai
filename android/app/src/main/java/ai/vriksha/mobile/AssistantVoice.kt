package ai.vriksha.mobile

import android.content.Context
import android.content.res.Resources
import android.media.AudioAttributes
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.compose.LocalLifecycleOwner
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.withTimeoutOrNull
import java.util.Locale
import java.util.UUID
import kotlin.coroutines.resume

internal val assistantCropIds = setOf("tomato", "potato", "maize", "pepper", "rice", "chilli", "cassava")

internal fun assistantSpeechChunks(text: String): List<String> {
    val chunks = mutableListOf<String>()
    var rest = text.trim()
    while (rest.length > 480) {
        val prefix = rest.take(480)
        val sentence = prefix.indexOfLast { it in ".!?।\n" }
        val word = prefix.lastIndexOf(' ')
        val end = when {
            sentence >= 120 -> sentence + 1
            word > 0 -> word
            else -> 480
        }
        chunks.add(rest.take(end).trim())
        rest = rest.drop(end).trimStart()
    }
    if (rest.isNotEmpty()) chunks.add(rest)
    return chunks
}

internal fun assistantSpokenCrop(question: String): String? {
    val normalized = question.lowercase(Locale.ROOT)
    val aliases = mapOf(
        "tomato" to listOf("tomato", "टमाटर", "టమాట", "தக்காளி", "തക്കാളി"),
        "potato" to listOf("potato", "आलू", "బంగాళాదుంప", "உருளைக்கிழங்கு", "ഉരുളക്കിഴങ്ങ്"),
        "maize" to listOf("maize", "corn", "मक्का", "మొక్కజొన్న", "சோளம்", "ചോളം"),
        "pepper" to listOf("bell pepper", "capsicum", "शिमला मिर्च", "కాప్సికం", "குடைமிளகாய்", "കാപ്സിക്കം"),
        "rice" to listOf("rice", "paddy", "धान", "వరి", "நெல்", "നെല്ല്"),
        "chilli" to listOf("chilli", "chili", "मिर्च", "మిరప", "மிளகாய்", "മുളക്"),
        "cassava" to listOf("cassava", "tapioca", "कसावा", "కర్రపెండలం", "மரவள்ளி", "കപ്പ"),
    )
    // Longer phrases take precedence, so bell pepper is not interpreted as chilli.
    val matches = aliases.mapNotNull { (id, words) ->
        words.filter { word ->
            if (word.all { it.code < 128 }) Regex("(?<![a-z])${Regex.escape(word)}(?:es|s)?(?![a-z])").containsMatchIn(normalized)
            else normalized.contains(word)
        }.maxOfOrNull { it.length }?.let { id to it }
    }
    val ids = matches.map { it.first }.toSet()
    return when {
        ids.size == 1 -> ids.first()
        ids == setOf("pepper", "chilli") -> "pepper"
        else -> null
    }
}

internal fun Resources.voicePageHelp(page: String, crop: String?): String = when (page) {
    "crops" -> getString(R.string.voice_crop_help)
    "framing" -> getString(R.string.voice_frame_help)
    "camera" -> getString(R.string.voice_camera_help)
    "checking" -> getString(R.string.voice_checking_help)
    "photo" -> crop?.let { getString(R.string.voice_upload_help, voiceCropName(it)) }
        ?: getString(R.string.voice_photo_help)
    else -> getString(R.string.voice_home_help)
}

internal fun Resources.voiceCropName(crop: String): String = getString(when (crop) {
    "potato" -> R.string.potato
    "maize" -> R.string.maize
    "pepper" -> R.string.pepper
    "rice" -> R.string.rice
    "chilli" -> R.string.chilli
    "cassava" -> R.string.cassava
    else -> R.string.tomato
})

internal fun Resources.voiceResult(result: AssistantResult): String = when (result.status) {
    "suggested" -> getString(R.string.voice_result_suggested, result.condition.orEmpty(), result.care.orEmpty())
    "healthy" -> getString(R.string.voice_result_healthy)
    "uncertain" -> getString(R.string.voice_result_uncertain)
    "retake" -> getString(R.string.voice_result_retake)
    "crop_mismatch" -> getString(R.string.voice_result_mismatch)
    else -> getString(R.string.voice_photo_help)
}

/** Fixed instructions use an installed phone voice before requesting hosted speech. */
internal class AssistantLocalSpeech(context: Context) {
    private val ready = CompletableDeferred<Boolean>()
    private val engine = TextToSpeech(context.applicationContext) { ready.complete(it == TextToSpeech.SUCCESS) }

    suspend fun speak(speech: AssistantSpeech): Boolean = withTimeoutOrNull(60_000) {
        if (withTimeoutOrNull(2_000) { ready.await() } != true) return@withTimeoutOrNull false
        if (engine.setLanguage(Locale.forLanguageTag(speech.language)) < TextToSpeech.LANG_AVAILABLE) {
            return@withTimeoutOrNull false
        }
        engine.setAudioAttributes(AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_ASSISTANCE_ACCESSIBILITY)
            .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH).build())
        engine.setSpeechRate(.88f)
        suspendCancellableCoroutine { continuation ->
            val id = UUID.randomUUID().toString()
            engine.setOnUtteranceProgressListener(object : UtteranceProgressListener() {
                override fun onStart(utteranceId: String?) {
                    if (BuildConfig.DEBUG) android.util.Log.d("VrikshaSpeech", "Local speech started language=${speech.language}")
                }
                override fun onDone(utteranceId: String?) { if (utteranceId == id && continuation.isActive) continuation.resume(true) }
                @Deprecated("Deprecated by Android")
                override fun onError(utteranceId: String?) { if (utteranceId == id && continuation.isActive) continuation.resume(false) }
            })
            continuation.invokeOnCancellation { engine.stop() }
            if (engine.speak(speech.text, TextToSpeech.QUEUE_FLUSH, null, id) == TextToSpeech.ERROR && continuation.isActive) {
                continuation.resume(false)
            }
        }
    } ?: false

    fun stop() { engine.stop() }
    fun shutdown() { engine.stop(); engine.shutdown() }
}

@Composable
internal fun AssistantSpeechLifecycle(session: AssistantSession) {
    val lifecycle = LocalLifecycleOwner.current.lifecycle
    DisposableEffect(lifecycle, session) {
        val observer = LifecycleEventObserver { _, event ->
            if (event == Lifecycle.Event.ON_STOP) session.stopSpeaking()
        }
        lifecycle.addObserver(observer)
        onDispose { lifecycle.removeObserver(observer); session.stopSpeaking() }
    }
}

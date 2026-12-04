package ai.vriksha.mobile

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.runInterruptible
import org.json.JSONArray
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URI

internal enum class AssistantAction(val wire: String, val label: Int) {
    CropCheck("crop_check", R.string.assistant_open_check),
    ResumeCheck("resume_check", R.string.resume_saved_check),
    ChangeLanguage("change_language", R.string.change_language);
}

internal data class AssistantMessage(
    val fromUser: Boolean,
    val content: String,
    val action: AssistantAction? = null,
    val speechLanguage: String? = null,
    val crop: String? = null,
)

internal data class AssistantResult(
    val crop: String, val status: String, val condition: String?, val care: String?,
) {
    fun toJson() = JSONObject().put("crop", crop).put("status", status)
        .put("condition", condition).put("care", care)
}

internal fun assistantLanguage(locale: String): String = when (locale) {
    "hi", "te", "ta", "ml" -> "$locale-IN"
    else -> "en-IN"
}

internal class AssistantApiError(val code: String) : IOException()

internal object AssistantApi {
    suspend fun chat(
        code: String, message: String, language: String, history: List<AssistantMessage>, result: AssistantResult?,
        page: String = "home", selectedCrop: String? = null,
    ): AssistantMessage {
        val turns = JSONArray()
        history.takeLast(4).forEach { turn ->
            turns.put(JSONObject().put("role", if (turn.fromUser) "user" else "assistant").put("content", turn.content))
        }
        val input = JSONObject().put("language", language).put("question", message)
            .put("history", turns).put("result", result?.toJson())
            .put("page", page).put("crop", selectedCrop)
        val reply = JSONObject(post("chat", code, input.toString().toByteArray(), "application/json").decodeToString())
        val content = reply.opt("reply") as? String ?: throw IOException()
        if (content.isBlank() || content.codePointCount(0, content.length) > 500) throw IOException()
        return AssistantMessage(
            false, content, AssistantAction.entries.firstOrNull { it.wire == reply.optString("action") }, language,
            reply.optString("crop").takeIf { it in assistantCropIds },
        )
    }

    suspend fun transcribe(code: String, language: String, bytes: ByteArray): String {
        val result = post("transcribe", code, bytes, "audio/wav", language)
        val transcript = JSONObject(result.decodeToString()).opt("transcript") as? String ?: throw IOException()
        if (transcript.isBlank() || transcript.codePointCount(0, transcript.length) > 500) throw IOException()
        return transcript
    }

    suspend fun speak(code: String, language: String, text: String): ByteArray {
        val input = JSONObject().put("language", language).put("text", text)
        return post("speak", code, input.toString().toByteArray(), "application/json")
    }

    private suspend fun post(
        route: String, code: String, bytes: ByteArray, contentType: String, languageHeader: String? = null,
    ): ByteArray = runInterruptible(Dispatchers.IO) {
        val maximum = if (route == "speak") 3 * 1024 * 1024 else 16 * 1024
        val connection = URI("${BuildConfig.ASSISTANT_ENDPOINT.trimEnd('/')}/v1/assistant/$route")
            .toURL().openConnection() as HttpURLConnection
        try {
            connection.requestMethod = "POST"
            connection.instanceFollowRedirects = false
            connection.useCaches = false
            connection.connectTimeout = 6_000
            connection.readTimeout = 30_000
            connection.doOutput = true
            connection.setFixedLengthStreamingMode(bytes.size)
            connection.setRequestProperty("Content-Type", contentType)
            connection.setRequestProperty("Authorization", "Bearer $code")
            languageHeader?.let { connection.setRequestProperty("X-Vriksha-Language", it) }
            connection.outputStream.use { it.write(bytes) }
            val status = connection.responseCode
            if (status != 200) {
                val details = connection.errorStream?.use {
                    val buffer = ByteArray(4096)
                    val count = it.read(buffer)
                    if (count < 0) null else buffer.copyOf(count)
                }
                val error = runCatching { JSONObject(details?.decodeToString().orEmpty()).optString("error") }
                    .getOrNull().orEmpty()
                throw AssistantApiError(error.ifEmpty { if (status == 429) "busy" else "unavailable" })
            }
            connection.inputStream.use { input ->
                val output = ByteArrayOutputStream()
                val buffer = ByteArray(8192)
                while (true) {
                    val count = input.read(buffer)
                    if (count < 0) break
                    if (output.size() + count > maximum) throw IOException()
                    output.write(buffer, 0, count)
                }
                output.toByteArray()
            }
        } finally {
            connection.disconnect()
        }
    }
}

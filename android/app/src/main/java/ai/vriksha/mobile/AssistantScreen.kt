package ai.vriksha.mobile

import android.content.Context
import android.content.res.Resources
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.LiveRegionMode
import androidx.compose.ui.semantics.liveRegion
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.input.PasswordVisualTransformation
import androidx.compose.ui.unit.dp
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import androidx.lifecycle.compose.LocalLifecycleOwner
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import java.text.Normalizer
import java.util.Locale

internal class AssistantThread {
    val messages = mutableStateListOf<AssistantMessage>()
    var transcript by mutableStateOf<String?>(null)
}

internal class AssistantSession : ViewModel() {
    var code = ""
    var recordingNoticeAccepted = false
    val photoResultState = mutableStateOf<CheckResult?>(null)
    private var conversationResult: CheckResult? = null
    val homeThread = AssistantThread()
    var resultThread = AssistantThread()
        private set
    val playback = AssistantPlayback()
    private var localSpeech: AssistantLocalSpeech? = null
    private var spokenJob: Job? = null
    var speaking by mutableStateOf(false)
        private set

    fun stopSpeaking() {
        spokenJob?.cancel()
        spokenJob = null
        localSpeech?.stop()
        playback.stop()
        speaking = false
    }

    fun say(context: Context, speech: AssistantSpeech, preferLocal: Boolean = true,
        startDelayMillis: Long = 0, onFailure: () -> Unit = {}) {
        stopSpeaking()
        val local = localSpeech ?: AssistantLocalSpeech(context).also { localSpeech = it }
        spokenJob = viewModelScope.launch {
            try {
                if (startDelayMillis > 0) delay(startDelayMillis)
                speaking = true
                if (preferLocal && local.speak(speech)) return@launch
                if (code.isNotEmpty()) {
                    try {
                        for (part in assistantSpeechChunks(speech.text)) {
                            val clip = AssistantSpeech(part, speech.language)
                            var failed = false
                            playback.play(clip, code) { failed = true }
                            while (playback.active == clip) delay(100)
                            if (failed) throw AssistantApiError("audio_error")
                        }
                        return@launch
                    } catch (cancelled: CancellationException) {
                        throw cancelled
                    } catch (_: Exception) {
                        if (!preferLocal && local.speak(speech)) return@launch
                    }
                }
                onFailure()
            } catch (cancelled: CancellationException) {
                throw cancelled
            } catch (_: Exception) {
                onFailure()
            } finally {
                speaking = false
            }
        }
    }

    fun openResult(result: CheckResult) {
        if (result !== conversationResult) {
            resultThread = AssistantThread()
            conversationResult = result
        }
    }

    fun messageFor(error: Exception, fallback: Int = R.string.assistant_unavailable): Int =
        when {
            error is java.net.UnknownHostException || error is java.net.SocketException -> R.string.service_connection_failed
            else -> when ((error as? AssistantApiError)?.code) {
            "invalid_code" -> R.string.assistant_invalid_code.also { code = "" }
            "expired_code" -> R.string.assistant_expired_code.also { code = "" }
            "pilot_limit" -> R.string.assistant_limit
            "credits_exhausted" -> R.string.assistant_credits
            "assistant_disabled" -> R.string.assistant_paused
            "no_speech" -> R.string.assistant_no_speech
            "transcript_too_long" -> R.string.assistant_shorter_recording
            else -> fallback
        }
        }

    override fun onCleared() {
        stopSpeaking()
        localSpeech?.shutdown()
    }
}

private val spaces = Regex("\\s+")
private val endMarks = setOf('.', '!', '।', '॥', '…')

private fun normalizedCommand(input: String): String =
    Normalizer.normalize(input, Normalizer.Form.NFC).trim().trimEnd { it in endMarks }
        .trim().lowercase(Locale.ROOT).replace(spaces, " ")

internal fun Resources.assistantCommand(input: String): AssistantAction? {
    val normalized = normalizedCommand(input)
    val commands = listOf(
        R.array.assistant_crop_commands to AssistantAction.CropCheck,
        R.array.assistant_resume_commands to AssistantAction.ResumeCheck,
        R.array.assistant_language_commands to AssistantAction.ChangeLanguage,
    )
    return commands.firstOrNull { (resource, _) ->
        getStringArray(resource).any { normalizedCommand(it) == normalized }
    }?.second
}

@Composable
internal fun AssistantAccessDialog(onDismiss: () -> Unit, onCode: (String) -> Unit) {
    var input by remember { mutableStateOf("") }
    val code = input.trim().lowercase(Locale.ROOT)
    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text(stringResource(R.string.assistant_code_title)) },
        text = {
            OutlinedTextField(
                value = input, onValueChange = { input = it.take(72) },
                label = { Text(stringResource(R.string.assistant_code_label)) },
                visualTransformation = PasswordVisualTransformation(),
                keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Password),
                singleLine = true,
            )
        },
        confirmButton = {
            TextButton(enabled = code.matches(Regex("[0-9a-f]{64}")), onClick = { onCode(code) }) {
                Text(stringResource(R.string.assistant_continue))
            }
        },
        dismissButton = { TextButton(onClick = onDismiss) { Text(stringResource(R.string.assistant_cancel)) } },
    )
}

@Composable
internal fun AssistantListen(
    session: AssistantSession, speech: AssistantSpeech, withCode: (() -> Unit) -> Unit, enabled: Boolean = true,
) {
    val scope = rememberCoroutineScope()
    val lifecycle = LocalLifecycleOwner.current.lifecycle
    var job by remember(speech) { mutableStateOf<Job?>(null) }
    var error by remember(speech) { mutableStateOf<Int?>(null) }
    fun stop() {
        job?.cancel()
        if (session.playback.active == speech) session.playback.stop()
    }
    DisposableEffect(lifecycle, speech) {
        val observer = LifecycleEventObserver { _, event -> if (event == Lifecycle.Event.ON_STOP) stop() }
        lifecycle.addObserver(observer)
        onDispose {
            lifecycle.removeObserver(observer)
            stop()
        }
    }
    fun play() {
        session.stopSpeaking()
        error = null
        job = scope.launch {
            try {
                session.playback.play(speech, session.code) { error = R.string.assistant_audio_error }
            } catch (cancelled: CancellationException) {
                throw cancelled
            } catch (failure: Exception) {
                error = session.messageFor(failure, R.string.assistant_audio_error)
            } finally {
                job = null
            }
        }
    }
    val active = session.playback.active == speech
    TextButton(
        enabled = enabled || active, modifier = Modifier.heightIn(min = 48.dp),
        onClick = {
            if (active) stop()
            else if (session.playback.cached(speech) != null) play()
            else withCode(::play)
        },
    ) { Text(stringResource(if (active) R.string.assistant_stop_audio else R.string.assistant_listen)) }
    error?.let { Text(stringResource(it), Modifier.semantics { liveRegion = LiveRegionMode.Polite }) }
}

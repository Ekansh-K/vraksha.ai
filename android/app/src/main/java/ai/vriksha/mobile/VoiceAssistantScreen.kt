package ai.vriksha.mobile

import android.Manifest
import android.content.pm.PackageManager
import android.os.SystemClock
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.LiveRegionMode
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.liveRegion
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.core.content.ContextCompat
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.compose.LocalLifecycleOwner
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch

@Composable
internal fun AssistantScreen(
    session: AssistantSession,
    thread: AssistantThread,
    result: AssistantResult?,
    withCode: (() -> Unit) -> Unit,
    onBack: () -> Unit,
    onNavigate: (AssistantAction, String?) -> Boolean,
    page: String = "home",
    selectedCrop: String? = null,
    homeMic: Boolean = false,
) {
    val context = LocalContext.current
    val resources = context.resources
    val language = assistantLanguage(LocalConfiguration.current.locales[0].language)
    val scope = rememberCoroutineScope()
    val lifecycle = LocalLifecycleOwner.current.lifecycle
    var work by remember { mutableStateOf<Job?>(null) }
    var error by remember { mutableStateOf<Int?>(null) }
    var recording by remember { mutableStateOf<AssistantRecording?>(null) }
    var elapsed by remember { mutableIntStateOf(0) }
    var navigating by remember { mutableStateOf(false) }
    var caption by remember { mutableStateOf("") }

    fun speak(text: String, fixed: Boolean = true) {
        caption = text
        session.say(context, AssistantSpeech(text, language), fixed) { error = R.string.voice_audio_failed }
    }

    fun fail(failure: Exception) {
        error = session.messageFor(failure)
        speak(resources.getString(error!!))
    }

    fun navigate(action: AssistantAction, crop: String? = null) {
        navigating = true
        val instruction = when (action) {
            AssistantAction.CropCheck -> resources.voicePageHelp(if (crop == null) "crops" else "photo", crop)
            AssistantAction.ResumeCheck -> resources.getString(R.string.voice_resume_help)
            AssistantAction.ChangeLanguage -> resources.getString(R.string.voice_language_help)
        }
        if (onNavigate(action, crop)) {
            session.say(context, AssistantSpeech(instruction, language), startDelayMillis = 750)
        } else {
            navigating = false
            speak(resources.getString(R.string.assistant_no_draft))
        }
    }

    suspend fun answer(question: String) {
        val command = resources.assistantCommand(question)
        if (command != null) {
            navigate(command, if (command == AssistantAction.CropCheck) assistantSpokenCrop(question) else null)
            return
        }
        val pageHelp = resources.getStringArray(R.array.voice_help_commands)
            .any { it.equals(question.trim().trimEnd('.', '?', '!', '।'), ignoreCase = true) }
        if (pageHelp) {
            speak(result?.let(resources::voiceResult) ?: resources.voicePageHelp(page, selectedCrop))
            return
        }
        val reply = AssistantApi.chat(session.code, question, language, thread.messages.toList(), result, page, selectedCrop)
        thread.messages.add(AssistantMessage(true, question))
        thread.messages.add(reply)
        while (thread.messages.size > 4) thread.messages.removeAt(0)
        if (reply.action != null) {
            navigate(reply.action, if (reply.action == AssistantAction.CropCheck) {
                reply.crop ?: assistantSpokenCrop(question)
            } else null)
        } else {
            speak(reply.content, fixed = false)
        }
    }

    fun startRecording() {
        if (work != null) return
        error = null
        session.stopSpeaking()
        val audio = try { AssistantRecording() } catch (_: Exception) {
            speak(resources.getString(R.string.assistant_mic_unavailable))
            return
        }
        recording = audio
        elapsed = 0
        caption = resources.getString(R.string.voice_listening)
        work = scope.launch(start = CoroutineStart.UNDISPATCHED) {
            try {
                val wav = audio.finish()
                recording = null
                val transcript = AssistantApi.transcribe(session.code, language, wav).trim()
                thread.transcript = transcript
                answer(transcript)
            } catch (cancelled: CancellationException) {
                throw cancelled
            } catch (failure: Exception) {
                fail(failure)
            } finally {
                recording = null
                work = null
            }
        }
    }

    val microphone = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        if (granted) startRecording() else speak(resources.getString(R.string.assistant_mic_denied))
    }
    fun requestRecording() {
        withCode {
            if (ContextCompat.checkSelfPermission(context, Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED) {
                startRecording()
            } else microphone.launch(Manifest.permission.RECORD_AUDIO)
        }
    }

    LaunchedEffect(Unit) {
        if (page == "result" && result != null) {
            val guidance = result.care?.takeIf { it.isNotBlank() }?.let {
                resources.getString(R.string.voice_care_intro, result.condition.orEmpty()) + " " + it
            } ?: resources.voiceResult(result)
            speak(guidance + " " + resources.getString(R.string.voice_result_followup))
        } else requestRecording()
    }
    LaunchedEffect(recording) {
        val audio = recording ?: return@LaunchedEffect
        val started = SystemClock.elapsedRealtime()
        while (elapsed < AssistantRecordingSeconds) {
            delay(250)
            elapsed = ((SystemClock.elapsedRealtime() - started) / 1000).toInt().coerceAtMost(AssistantRecordingSeconds)
        }
        audio.stop()
    }
    BackHandler(onBack = onBack)
    DisposableEffect(lifecycle) {
        val observer = LifecycleEventObserver { _, event ->
            if (event == Lifecycle.Event.ON_STOP) {
                work?.cancel()
                recording?.stop()
                session.stopSpeaking()
            }
        }
        lifecycle.addObserver(observer)
        onDispose {
            lifecycle.removeObserver(observer)
            work?.cancel()
            recording?.stop()
            if (!navigating) session.stopSpeaking()
        }
    }

    val processing = work != null && recording == null
    Box(Modifier.fillMaxSize().navigationBarsPadding(), contentAlignment = Alignment.Center) {
        Column(
            Modifier.widthIn(max = 450.dp).fillMaxSize().padding(start = 28.dp, end = 28.dp, top = 24.dp, bottom = 132.dp)
                .verticalScroll(rememberScrollState()),
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.spacedBy(22.dp, Alignment.CenterVertically),
        ) {
            Text(stringResource(if (processing) R.string.voice_please_wait else if (recording != null) R.string.voice_listening
                else if (page == "result" && session.speaking) R.string.care_heading else R.string.voice_title),
                style = MaterialTheme.typography.headlineMedium, textAlign = TextAlign.Center)
            if (!processing && page != "result") Text(caption, style = MaterialTheme.typography.titleLarge, textAlign = TextAlign.Center,
                modifier = Modifier.semantics { liveRegion = LiveRegionMode.Polite })
            if (recording != null) Text(resources.getString(R.string.assistant_recording_time, elapsed, AssistantRecordingSeconds))
            if (!processing) error?.let { Text(stringResource(it), textAlign = TextAlign.Center) }
        }
        val diameter = if (homeMic) 74.dp else 56.dp
        val micLabel = stringResource(if (recording == null) R.string.assistant_record else R.string.assistant_stop_recording)
        if (!processing) IconButton(
            enabled = work == null || recording != null,
            modifier = Modifier.align(Alignment.BottomCenter).padding(bottom = 72.dp - diameter / 2)
                .size(diameter).background(Color(0xfff1eddd), CircleShape)
                .semantics { contentDescription = micLabel },
            onClick = {
                if (recording != null) {
                    recording?.stop()
                } else {
                    requestRecording()
                }
            },
        ) { VoiceMicrophone(Modifier.size(if (homeMic) 32.dp else 27.dp), recording != null) }
        if (homeMic && !processing) Text(stringResource(R.string.voice_tap), Modifier.align(Alignment.BottomCenter).padding(bottom = 8.dp),
            style = MaterialTheme.typography.bodyMedium, maxLines = 1, overflow = TextOverflow.Ellipsis)
    }

}

@Composable
internal fun VoiceMicrophone(modifier: Modifier, recording: Boolean = false) {
    Canvas(modifier) {
        val ink = Color(0xff244331)
        if (recording) {
            drawRoundRect(ink, Offset(size.width * .2f, size.height * .2f), Size(size.width * .6f, size.height * .6f), CornerRadius(3.dp.toPx()))
        } else {
            val stroke = Stroke(2.dp.toPx())
            drawRoundRect(ink, Offset(size.width * .35f, size.height * .06f), Size(size.width * .30f, size.height * .53f),
                CornerRadius(size.width * .15f), style = stroke)
            drawArc(ink, 0f, 180f, false, Offset(size.width * .18f, size.height * .27f),
                Size(size.width * .64f, size.height * .51f), style = stroke)
            drawLine(ink, Offset(size.width * .5f, size.height * .78f), Offset(size.width * .5f, size.height * .96f), stroke.width)
            drawLine(ink, Offset(size.width * .32f, size.height * .96f), Offset(size.width * .68f, size.height * .96f), stroke.width)
        }
    }
}

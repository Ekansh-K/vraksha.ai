package ai.vriksha.mobile

import android.annotation.SuppressLint
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaDataSource
import android.media.MediaPlayer
import android.media.MediaRecorder
import android.util.LruCache
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.IOException
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.atomic.AtomicBoolean

internal const val AssistantRecordingSeconds = 20

internal class AssistantRecording @SuppressLint("MissingPermission") constructor() {
    private val rate = 16_000
    private val maximum = rate * 2 * AssistantRecordingSeconds
    private val stopped = AtomicBoolean(false)
    private val recorder: AudioRecord

    init {
        val buffer = AudioRecord.getMinBufferSize(rate, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT)
        if (buffer <= 0) throw IOException()
        recorder = AudioRecord(
            MediaRecorder.AudioSource.MIC, rate, AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT, maxOf(buffer, 4096),
        )
        try {
            check(recorder.state == AudioRecord.STATE_INITIALIZED)
            recorder.startRecording()
            check(recorder.recordingState == AudioRecord.RECORDSTATE_RECORDING)
        } catch (error: Exception) {
            recorder.release()
            throw error
        }
    }

    suspend fun finish(): ByteArray {
        try {
            return withContext(Dispatchers.IO) {
                val wav = ByteBuffer.allocate(44 + maximum).order(ByteOrder.LITTLE_ENDIAN)
                wav.position(44)
                val samples = ShortArray(2048)
                while (!stopped.get() && wav.remaining() >= 2) {
                    val count = recorder.read(samples, 0, minOf(samples.size, wav.remaining() / 2))
                    if (count <= 0) {
                        if (stopped.get()) break
                        throw IOException()
                    }
                    for (index in 0 until count) wav.putShort(samples[index])
                }
                val end = wav.position()
                if (end == 44) throw AssistantApiError("no_speech")
                wav.rewind()
                wav.put("RIFF".encodeToByteArray()).putInt(end - 8).put("WAVEfmt ".encodeToByteArray())
                wav.putInt(16).putShort(1).putShort(1).putInt(rate).putInt(rate * 2).putShort(2).putShort(16)
                wav.put("data".encodeToByteArray()).putInt(end - 44)
                wav.array().copyOf(end)
            }
        } finally {
            stop()
            synchronized(recorder) { recorder.release() }
        }
    }

    fun stop() {
        synchronized(recorder) {
            if (stopped.compareAndSet(false, true)) runCatching { recorder.stop() }
        }
    }
}

internal data class AssistantSpeech(val text: String, val language: String)

internal class AssistantPlayback {
    private val cache = object : LruCache<AssistantSpeech, ByteArray>(6 * 1024 * 1024) {
        override fun sizeOf(key: AssistantSpeech, value: ByteArray) = value.size
    }
    var active by mutableStateOf<AssistantSpeech?>(null)
        private set
    private var player: MediaPlayer? = null

    fun cached(speech: AssistantSpeech): ByteArray? = cache.get(speech)

    suspend fun play(speech: AssistantSpeech, code: String, onFailure: () -> Unit) {
        stop()
        active = speech
        try {
            val audio = cached(speech) ?: AssistantApi.speak(code, speech.language, speech.text).also {
                cache.put(speech, it)
            }
            if (active != speech) return
            val media = MediaPlayer()
            player = media
            media.setAudioAttributes(
                AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_MEDIA)
                    .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH).build(),
            )
            media.setDataSource(object : MediaDataSource() {
                override fun getSize() = audio.size.toLong()
                override fun readAt(position: Long, buffer: ByteArray, offset: Int, size: Int): Int {
                    if (size == 0) return 0
                    if (position >= audio.size) return -1
                    val start = position.toInt()
                    val count = minOf(size, audio.size - start)
                    audio.copyInto(buffer, offset, start, start + count)
                    return count
                }
                override fun close() = Unit
            })
            media.setOnPreparedListener { if (player === it) it.start() }
            media.setOnCompletionListener { if (player === it) stop() }
            media.setOnErrorListener { failed, _, _ ->
                if (player === failed) {
                    stop()
                    onFailure()
                }
                true
            }
            media.prepareAsync()
        } catch (error: Exception) {
            if (active == speech) stop()
            throw error
        }
    }

    fun stop() {
        player?.release()
        player = null
        active = null
    }
}

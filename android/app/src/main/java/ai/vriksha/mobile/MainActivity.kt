package ai.vriksha.mobile

import android.Manifest
import android.content.Context
import android.content.Intent
import android.provider.Settings
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.ImageDecoder
import android.graphics.Paint
import android.net.Uri
import android.os.Build
import android.os.Bundle
import androidx.activity.SystemBarStyle
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.appcompat.app.AppCompatDelegate
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageCapture
import androidx.camera.core.ImageCaptureException
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.FastOutSlowInEasing
import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.tween
import androidx.compose.animation.core.updateTransition
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.gestures.detectDragGestures
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material.icons.automirrored.filled.ArrowForward
import androidx.compose.material.icons.filled.KeyboardArrowDown
import androidx.compose.material.icons.filled.Menu
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.rotate
import androidx.compose.ui.zIndex
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ColorFilter
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.CompositingStrategy
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.graphics.nativeCanvas
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.input.pointer.PointerEventPass
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalUriHandler
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.onClick
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.selected
import androidx.compose.ui.semantics.paneTitle
import androidx.compose.ui.semantics.stateDescription
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.input.PasswordVisualTransformation
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.core.os.LocaleListCompat
import androidx.lifecycle.Observer
import androidx.lifecycle.lifecycleScope
import androidx.lifecycle.ViewModelProvider
import androidx.lifecycle.compose.LocalLifecycleOwner
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull
import java.io.File

private val Spruce = Color(0xff183528)
private val Sprout = Color(0xffddecad)
private val Chalk = Color(0xfff8f4e6)
private val Sage = Color(0xffe1e8d5)
private val Forest = Color(0xff344b3a)
private val Outline = Color(0xff627660)
private val Cream = Color(0xfff1eddd)
private val OnCream = Color(0xff23392a)
private val PanelShape = RoundedCornerShape(24.dp)
private data class CropCard(val name: Int, val image: Int, val photoOnly: Boolean = false)

private val crops = linkedMapOf(
    "tomato" to CropCard(R.string.tomato, R.drawable.crop_tomato),
    "potato" to CropCard(R.string.potato, R.drawable.crop_potato),
    "maize" to CropCard(R.string.maize, R.drawable.crop_maize),
    "pepper" to CropCard(R.string.pepper, R.drawable.crop_pepper),
    "rice" to CropCard(R.string.rice, R.drawable.crop_rice, photoOnly = true),
    "chilli" to CropCard(R.string.chilli, R.drawable.crop_chilli, photoOnly = true),
    "cassava" to CropCard(R.string.cassava, R.drawable.crop_cassava, photoOnly = true),
)
private val pilotCodeFormat = Regex("[0-9a-f]{64}")

private data class AppLanguage(val code: String, val name: String, val glyph: String, val accent: Color)

private val appLanguages = listOf(
    AppLanguage("en", "English", "A", Sprout),
    AppLanguage("hi", "हिन्दी", "अ", Color(0xffe2bb76)),
    AppLanguage("te", "తెలుగు", "అ", Color(0xff8eccac)),
    AppLanguage("ta", "தமிழ்", "அ", Color(0xffb7afe0)),
    AppLanguage("ml", "മലയാളം", "അ", Color(0xffd1c985)),
)

@OptIn(ExperimentalMaterial3Api::class)
class MainActivity : AppCompatActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        if (savedInstanceState == null && BuildConfig.PUBLIC_APP) lifecycleScope.launch {
            try {
                warmPhotoService()
            } catch (cancelled: CancellationException) {
                throw cancelled
            } catch (_: Exception) {
                // Warmup is optional. A photo request reports any connection failure.
            }
        }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            splashScreen.setOnExitAnimationListener { it.remove() }
        }
        val transparent = SystemBarStyle.dark(android.graphics.Color.TRANSPARENT)
        enableEdgeToEdge(statusBarStyle = transparent, navigationBarStyle = transparent)
        val settings = getSharedPreferences("app-settings", MODE_PRIVATE)
        val assistant = if (BuildConfig.ASSISTANT_ENDPOINT.isNotEmpty()) {
            ViewModelProvider(this)[AssistantSession::class.java].also {
                it.code = settings.getString("assistant-code", "").orEmpty()
            }
        } else null
        setContent {
            var intro by rememberSaveable { mutableStateOf(savedInstanceState == null) }
            val launch = remember { Animatable(if (intro) 0f else 1f) }
            val pageReveal = remember { Animatable(if (intro) 0f else 1f) }
            LaunchedEffect(intro) {
                if (intro) {
                    launch.animateTo(1f, tween(6_800, easing = LinearEasing))
                    intro = false
                } else {
                    pageReveal.animateTo(1f, tween(620, easing = FastOutSlowInEasing))
                }
            }
            val savedLocales = AppCompatDelegate.getApplicationLocales()
            val hasLanguage = settings.getBoolean("language-chosen", false) || !savedLocales.isEmpty
            var choosingLanguage by rememberSaveable { mutableStateOf(true) }
            var pendingLanguage by rememberSaveable { mutableStateOf<String?>(null) }
            val displayedLanguage = LocalConfiguration.current.locales[0].language
            LaunchedEffect(pendingLanguage, displayedLanguage) {
                // A locale change can recreate the activity. Open home once its resources are ready.
                if (pendingLanguage == displayedLanguage) {
                    choosingLanguage = false
                    pendingLanguage = null
                }
            }
            val closeLanguagePage = { choosingLanguage = false }
            val transition = updateTransition(choosingLanguage, label = "Language screen")
            val homeProgress = transition.animateFloat(
                transitionSpec = { tween(650, easing = LinearEasing) },
                label = "Home progress",
            ) { picker -> if (picker) 0f else 1f }
            val showPicker = transition.currentState || transition.targetState
            val showHome = !transition.currentState || !transition.targetState
            MaterialTheme(
                colorScheme = darkColorScheme(
                    primary = Cream, onPrimary = OnCream, secondary = Sprout, background = Spruce, onBackground = Chalk,
                    surface = Spruce, onSurface = Chalk, surfaceVariant = Forest, onSurfaceVariant = Sage,
                    surfaceContainer = Forest, outline = Outline,
                ),
                typography = vrikshaTypography(),
            ) {
                assistant?.let { AssistantSpeechLifecycle(it) }
                Surface(Modifier.fillMaxSize()) {
                    Box(Modifier.fillMaxSize()) {
                        FrostedLeafBackground()
                        Box(
                            Modifier.fillMaxSize().graphicsLayer { alpha = pageReveal.value }
                                .then(if (intro || pageReveal.value < 1f) Modifier.clearAndSetSemantics {} else Modifier),
                        ) {
                        if (showHome) {
                            LeafLens(homeProgress, homeEnabled = !showPicker && !intro && pageReveal.value == 1f, assistant = assistant,
                                onLanguage = { choosingLanguage = true })
                        }
                        if (showPicker) {
                            LanguagePicker(
                                selected = pendingLanguage ?: savedLocales.get(0)?.language,
                                onBack = null,
                                enabled = !showHome && !intro && pageReveal.value == 1f && pendingLanguage == null,
                                showBrand = !showHome,
                                launch = launch.asState().takeIf { intro },
                                homeProgress = homeProgress,
                            ) { language ->
                                settings.edit().putBoolean("language-chosen", true).apply()
                                pendingLanguage = language
                                AppCompatDelegate.setApplicationLocales(LocaleListCompat.forLanguageTags(language))
                            }
                        }

                        }
                        if (intro || pageReveal.value < 1f) {
                            Box(
                                Modifier.fillMaxSize().safeDrawingPadding(),
                                contentAlignment = Alignment.TopCenter,
                            ) {
                                Box(Modifier.widthIn(max = 520.dp).fillMaxSize()) { StartupLogo(launch.asState()) }
                            }
                        }
                    }
                }
            }
        }
    }
}

@OptIn(ExperimentalLayoutApi::class, ExperimentalMaterial3Api::class)
@Composable
private fun LeafLens(homeProgress: State<Float>, homeEnabled: Boolean, assistant: AssistantSession?, onLanguage: () -> Unit) {
    val context = LocalContext.current
    val text = context.resources
    val scope = rememberCoroutineScope()
    val draft = remember { File(context.filesDir, DraftName) }
    val closeupFile = remember { File(context.filesDir, CloseupName) }
    val preferences = remember { context.getSharedPreferences("leaf-draft", Context.MODE_PRIVATE) }
    val photoCheckAvailable = BuildConfig.PHOTO_ENDPOINT.isNotEmpty()
    val usesLeafCheck = BuildConfig.RESEARCH_APP || BuildConfig.PUBLIC_APP
    val needsAccessCode = !BuildConfig.PUBLIC_APP &&
        (BuildConfig.RESEARCH_APP || BuildConfig.PHOTO_ENDPOINT.startsWith("https://"))
    var pilotCode by remember { mutableStateOf("") }
    var requestingCode by remember { mutableStateOf(false) }
    var savedCrop by remember {
        mutableStateOf(preferences.getString("crop", "").orEmpty().takeIf { draft.isFile && it in crops })
    }
    var showHome by rememberSaveable { mutableStateOf(true) }
    var pageBack by remember { mutableStateOf(false) }
    var activeDraft by rememberSaveable { mutableStateOf(false) }
    var crop by rememberSaveable { mutableStateOf("") }
    var choosingCrop by rememberSaveable { mutableStateOf(crop.isEmpty()) }
    var selection by rememberSaveable { mutableStateOf<FloatArray?>(null) }
    var camera by rememberSaveable { mutableStateOf(false) }
    var takingCloseup by rememberSaveable { mutableStateOf(false) }
    var showCloseup by rememberSaveable { mutableStateOf(false) }
    var showZoom by rememberSaveable { mutableStateOf(BuildConfig.LEAF_STUDY && selection != null) }
    var pickingCloseup by rememberSaveable { mutableStateOf(false) }
    var photo by remember { mutableStateOf<Bitmap?>(null) }
    var researchSuggestions by remember(photo, crop) { mutableStateOf<List<LeafSuggestion>?>(null) }
    var leafSearchStarted by remember(photo, crop) { mutableStateOf(false) }
    var closeup by remember { mutableStateOf<Bitmap?>(null) }
    val localResult = remember { mutableStateOf<CheckResult?>(null) }
    var result by (assistant?.photoResultState ?: localResult)
    var assistantOpen by rememberSaveable { mutableStateOf(false) }
    var pendingAssistantAccess by remember { mutableStateOf<(() -> Unit)?>(null) }
    var suggestions by remember { mutableStateOf(emptyList<FloatArray>()) }
    var showSuggestions by remember { mutableStateOf(false) }
    var findingLeaves by remember { mutableStateOf(false) }
    var job by remember { mutableStateOf<Job?>(null) }
    var cropPreparation by remember { mutableStateOf<Job?>(null) }
    var reading by remember { mutableStateOf(activeDraft && draft.isFile) }
    var uploaded by remember { mutableStateOf(false) }
    var canRetry by rememberSaveable { mutableStateOf(false) }
    var error by rememberSaveable { mutableStateOf("") }
    var notice by rememberSaveable { mutableStateOf("") }

    LaunchedEffect(activeDraft, photo, crop, selection) {
        if (activeDraft && photo != null && crop in crops) {
            preferences.edit().putString("crop", crop).putString("selection", selection?.joinToString(",")).apply()
            savedCrop = crop
        }
    }
    LaunchedEffect(activeDraft) {
        if (activeDraft && photo == null) {
            reading = true
            try {
                photo = withContext(Dispatchers.IO) { decodePhoto(ImageDecoder.createSource(draft), 1800) }
                if (closeupFile.isFile) {
                    closeup = withContext(Dispatchers.IO) { decodePhoto(ImageDecoder.createSource(closeupFile), 1800) }
                }
            } catch (cancelled: CancellationException) {
                throw cancelled
            } catch (_: Exception) {
                error = text.getString(R.string.saved_photo_error)
            } finally {
                reading = false
            }
        }
    }

    fun load(uri: Uri, temporary: File? = null, paired: Boolean = false) {
        pageBack = false
        reading = true
        error = ""
        canRetry = false
        notice = ""
        scope.launch {
            try {
                val imported = withContext(Dispatchers.IO) {
                    if (paired) storePhoto(context, uri, closeupFile)
                    else storePhoto(context, uri, draft, replacing = closeupFile)
                }
                if (paired) {
                    closeup = imported
                    showCloseup = true
                } else {
                    photo = imported
                    activeDraft = true
                    closeup = null
                    showCloseup = false
                    showZoom = false
                    selection = null
                    suggestions = emptyList()
                    showSuggestions = false
                }
                result = null
                camera = false
            } catch (cancelled: CancellationException) {
                throw cancelled
            } catch (_: Exception) {
                error = text.getString(R.string.open_photo_error)
            } finally {
                temporary?.delete()
                reading = false
            }
        }
    }

    val picker = rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia()) {
        if (it != null) load(it, paired = pickingCloseup)
        pickingCloseup = false
    }
    fun choosePhoto(paired: Boolean = false) {
        pickingCloseup = paired
        picker.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly))
    }
    val export = rememberLauncherForActivityResult(ActivityResultContracts.CreateDocument("application/zip")) { destination ->
        if (destination != null) {
            val box = selection?.copyOf()
            val cropHint = crop
            reading = true
            scope.launch {
                try {
                    withContext(Dispatchers.IO) { exportStudyPhoto(context, destination, draft, closeupFile, cropHint, box) }
                    notice = text.getString(R.string.photo_zip_saved)
                } catch (cancelled: CancellationException) {
                    throw cancelled
                } catch (_: Exception) {
                    error = text.getString(R.string.save_zip_error)
                } finally {
                    reading = false
                }
            }
        }
    }
    var cameraPermissionBlocked by remember { mutableStateOf(false) }
    val cameraAccess = rememberLauncherForActivityResult(ActivityResultContracts.StartActivityForResult()) {
        if (ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            error = ""
            camera = true
        }
    }
    val permission = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        camera = granted
        if (!granted) {
            error = text.getString(R.string.camera_access_off)
            cameraPermissionBlocked = !androidx.core.app.ActivityCompat.shouldShowRequestPermissionRationale(
                context as android.app.Activity, Manifest.permission.CAMERA)
        }
    }
    if (cameraPermissionBlocked) AlertDialog(
        onDismissRequest = { cameraPermissionBlocked = false },
        title = { Text(stringResource(R.string.camera_permission_title)) },
        text = { Text(stringResource(R.string.camera_permission_blocked)) },
        confirmButton = { TextButton(onClick = {
            cameraPermissionBlocked = false
            cameraAccess.launch(Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS,
                Uri.parse("package:" + context.packageName)))
        }) { Text(stringResource(R.string.camera_permission_open)) } },
        dismissButton = { TextButton(onClick = { cameraPermissionBlocked = false }) { Text(stringResource(R.string.cancel)) } },
    )
    fun openCamera(paired: Boolean = false) {
        pageBack = false
        takingCloseup = paired && photo != null
        error = ""
        canRetry = false
        notice = ""
        if (ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            camera = true
        } else {
            permission.launch(Manifest.permission.CAMERA)
        }
    }
    fun resetPhoto() {
        activeDraft = false
        photo = null
        closeup = null
        showCloseup = false
        showZoom = false
        selection = null
        suggestions = emptyList()
        showSuggestions = false
        result = null
        error = ""
        canRetry = false
        notice = ""
    }
    fun startNewCheck() {
        pageBack = false
        resetPhoto()
        crop = ""
        showHome = false
        choosingCrop = true
    }
    fun resumeDraft() {
        val storedCrop = savedCrop ?: return
        if (!draft.isFile) {
            savedCrop = null
            return
        }
        if (!activeDraft) resetPhoto()
        result = null
        error = ""
        canRetry = false
        notice = ""
        showCloseup = false
        crop = storedCrop
        selection = preferences.getString("selection", null)
            ?.split(",")?.mapNotNull(String::toFloatOrNull)
            ?.takeIf { it.size == 4 && it.all { coordinate -> coordinate in 0f..1f } && it[0] < it[2] && it[1] < it[3] }
            ?.toFloatArray()
        showZoom = BuildConfig.LEAF_STUDY && selection != null
        reading = photo == null
        activeDraft = true
        showHome = false
        choosingCrop = false
    }
    fun leaveCropPicker() {
        pageBack = true
        if (crop in crops) choosingCrop = false
        else showHome = true
    }

    fun cancelCheck() {
        job?.cancel()
        job = null
        canRetry = !findingLeaves
        findingLeaves = false
    }

    fun navigateBack() {
        pageBack = true
        when {
            job != null -> cancelCheck()
            reading -> Unit
            camera -> camera = false
            result != null -> result = null
            choosingCrop -> leaveCropPicker()
            photo == null -> {
                crop = ""
                choosingCrop = true
            }
            BuildConfig.PUBLIC_APP -> resetPhoto()
            else -> {
                startNewCheck()
                showHome = true
            }
        }
    }
    BackHandler(!showHome && !assistantOpen, onBack = ::navigateBack)
    val resumeSavedCheck = if (savedCrop != null) ::resumeDraft else null
    var drawerOpen by remember { mutableStateOf(false) }
    fun goHome() { cancelCheck(); camera=false; assistantOpen=false; assistant?.stopSpeaking(); pageBack=true; showHome=true }
    LaunchedEffect(crop, showHome, choosingCrop) {
        if (BuildConfig.PUBLIC_APP && photoCheckAvailable && !showHome && !choosingCrop && crop in crops) {
            val preparation = coroutineContext[Job]
            cropPreparation = preparation
            try {
                withTimeoutOrNull(90_000L) { preparePublicCrop(crop) }
            } catch (cancelled: CancellationException) {
                throw cancelled
            } catch (_: Exception) {
                // Classification remains available if preparation does not finish.
            } finally {
                if (cropPreparation == preparation) cropPreparation = null
            }
        }
    }
    fun withAssistantCode(action: () -> Unit) {
        if (assistant == null) return
        if (assistant.code.isEmpty()) pendingAssistantAccess = action else action()
    }
    CompositionLocalProvider(LocalOpenAppDrawer provides { drawerOpen = true }) {
    pendingAssistantAccess?.let { action ->
        AssistantAccessDialog(
            onDismiss = { pendingAssistantAccess = null },
            onCode = { code ->
                pendingAssistantAccess = null
                assistant?.code = code
                context.getSharedPreferences("app-settings", Context.MODE_PRIVATE).edit().putString("assistant-code", code).apply()
                action()
            },
        )
    }
    val assistantPage = when {
        showHome -> "home"
        camera -> "camera"
        choosingCrop || crop !in crops -> "crops"
        result != null -> "result"
        job != null -> "checking"
        selection != null -> "framing"
        else -> "photo"
    }
    if (assistant != null && homeEnabled && !assistantOpen) {
        VoiceLauncher(home = showHome) {
            result?.let { assistant.openResult(it) }
            assistantOpen = true
        }
    }
    if (assistant != null && assistantOpen) {
        val contextResult = result?.takeUnless { showHome }
        Box(Modifier.fillMaxSize().zIndex(10f).semantics { paneTitle = text.getString(R.string.voice_title) }
            .pointerInput(Unit) {
                awaitPointerEventScope {
                    while (true) awaitPointerEvent(PointerEventPass.Final).changes.forEach { it.consume() }
                }
            }) {
            Surface(Modifier.fillMaxSize(), color = Spruce) {
                Box(Modifier.fillMaxSize()) {
                    FrostedLeafBackground()
                    Column(Modifier.fillMaxSize().safeDrawingPadding()) {
                        Box(Modifier.padding(horizontal = 20.dp).padding(top = 16.dp)) {
                            VrikshaHeader({ assistantOpen = false; onLanguage() },
                                resumeSavedCheck?.let { resume -> { assistantOpen = false; resume() } },
                                onBack = { assistantOpen = false })
                        }
                        Box(Modifier.weight(1f)) {
                            AssistantScreen(
                                assistant,
                                if (contextResult == null) assistant.homeThread else assistant.resultThread,
                                contextResult?.let { text.assistantResult(crop, it) },
                                ::withAssistantCode,
                                onBack = { assistantOpen = false },
                                onNavigate = { action, targetCrop ->
                                    if (action == AssistantAction.ResumeCheck && (savedCrop == null || !draft.isFile)) false
                                    else {
                                        assistantOpen = false
                                        when (action) {
                                            AssistantAction.CropCheck -> {
                                                startNewCheck()
                                                if (targetCrop in crops) { crop = requireNotNull(targetCrop); choosingCrop = false }
                                            }
                                            AssistantAction.ResumeCheck -> resumeDraft()
                                            AssistantAction.ChangeLanguage -> onLanguage()
                                        }
                                        true
                                    }
                                },
                                page = assistantPage, selectedCrop = crop.takeIf { it in crops }, homeMic = showHome,
                            )
                        }
                    }
                }
            }
        }
    }
    val pageRoute = when {
        showHome -> "home"
        camera -> "camera"
        choosingCrop || crop !in crops -> "crops"
        result != null -> "result"
        job != null -> "checking"
        photo == null -> "photo"
        selection != null -> "framing"
        else -> "review"
    }
    PageEntrance(pageRoute, pageBack, blocked = assistantOpen || drawerOpen) {
    if (showHome) {
        CropHealthHome(
            progress = homeProgress,
            enabled = homeEnabled,
            onStart = ::startNewCheck,
            onResume = resumeSavedCheck,
            onLanguage = onLanguage,
            onAssistant = null,
        )
        return@PageEntrance
    }
    if (camera) {
        CameraScreen(reading, error, takingCloseup, { camera = false }, onLanguage, resumeSavedCheck) {
            load(Uri.fromFile(it), it, paired = takingCloseup)
        }
        return@PageEntrance
    }
    if (choosingCrop || crop !in crops) {
        CropPicker(
            enabled = !reading,
            onBack = ::leaveCropPicker,
            onLanguage = onLanguage,
            onResume = resumeSavedCheck,
        ) { selected ->
            pageBack = false
            if (selected != crop) {
                if (usesLeafCheck && (crop == "tomato" || selected == "tomato")) selection = null
                result = null
                canRetry = false
                error = ""
                suggestions = emptyList()
                showSuggestions = false
                showZoom = false
            }
            crop = selected
            choosingCrop = false
        }
        return@PageEntrance
    }

    val hasPhoto = photo != null
    val assessment = result
    val checkComplete = assessment?.outcome == CheckOutcome.Research || assessment?.outcome == CheckOutcome.Identified
    val checkingCloseup = showCloseup && closeup != null
    val detectTomato = usesLeafCheck && crop == "tomato"
    val publicOriginal = BuildConfig.PUBLIC_APP && hasPhoto && !checkingCloseup
    val researchOriginal = BuildConfig.RESEARCH_APP && detectTomato && hasPhoto && !checkingCloseup
    val needsPublicFrameCheck = publicOriginal && crop == "tomato" && selection == null && !leafSearchStarted
    val needsLeafSearch = researchOriginal && selection == null && researchSuggestions == null
    val needsCloserPhoto = researchOriginal && selection == null && researchSuggestions?.isEmpty() == true
    val tomatoStudy = BuildConfig.LEAF_STUDY && crop == "tomato"
    val canZoom = tomatoStudy && hasPhoto && selection != null
    val checkingZoom = canZoom && showZoom && !checkingCloseup
    val canSuggest = tomatoStudy && hasPhoto && !checkingCloseup && !checkingZoom
    val visibleSuggestions = if (researchOriginal) researchSuggestions.orEmpty().map { it.box } else suggestions
    val selectingSuggestion = (canSuggest && showSuggestions) ||
        (researchOriginal && selection == null && visibleSuggestions.isNotEmpty())
    fun confirmLeaf(box: FloatArray) {
        selection = box
        showZoom = tomatoStudy
        showSuggestions = false
        error = ""
        if (researchOriginal) {
            researchSuggestions?.firstOrNull { it.box === box }?.closeupReason?.let { reason ->
                result = CheckResult(CheckOutcome.Retake, reason)
            }
        }
    }
    fun requestLeafSuggestions() {
        error = ""
        findingLeaves = true
        job = scope.launch {
            try {
                suggestions = findTomatoLeaves(draft)
                showSuggestions = suggestions.isNotEmpty()
                if (!showSuggestions) error = text.getString(R.string.no_leaves_tap)
            } catch (cancelled: CancellationException) {
                throw cancelled
            } catch (_: Exception) {
                showSuggestions = false
                error = text.getString(R.string.leaf_suggestions_unavailable)
            } finally {
                if (job == coroutineContext[Job]) {
                    job = null
                    findingLeaves = false
                }
            }
        }
    }
    fun checkSelectedPhoto() {
        pageBack = false
        if (crop !in crops) {
            choosingCrop = true
            return
        }
        if (researchOriginal && selection == null && !needsLeafSearch) return
        if (needsAccessCode && pilotCode.isEmpty()) {
            requestingCode = true
            return
        }
        error = ""
        canRetry = false
        uploaded = false
        findingLeaves = needsLeafSearch
        if (needsLeafSearch) leafSearchStarted = true
        val zoomBox = selection?.takeIf { canZoom && !checkingCloseup }
        if (zoomBox != null) showZoom = true
        job = scope.launch {
            try {
                val check = this
                val onUploaded: () -> Unit = {
                    scope.launch { if (check.isActive) uploaded = true }
                }
                cropPreparation?.join()
                val checkedFile = if (checkingCloseup) closeupFile else draft
                val checked = when {
                    usesLeafCheck -> checkLeafPhoto(
                        checkedFile, crop, selection.takeIf { !checkingCloseup && (detectTomato || BuildConfig.PUBLIC_APP) },
                        checkingCloseup, pilotCode, onUploaded, manualFraming = needsPublicFrameCheck,
                    )
                    zoomBox != null -> checkZoomedLeaf(draft, zoomBox, onUploaded)
                    else -> checkPhoto(checkedFile, crop.takeUnless { crops.getValue(it).photoOnly },
                        selection.takeUnless { checkingCloseup }, pilotCode, onUploaded)
                }
                if (needsPublicFrameCheck && checked.outcome == CheckOutcome.SelectionRequired) {
                    leafSearchStarted = true
                    selection = region(.5f, .5f, .58f, .58f)
                    return@launch
                }
                if (needsPublicFrameCheck && checked.outcome in setOf(CheckOutcome.Research, CheckOutcome.Uncertain)) {
                    leafSearchStarted = true
                }
                if (needsLeafSearch && checked.outcome == CheckOutcome.SelectionRequired) {
                    val matches = checked.leafSuggestions
                    when {
                        matches == null -> error = text.getString(R.string.leaf_detection_unavailable)
                        matches.all { it.closeupReason != null } -> {
                            researchSuggestions = emptyList()
                            val reason = matches.firstOrNull()?.closeupReason
                            result = CheckResult(CheckOutcome.Retake, reason ?: "Move closer and photograph one leaf.")
                        }
                        else -> {
                            researchSuggestions = matches
                            matches.singleOrNull()?.let { confirmLeaf(it.box) }
                        }
                    }
                } else if (BuildConfig.PUBLIC_APP && checked.outcome in
                    setOf(CheckOutcome.ClassificationUnavailable, CheckOutcome.PhotoPassed)) {
                    error = text.getString(R.string.disease_off_crop)
                } else if (BuildConfig.PUBLIC_APP && checked.outcome == CheckOutcome.Unavailable) {
                    error = text.getString(R.string.result_unavailable)
                    canRetry = true
                } else {
                    if (needsLeafSearch && checked.outcome == CheckOutcome.Retake) researchSuggestions = emptyList()
                    result = checked
                }
            } catch (cancelled: CancellationException) {
                throw cancelled
            } catch (_: PilotAccessRejected) {
                pilotCode = ""
                canRetry = true
                error = text.getString(R.string.invalid_access_code)
            } catch (_: PhotoRejected) {
                error = text.getString(R.string.unreadable_photo)
            } catch (_: PhotoCheckBusy) {
                canRetry = true
                error = text.getString(R.string.photo_busy)
            } catch (failure: Exception) {
                canRetry = true
                error = text.getString(if (failure is java.net.UnknownHostException || failure is java.net.SocketException)
                    R.string.service_connection_failed else R.string.photo_unreachable)
            } finally {
                if (job == coroutineContext[Job]) {
                    job = null
                    findingLeaves = false
                }
            }
        }
    }

    LaunchedEffect(photo, crop, checkingCloseup, reading, pilotCode, leafSearchStarted) {
        if (needsLeafSearch && !leafSearchStarted && !reading && (!needsAccessCode || pilotCode.isNotEmpty()) &&
            photoCheckAvailable && job == null && result == null) {
            checkSelectedPhoto()
        }
    }

    if (requestingCode) {
        var input by remember { mutableStateOf("") }
        val code = input.trim().lowercase()
        AlertDialog(
            onDismissRequest = { requestingCode = false },
            title = { Text(if (BuildConfig.RESEARCH_APP) text.getString(R.string.research_access) else text.getString(R.string.pilot_access)) },
            text = {
                OutlinedTextField(
                    value = input, onValueChange = { input = it },
                    label = { Text(text.getString(R.string.access_code)) }, singleLine = true,
                    visualTransformation = PasswordVisualTransformation(),
                    keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Password),
                )
            },
            confirmButton = {
                TextButton(enabled = pilotCodeFormat.matches(code), onClick = {
                    pilotCode = code
                    requestingCode = false
                    checkSelectedPhoto()
                }) { Text(if (needsLeafSearch) text.getString(R.string.find_leaves) else text.getString(R.string.check_photo)) }
            },
            dismissButton = { TextButton(onClick = { requestingCode = false }) { Text(text.getString(R.string.cancel)) } },
        )
    }
    val publicCheck = BuildConfig.PUBLIC_APP
    val publicRetake = publicCheck && assessment?.outcome == CheckOutcome.Retake
    val publicChecking = publicCheck && job != null
    val publicFrame = publicOriginal && selection != null
    val scrollState = key(assessment, publicFrame) { rememberScrollState() }
    Column(
        Modifier.fillMaxSize().safeDrawingPadding().padding(bottom = 134.dp).verticalScroll(scrollState).padding(start = 20.dp, top = 16.dp, end = 20.dp, bottom = 16.dp),
        verticalArrangement = Arrangement.spacedBy(16.dp),
    ) {
        VrikshaHeader(onLanguage, resumeSavedCheck, enabled = !reading && job == null, onBack = ::navigateBack, backEnabled = !reading)
        Row(
            Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween,
        ) {
            Text(text.getString(crops.getValue(crop).name), color = Sprout, fontWeight = FontWeight.SemiBold)
            if (!publicCheck && job == null && result == null) {
                TextButton(enabled = !reading, onClick = { choosingCrop = true }) { Text(text.getString(R.string.change_crop)) }
            }
        }
        if (publicRetake) {
            Text(stringResource(R.string.take_clearer_photo), fontSize = 32.sp, lineHeight = 36.sp, fontWeight = FontWeight.Bold)
            Text(text.localizedDetail(requireNotNull(assessment)), color = Sage, style = MaterialTheme.typography.bodyLarge)
        } else if (result == null && !publicChecking) {
            Column(verticalArrangement = Arrangement.spacedBy(5.dp)) {
                val title = when {
                    publicFrame -> R.string.frame_leaf_title
                    publicCheck && !hasPhoto -> R.string.add_leaf_photo
                    hasPhoto -> R.string.review_photo
                    else -> R.string.check_leaf
                }
                Text(stringResource(title), fontSize = 32.sp, lineHeight = 36.sp, fontWeight = FontWeight.Bold, letterSpacing = (-.8).sp)
                when {
                    checkingCloseup -> text.getString(R.string.check_closeup_focus)
                    checkingZoom -> text.getString(R.string.check_zoomed)
                    publicOriginal && selection != null -> text.getString(R.string.frame_leaf)
                    selectingSuggestion -> text.getString(R.string.tap_leaf)
                    researchOriginal && selection != null -> text.getString(R.string.leaf_selected)
                    researchOriginal -> null
                    publicCheck && hasPhoto -> null
                    publicCheck -> text.getString(R.string.capture_focus)
                    hasPhoto -> text.getString(R.string.tap_leaf)
                    else -> text.getString(R.string.fill_frame)
                }?.let { Text(it, color = Sage, style = MaterialTheme.typography.bodyLarge) }
            }
        }

        if ((closeup != null || canZoom) && result == null && job == null) {
            val chipColors = FilterChipDefaults.filterChipColors(
                labelColor = Sage, selectedContainerColor = Sprout, selectedLabelColor = Spruce,
            )
            FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                FilterChip(
                    selected = !checkingCloseup && !checkingZoom,
                    onClick = { showZoom = false; showCloseup = false; canRetry = false; error = "" },
                    label = { Text(text.getString(R.string.original)) }, enabled = !reading, colors = chipColors,
                )
                if (canZoom) FilterChip(
                    selected = checkingZoom,
                    onClick = { showZoom = true; showCloseup = false; showSuggestions = false; canRetry = false; error = "" },
                    label = { Text(text.getString(R.string.zoomed_leaf)) }, enabled = !reading, colors = chipColors,
                )
                if (closeup != null) FilterChip(
                    selected = checkingCloseup, onClick = { showCloseup = true; canRetry = false; error = "" },
                    label = { Text(text.getString(R.string.closeup)) }, enabled = !reading, colors = chipColors,
                )
            }
        }
        val preview = when {
            publicChecking || (publicCheck && assessment != null && !publicRetake) -> null
            checkComplete -> null
            checkingCloseup -> closeup
            checkingZoom -> remember(photo, selection) { photo?.let { cropPreview(it, requireNotNull(selection)) } }
            else -> photo
        }
        if (preview != null) {
            val image = remember(preview) { preview.asImageBitmap() }
            BoxWithConstraints(Modifier.fillMaxWidth(), contentAlignment = Alignment.Center) {
                val aspect = image.width.toFloat() / image.height
                val width = minOf(maxWidth, 400.dp * aspect)
                Box(
                    Modifier.width(width).aspectRatio(aspect).clip(PanelShape)
                        .background(Forest),
                ) {
                    val description = when {
                        checkingCloseup -> text.getString(R.string.closeup_description)
                        checkingZoom -> text.getString(R.string.zoomed_description)
                        else -> text.getString(R.string.photo_description)
                    }
                    Image(image, description,
                        Modifier.fillMaxSize(), contentScale = ContentScale.FillBounds)
                    if (!checkingCloseup && !checkingZoom) {
                        Canvas(
                            Modifier.fillMaxSize()
                                .pointerInput(result, job, reading, selectingSuggestion, visibleSuggestions, researchOriginal) {
                                    if (!publicOriginal && result == null && job == null && !reading &&
                                        (!researchOriginal || selectingSuggestion)) detectTapGestures { position ->
                                        val x = position.x / size.width
                                        val y = position.y / size.height
                                        val suggested = visibleSuggestions.takeIf { selectingSuggestion }
                                            ?.filter { x in it[0]..it[2] && y in it[1]..it[3] }
                                            ?.minByOrNull { (it[2] - it[0]) * (it[3] - it[1]) }
                                        when {
                                            suggested != null -> confirmLeaf(suggested)
                                            researchOriginal -> error = text.getString(R.string.tap_highlighted)
                                            else -> confirmLeaf(region(x, y, .54f, .54f))
                                        }
                                    }
                                }
                                .semantics {
                                    contentDescription = text.getString(R.string.leaf_selection)
                                    if (!researchOriginal && !publicOriginal) {
                                        onClick(text.getString(R.string.select_photo_center)) {
                                            if (result != null || job != null || reading || selectingSuggestion) false
                                            else { confirmLeaf(region(.5f, .5f, .54f, .54f)); true }
                                        }
                                    }
                                },
                        ) {
                            if (selectingSuggestion) {
                                visibleSuggestions.forEach { box ->
                                    val (x0, y0, x1, y1) = box
                                    drawRect(Sprout, Offset(x0 * size.width, y0 * size.height),
                                        Size((x1 - x0) * size.width, (y1 - y0) * size.height),
                                        style = Stroke(2.dp.toPx()))
                                }
                                visibleSuggestions.forEachIndexed { index, box -> drawLeafNumber(box, index + 1) }
                            }
                            selection?.takeUnless { selectingSuggestion || publicRetake }?.let { box ->
                                val left = box[0] * size.width
                                val top = box[1] * size.height
                                val right = box[2] * size.width
                                val bottom = box[3] * size.height
                                val dim = Spruce.copy(alpha = .54f)
                                drawRect(dim, size = Size(size.width, top))
                                drawRect(dim, Offset(0f, bottom), Size(size.width, size.height - bottom))
                                drawRect(dim, Offset(0f, top), Size(left, bottom - top))
                                drawRect(dim, Offset(right, top), Size(size.width - right, bottom - top))
                                drawRect(Sprout, Offset(left, top), Size(right - left, bottom - top), style = Stroke(2.dp.toPx()))
                            }
                        }
                        if (publicOriginal && result == null && job == null && !reading) {
                            selection?.let { box ->
                                LeafFrameHandles(box) { selection = it }
                            }
                        }
                    }
                }
            }
        }

        if (publicCheck && !hasPhoto && !reading) {
            ScanPanel(Modifier.height(96.dp).clip(PanelShape), showMark = false)
        }
        if (cropPreparation != null && assessment == null && job == null) {
            Text(stringResource(R.string.preparing_crop_check), color = Sage)
        }
        if (assessment != null) {
            val checkedView = when {
                publicCheck -> null
                checkingCloseup -> text.getString(R.string.closeup_checked)
                checkingZoom -> text.getString(R.string.zoomed_checked)
                detectTomato && selection != null && assessment.outcome in
                    setOf(CheckOutcome.Research, CheckOutcome.PhotoPassed, CheckOutcome.Uncertain) ->
                    text.getString(R.string.selected_leaf_checked)
                assessment.outcome == CheckOutcome.Retake -> null
                else -> text.getString(R.string.original_checked)
            }
            if (!publicRetake) ResultPanel(assessment, checkedView)
            if (publicCheck && crop == "tomato" && assessment.outcome == CheckOutcome.Uncertain) {
                Text(stringResource(R.string.tomato_supported_conditions), color = Sage)
            }
            val conditionId = assessment.ranked.firstOrNull()?.id ?: assessment.conditionId
            conditionId?.let { id ->
                conditionCare[id]?.let { guide ->
                    key(assessment) { CarePanel(guide) }
                }
            }
            if (checkComplete) {
                if (publicCheck) {
                    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                        SecondaryCapsule(stringResource(R.string.check_another_crop), 6, true, Modifier.weight(1f), ::startNewCheck)
                        SecondaryCapsule(stringResource(R.string.back_photo), 4, true, Modifier.weight(1f)) { result = null }
                    }
                } else ActionButton(text.getString(R.string.start_new_check), action = ::startNewCheck)
            }
            when (assessment.outcome) {
                CheckOutcome.Retake -> {
                    val studyOriginal = !publicCheck && (tomatoStudy || detectTomato) && !checkingCloseup
                    val retakeLabel = when {
                        checkingCloseup -> text.getString(R.string.retake_closeup)
                        studyOriginal && closeup == null -> text.getString(R.string.take_closeup)
                        studyOriginal -> text.getString(R.string.retake_closeup)
                        publicCheck -> text.getString(R.string.retake_photo)
                        else -> text.getString(R.string.retake_original)
                    }
                    ActionButton(retakeLabel) { openCamera(paired = checkingCloseup || studyOriginal) }
                    if (publicCheck) {
                        SecondaryCapsule(stringResource(R.string.choose_another_photo), 2) { choosePhoto(paired = checkingCloseup) }
                    } else if (studyOriginal) {
                        SecondaryCapsule(text.getString(R.string.choose_closeup), 2) { choosePhoto(paired = true) }
                    }
                }
                CheckOutcome.CropMismatch -> ActionButton(text.getString(R.string.change_crop)) {
                    result = null
                    choosingCrop = true
                }
                CheckOutcome.Uncertain -> {
                    if (!checkingCloseup && closeup == null) {
                        ActionButton(text.getString(R.string.take_closer_photo)) { openCamera(paired = true) }
                    }
                    if (publicCheck) {
                        SecondaryCapsule(stringResource(R.string.change_crop), 6) { result = null; choosingCrop = true }
                    }
                }
                CheckOutcome.Unavailable -> ActionButton(text.getString(R.string.retry_check)) {
                    result = null
                    checkSelectedPhoto()
                }
                else -> Unit
            }
            if (!(checkComplete && publicCheck)) {
                SecondaryCapsule(text.getString(R.string.back_photo), 4, true, Modifier.fillMaxWidth()) { result = null }
            }
        } else if (job != null) {
            LinearProgressIndicator(Modifier.fillMaxWidth())
            Text(when {
                cropPreparation != null && !uploaded -> text.getString(R.string.preparing_crop_check)
                findingLeaves -> text.getString(R.string.finding_leaves)
                uploaded -> text.getString(R.string.checking_photo)
                else -> text.getString(R.string.uploading_photo)
            }, color = if (publicCheck) Chalk else Sage, fontSize = if (publicCheck) 28.sp else 16.sp)
            SecondaryCapsule(text.getString(R.string.cancel), 7, onClick = ::cancelCheck)
        } else {
            if (selectingSuggestion) {
                visibleSuggestions.chunked(2).forEachIndexed { row, pair ->
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        pair.forEachIndexed { column, suggestion ->
                            OutlinedButton(
                                onClick = { confirmLeaf(suggestion) },
                                enabled = !reading, modifier = Modifier.weight(1f).heightIn(min = 48.dp),
                            ) { Text(text.getString(R.string.numbered_leaf, row * 2 + column + 1)) }
                        }
                    }
                }
                if (!researchOriginal) {
                    TextButton(onClick = { showSuggestions = false }) { Text(text.getString(R.string.manual_selection)) }
                }
            } else if (canSuggest) {
                OutlinedButton(onClick = ::requestLeafSuggestions, enabled = !reading,
                    modifier = Modifier.fillMaxWidth()) { Text(text.getString(R.string.find_leaves)) }
            }
            selection?.takeUnless { publicOriginal || researchOriginal || checkingCloseup || checkingZoom || selectingSuggestion }?.let { selected ->
                Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(10.dp), verticalAlignment = Alignment.CenterVertically) {
                    Text(text.getString(R.string.leaf_area), color = Sage)
                    Slider(
                        value = (selected[2] - selected[0]).coerceIn(.18f, 1f),
                        onValueChange = { width ->
                            val ratio = (selected[3] - selected[1]) / (selected[2] - selected[0])
                            selection = region((selected[0] + selected[2]) / 2, (selected[1] + selected[3]) / 2, width, (width * ratio).coerceIn(.18f, 1f))
                        },
                        modifier = Modifier.weight(1f),
                        valueRange = .18f..1f,
                    )
                    TextButton(onClick = { selection = null }) { Text(text.getString(R.string.reset)) }
                }
            }
            if (!hasPhoto) {
                ActionButton(text.getString(R.string.take_photo), !reading) { openCamera() }
                SecondaryCapsule(text.getString(R.string.choose_gallery), 2, !reading) { choosePhoto() }
            } else {
                if (needsCloserPhoto) {
                    ActionButton(if (closeup == null) text.getString(R.string.take_closeup) else text.getString(R.string.retake_closeup), !reading) {
                        openCamera(paired = true)
                    }
                    SecondaryCapsule(text.getString(R.string.choose_closeup), 2, !reading) { choosePhoto(paired = true) }
                } else if (!researchOriginal || selection != null || needsLeafSearch) {
                    val label = when {
                        needsLeafSearch -> text.getString(R.string.find_leaves)
                        canRetry -> text.getString(R.string.retry_check)
                        else -> text.getString(R.string.check_photo)
                    }
                    ActionButton(label, !reading && !selectingSuggestion && photoCheckAvailable, ::checkSelectedPhoto)
                }
                if (researchOriginal && selection != null && researchSuggestions?.size != 1) {
                    TextButton(
                        onClick = {
                            selection = null
                            leafSearchStarted = false
                            canRetry = false
                            error = ""
                        }, enabled = !reading, modifier = Modifier.fillMaxWidth(),
                    ) { Text(text.getString(R.string.choose_another_leaf)) }
                }
                if (!photoCheckAvailable) Text(text.getString(R.string.check_unavailable_build), color = Sage)
                if (error.isNotEmpty()) Text(error, color = Chalk)
                Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
                    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                        if (publicOriginal) SecondaryCapsule(text.getString(if (selection == null) R.string.frame_leaf_action else R.string.use_full_photo),
                            0, !reading, Modifier.weight(1f)) {
                            leafSearchStarted = true
                            selection = if (selection == null) region(.5f,.5f,.58f,.58f) else null
                            error = ""
                        }
                        SecondaryCapsule(text.getString(R.string.retake),1,!reading,Modifier.weight(1f)) { openCamera(paired=checkingCloseup) }
                    }
                    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                        SecondaryCapsule(text.getString(if (publicCheck) R.string.replace_photo else R.string.replace),2,!reading,Modifier.weight(1f)) {
                            choosePhoto(paired=checkingCloseup)
                        }
                        if (closeup == null && !needsCloserPhoto && !(tomatoStudy && canZoom)) {
                            SecondaryCapsule(text.getString(R.string.add_closeup),3,!reading,Modifier.weight(1f)) { openCamera(paired=true) }
                        } else Spacer(Modifier.weight(1f))
                    }
                }
                SecondaryCapsule(if (closeup == null) text.getString(R.string.save_photo_selection) else text.getString(R.string.save_both), 5, !reading) {
                    export.launch("vriksha-leaf-photos.zip")
                }
            }
        }
        if (reading) LinearProgressIndicator(Modifier.fillMaxWidth())
        if ((!hasPhoto || assessment != null) && error.isNotEmpty()) {
            Text(error, color = Chalk, modifier = Modifier.padding(bottom = 8.dp))
        }
        if (notice.isNotEmpty()) Text(notice, color = Sage)
        Spacer(Modifier.height(4.dp))
    }
    }
    RightAppDrawer(drawerOpen, { drawerOpen=false }, if (showHome && !assistantOpen) null else ::goHome,
        { assistantOpen=false; onLanguage() }, resumeSavedCheck)
    }

}

private fun DrawScope.drawLeafNumber(box: FloatArray, number: Int) {
    val left = box[0] * size.width
    val top = box[1] * size.height
    val radius = 12.dp.toPx()
    val center = Offset((left + radius).coerceAtMost(size.width - radius), (top + radius).coerceAtMost(size.height - radius))
    drawCircle(Sprout, radius, center)
    val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = android.graphics.Color.BLACK
        textAlign = Paint.Align.CENTER
        textSize = 14.dp.toPx()
    }
    drawContext.canvas.nativeCanvas.drawText(number.toString(), center.x, center.y - (paint.ascent() + paint.descent()) / 2, paint)
}

@Composable
private fun BoxScope.LeafFrameHandles(box: FloatArray, onChange: (FloatArray) -> Unit) {
    val currentBox by rememberUpdatedState(box)
    val changeBox by rememberUpdatedState(onChange)
    BoxWithConstraints(Modifier.matchParentSize()) {
        val frameWidth = constraints.maxWidth.toFloat()
        val frameHeight = constraints.maxHeight.toFloat()
        val touchSize = 46.dp
        for ((xEdge, yEdge) in listOf(0 to 1, 2 to 1, 0 to 3, 2 to 3)) {
            Box(
                Modifier.offset(x = maxWidth * box[xEdge] - touchSize / 2, y = maxHeight * box[yEdge] - touchSize / 2)
                    .size(touchSize)
                    .pointerInput(frameWidth, frameHeight, xEdge, yEdge) {
                        var updated = floatArrayOf()
                        detectDragGestures(
                            onDragStart = { updated = currentBox.copyOf() },
                            onDrag = { event, delta ->
                                event.consume()
                                val minWidth = minOf(.45f, 48.dp.toPx() / frameWidth)
                                val minHeight = minOf(.45f, 48.dp.toPx() / frameHeight)
                                val x = updated[xEdge] + delta.x / frameWidth
                                val y = updated[yEdge] + delta.y / frameHeight
                                updated[xEdge] = if (xEdge == 0) x.coerceIn(0f, (updated[2] - minWidth).coerceAtLeast(0f))
                                    else x.coerceIn((updated[0] + minWidth).coerceAtMost(1f), 1f)
                                updated[yEdge] = if (yEdge == 1) y.coerceIn(0f, (updated[3] - minHeight).coerceAtLeast(0f))
                                    else y.coerceIn((updated[1] + minHeight).coerceAtMost(1f), 1f)
                                changeBox(updated.copyOf())
                            },
                        )
                    },
                contentAlignment = Alignment.Center,
            ) {
                Box(Modifier.size(17.dp).background(Sprout, CircleShape).border(2.dp, Spruce, CircleShape))
            }
        }
    }
}

@Composable
private fun VrikshaBrand(modifier: Modifier = Modifier, launch: State<Float>? = null) {
    Row(
        modifier,
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        LeafMark(Modifier.size(39.dp).graphicsLayer {
            alpha = if (launch == null) 1f else 0f
        })
        Image(
            painterResource(R.drawable.vriksha_wordmark), "vriksha.ai",
            Modifier.width(120.dp).height(43.dp).graphicsLayer {
                alpha = if (launch == null) 1f else 0f
            },
            contentScale = ContentScale.Fit,
            colorFilter = ColorFilter.tint(Sprout),
        )
    }
}

@Composable
private fun StartupLogo(launch: State<Float>) {
    BoxWithConstraints(Modifier.fillMaxSize()) {
        val time = launch.value
        val dock = phase(time, .77f, .94f)
        val markX = maxWidth / 2 + (39.5.dp - maxWidth / 2) * dock
        val markY = maxHeight * .42f + (40.dp - maxHeight * .42f) * dock
        val markSize = 172.dp + (39.dp - 172.dp) * dock
        LeafMark(
            Modifier.offset(x = markX - markSize / 2, y = markY - markSize / 2).size(markSize),
            phase(time, .04f, .23f), phase(time, .25f, .50f),
        )
        val wordWidth = 224.dp + (120.dp - 224.dp) * dock
        val wordHeight = wordWidth * (43f / 120f)
        val wordX = maxWidth / 2 + (127.dp - maxWidth / 2) * dock
        val wordY = maxHeight * .42f + 124.dp + (40.dp - maxHeight * .42f - 124.dp) * dock
        Image(
            painterResource(R.drawable.vriksha_wordmark), null,
            Modifier.offset(x = wordX - wordWidth / 2, y = wordY - wordHeight / 2)
                .width(wordWidth).height(wordHeight).graphicsLayer {
                    alpha = phase(time, .56f, .70f)
                },
            colorFilter = ColorFilter.tint(Sprout),
        )
    }
}

@Composable
private fun LanguagePicker(
    selected: String?,
    onBack: (() -> Unit)?,
    enabled: Boolean,
    showBrand: Boolean,
    launch: State<Float>?,
    homeProgress: State<Float>,
    onSelect: (String) -> Unit,
) {
    BackHandler(enabled && onBack != null) { onBack?.invoke() }
    Box(
        Modifier.fillMaxSize().safeDrawingPadding().then(if (enabled) Modifier else Modifier.clearAndSetSemantics {}),
        contentAlignment = Alignment.TopCenter,
    ) {
        Column(
            Modifier.widthIn(max = 520.dp).fillMaxWidth()
                .verticalScroll(rememberScrollState()).padding(horizontal = 20.dp, vertical = 16.dp),
            verticalArrangement = Arrangement.spacedBy(26.dp),
        ) {
            Row(
                Modifier.fillMaxWidth().height(48.dp),
                horizontalArrangement = Arrangement.SpaceBetween, verticalAlignment = Alignment.CenterVertically,
            ) {
                Box { if (showBrand) VrikshaBrand(launch = launch) }
                if (onBack != null) {
                    IconButton(
                        onClick = onBack, enabled = enabled,
                        modifier = Modifier.graphicsLayer {
                            val enter = launch?.let { phase(it.value, .73f, .94f) } ?: 1f
                            alpha = enter * (1f - phase(homeProgress.value, 0f, .48f))
                        },
                    ) {
                        Icon(Icons.AutoMirrored.Filled.ArrowBack, stringResource(R.string.back))
                    }
                }
            }
            Column(
                Modifier.fillMaxWidth().padding(top = 65.dp).languageMotion(launch, homeProgress, introStart = .52f),
                horizontalAlignment = Alignment.CenterHorizontally,
                verticalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                Text(
                    stringResource(R.string.welcome), textAlign = TextAlign.Center,
                    fontSize = 32.sp, lineHeight = 37.sp, fontWeight = FontWeight.Bold,
                )
                Text(
                    stringResource(R.string.select_language), textAlign = TextAlign.Center,
                    color = Sage, style = MaterialTheme.typography.bodyLarge,
                )
            }
            BoxWithConstraints(Modifier.fillMaxWidth(), contentAlignment = Alignment.TopCenter) {
                val tileWidth = minOf(108.dp, (maxWidth - 20.dp) / 3)
                val iconSize = minOf(78.dp, tileWidth - 12.dp)
                Column(verticalArrangement = Arrangement.spacedBy(12.dp), horizontalAlignment = Alignment.CenterHorizontally) {
                    appLanguages.chunked(3).forEachIndexed { rowIndex, row ->
                        Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                            row.forEachIndexed { columnIndex, language ->
                                val current = language.code == selected
                                val delay = (rowIndex * 3 + columnIndex + 1) * .042f
                                val drift = (columnIndex - (row.size - 1) / 2f) * 16f
                                Column(
                                    Modifier.width(tileWidth).languageMotion(launch, homeProgress, delay, drift)
                                        .clip(PanelShape)
                                        .semantics { this.selected = current }
                                        .clickable(enabled = enabled, role = Role.Button) { onSelect(language.code) }
                                        .padding(vertical = 8.dp, horizontal = 4.dp),
                                    horizontalAlignment = Alignment.CenterHorizontally,
                                    verticalArrangement = Arrangement.spacedBy(9.dp),
                                ) {
                                    Box(
                                        Modifier.size(iconSize).background(if (current) Sprout else Forest, CircleShape)
                                            .border(2.dp, if (current) Sprout else language.accent, CircleShape),
                                        contentAlignment = Alignment.Center,
                                    ) {
                                        Text(
                                            language.glyph, Modifier.clearAndSetSemantics {},
                                            color = if (current) Spruce else Chalk,
                                            fontSize = 34.sp, lineHeight = 41.sp, fontWeight = FontWeight.SemiBold,
                                        )
                                    }
                                    Text(
                                        language.name, textAlign = TextAlign.Center,
                                        color = if (current) Sprout else Chalk,
                                        style = MaterialTheme.typography.titleMedium,
                                    )
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

private fun phase(time: Float, start: Float, end: Float): Float =
    FastOutSlowInEasing.transform(((time - start) / (end - start)).coerceIn(0f, 1f))

private fun Modifier.languageMotion(
    launch: State<Float>?, home: State<Float>,
    delay: Float = 0f, drift: Float = 0f, introStart: Float = .36f,
): Modifier = graphicsLayer {
    val enter = launch?.let { phase(it.value, introStart + delay, .77f + delay) } ?: 1f
    val leave = phase(home.value, delay * .48f, .43f + delay * .62f)
    alpha = enter * (1f - leave)
    translationX = (drift.dp * leave).toPx()
    translationY = (26.dp * (1f - enter) - 22.dp * leave).toPx()
    scaleX = .96f + .04f * enter - .035f * leave
    scaleY = scaleX
}

private fun Modifier.reveal(
    progress: State<Float>, start: Float, end: Float, rise: Float = 18f, fromScale: Float = .97f,
): Modifier = graphicsLayer {
    val enter = phase(progress.value, start, end)
    alpha = enter
    translationY = (rise.dp * (1f - enter)).toPx()
    scaleX = fromScale + (1f - fromScale) * enter
    scaleY = scaleX
}

@Composable
private fun VrikshaHeader(
    onLanguage: () -> Unit,
    onResume: (() -> Unit)?,
    enabled: Boolean = true,
    menuModifier: Modifier = Modifier,
    onBack: (() -> Unit)? = null,
    backEnabled: Boolean = enabled,
) {
    val openDrawer = LocalOpenAppDrawer.current
    Box(Modifier.fillMaxWidth().height(56.dp)) {
        if (onBack == null) {
            VrikshaBrand(Modifier.align(Alignment.CenterStart))
        } else {
            IconButton(onClick = onBack, enabled = backEnabled, modifier = Modifier.align(Alignment.CenterStart).size(48.dp)) {
                Icon(Icons.AutoMirrored.Filled.ArrowBack, stringResource(R.string.back))
            }
            LeafMark(Modifier.align(Alignment.Center).size(46.dp))
        }
        Box(menuModifier.align(Alignment.CenterEnd)) {
            IconButton(
                onClick = { if (enabled) openDrawer() },
                modifier = Modifier.size(48.dp).background(Forest, CircleShape).border(1.dp, Outline, CircleShape),
            ) {
                Icon(Icons.Filled.Menu, stringResource(R.string.open_menu))
            }

        }
    }
}

@Composable
internal fun BackLink(onClick: () -> Unit, enabled: Boolean = true) {
    IconButton(onClick = onClick, enabled = enabled, modifier = Modifier.size(48.dp)) {
        Icon(Icons.AutoMirrored.Filled.ArrowBack, stringResource(R.string.back), Modifier.size(24.dp))
    }
}

@Composable
private fun ScanPanel(modifier: Modifier = Modifier, showMark: Boolean) {
    Box(modifier.fillMaxWidth().background(Forest), contentAlignment = Alignment.Center) {
        Canvas(Modifier.matchParentSize()) {
            val step = 14.dp.toPx()
            val dot = Sprout.copy(alpha = .24f)
            var y = step / 2
            while (y < size.height) {
                var x = step / 2
                while (x < size.width) {
                    drawCircle(dot, .8.dp.toPx(), Offset(x, y))
                    x += step
                }
                y += step
            }
        }
        if (showMark) {
            FramingCorners(Modifier.size(128.dp, 110.dp), Sprout)
            LeafMark(Modifier.size(96.dp))
        } else {
            FramingCorners(Modifier.size(41.dp, 36.dp), Sprout)
        }
    }
}

@Composable
private fun VoiceLauncher(home: Boolean, onClick: () -> Unit) {
    val description = stringResource(R.string.assistant_title)
    Box(Modifier.fillMaxSize().safeDrawingPadding().zIndex(5f), contentAlignment = Alignment.BottomCenter) {
        Box(Modifier.fillMaxWidth().height(144.dp), contentAlignment = Alignment.Center) {
            FilledIconButton(onClick = onClick, modifier = Modifier.size(if (home) 74.dp else 56.dp).semantics { contentDescription = description },
                colors = IconButtonDefaults.filledIconButtonColors(containerColor = Cream, contentColor = OnCream)) {
                VoiceMicrophone(Modifier.size(if (home) 33.dp else 27.dp))
            }
            if (home) Text(stringResource(R.string.voice_tap),
                Modifier.align(Alignment.BottomCenter).padding(horizontal = 16.dp).padding(bottom = 2.dp),
                fontSize = 17.sp, color = Cream, maxLines = 1, overflow = TextOverflow.Ellipsis)
        }
    }
}

@Composable
private fun HomeStep(label: String, symbol: Int, modifier: Modifier = Modifier, compact: Boolean = false) {
    Row(modifier.fillMaxWidth().heightIn(min = if (compact) 52.dp else 56.dp), verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(14.dp)) {
        Box(Modifier.size(if (compact) 40.dp else 44.dp).background(Color(0xffd5dfb7), CircleShape), contentAlignment = Alignment.Center) {
            if (symbol == 0) Icon(painterResource(R.drawable.canopy_v), null, Modifier.size(23.dp), tint = OnCream)
            else {
            Canvas(Modifier.size(22.dp)) {
                val ink = OnCream
                val stroke = 2.dp.toPx()
                when (symbol) {
                    0 -> {
                        drawLine(ink, Offset(size.width * .5f, size.height), Offset(size.width * .5f, size.height * .45f), stroke)
                        drawOval(ink, Offset(size.width * .08f, size.height * .1f), Size(size.width * .4f, size.height * .5f), style = Stroke(stroke))
                        drawOval(ink, Offset(size.width * .52f, 0f), Size(size.width * .4f, size.height * .5f), style = Stroke(stroke))
                    }
                    1 -> {
                        drawRoundRect(ink, Offset(0f, size.height * .21f), Size(size.width, size.height * .67f),
                            androidx.compose.ui.geometry.CornerRadius(4.dp.toPx()), style = Stroke(stroke))
                        drawCircle(ink, size.width * .18f, Offset(size.width * .5f, size.height * .54f), style = Stroke(stroke))
                        drawLine(ink, Offset(size.width * .3f, size.height * .19f), Offset(size.width * .67f, size.height * .19f), stroke)
                    }
                    else -> {
                        for ((index, height) in listOf(.35f, .65f, 1f, .65f, .35f).withIndex()) {
                            val x = size.width * (.1f + index * .2f)
                            drawLine(ink, Offset(x, size.height * (1 - height) / 2),
                                Offset(x, size.height * (1 + height) / 2), stroke, androidx.compose.ui.graphics.StrokeCap.Round)
                        }
                    }
                }
            }
            }
        }
        Text(label, Modifier.weight(1f), fontSize = if (compact) 21.sp else 23.sp, lineHeight = if (compact) 25.sp else 27.sp)
    }
}

@Composable
private fun CropHealthHome(
    progress: State<Float>, enabled: Boolean, onStart: () -> Unit, onResume: (() -> Unit)?, onLanguage: () -> Unit,
    onAssistant: (() -> Unit)?,
) {
    BoxWithConstraints(Modifier.fillMaxSize().safeDrawingPadding().then(if (enabled) Modifier else Modifier.clearAndSetSemantics {})) {
        val bodyHeight = (maxHeight - 224.dp).coerceAtLeast(380.dp)
        val compact = maxWidth < 340.dp
        val compactHeight = maxHeight < 740.dp || LocalConfiguration.current.fontScale > 1.15f
        Column(Modifier.fillMaxSize().padding(horizontal = 20.dp).padding(top = 16.dp, bottom = 132.dp)) {
            VrikshaHeader(onLanguage, onResume, enabled, Modifier.reveal(progress, .25f, .75f, rise = 5f))
            Column(Modifier.weight(1f).verticalScroll(rememberScrollState())) {
                Column(Modifier.fillMaxWidth().heightIn(min = bodyHeight), verticalArrangement = Arrangement.SpaceEvenly) {
                    Text(stringResource(R.string.crop_health_question),
                        modifier = Modifier.fillMaxWidth().padding(vertical = if (compactHeight) 6.dp else 18.dp).reveal(progress, .15f, .68f, rise = 22f),
                        fontSize = if (compact) 44.sp else 50.sp,
                        lineHeight = if (compact) 47.sp else 53.sp, fontWeight = FontWeight.Normal)
                    Column(Modifier.fillMaxWidth().reveal(progress, .25f, .85f, rise = 28f)) {
                        HomeStep(stringResource(R.string.home_step_crop), 0, compact = compactHeight)
                        Box(Modifier.padding(start = if (compactHeight) 19.dp else 21.dp).width(1.dp).height(if (compactHeight) 8.dp else 10.dp).background(Outline))
                        HomeStep(stringResource(R.string.home_step_photo), 1, compact = compactHeight)
                        Box(Modifier.padding(start = if (compactHeight) 19.dp else 21.dp).width(1.dp).height(if (compactHeight) 8.dp else 10.dp).background(Outline))
                        HomeStep(stringResource(R.string.home_step_guidance), 2, compact = compactHeight)
                    }
                    Button(onClick = onStart, enabled = enabled,
                        modifier = Modifier.fillMaxWidth().padding(top = if (compactHeight) 12.dp else 22.dp, bottom = if (compactHeight) 6.dp else 14.dp)
                            .heightIn(min = 60.dp).reveal(progress, .38f, .95f, rise = 24f),
                        colors = ButtonDefaults.buttonColors(containerColor = Cream, contentColor = OnCream),
                        shape = RoundedCornerShape(24.dp), contentPadding = PaddingValues(horizontal = 20.dp, vertical = 15.dp)) {
                        Text(stringResource(R.string.check_crop_health), Modifier.weight(1f), fontSize = 25.sp, lineHeight = 29.sp)
                        Icon(Icons.AutoMirrored.Filled.ArrowForward, null, Modifier.size(22.dp))
                    }
                }
            }
        }
    }
}

@Composable
private fun MosaicCrop(key: String, modifier: Modifier, enabled: Boolean, onSelect: (String) -> Unit) {
    val crop = crops.getValue(key)
    Card(onClick = { onSelect(key) }, enabled = enabled, modifier = modifier,
        shape = RoundedCornerShape(21.dp), border = androidx.compose.foundation.BorderStroke(1.dp, Outline),
        colors = CardDefaults.cardColors(containerColor = Forest, contentColor = Chalk)) {
        Box(Modifier.fillMaxSize()) {
            Image(painterResource(crop.image), null, Modifier.matchParentSize(), contentScale = ContentScale.Crop)
            Box(Modifier.matchParentSize().background(Brush.verticalGradient(listOf(Color.Transparent, Color(0xff102b1b).copy(alpha = .95f)))))
            Text(stringResource(crop.name), Modifier.align(Alignment.BottomStart).padding(13.dp),
                fontSize = 23.sp, lineHeight = 26.sp, fontWeight = FontWeight.SemiBold)
        }
    }
}

@Composable
private fun CropPicker(
    enabled: Boolean, onBack: () -> Unit, onLanguage: () -> Unit, onResume: (() -> Unit)?, onSelect: (String) -> Unit,
) {
    BoxWithConstraints(Modifier.fillMaxSize().safeDrawingPadding()) {
        val rowHeight = ((maxHeight - 308.dp) / 3).coerceAtLeast(132.dp)
        Column(Modifier.fillMaxSize().padding(horizontal = 20.dp).padding(top = 16.dp, bottom = 128.dp),
            verticalArrangement = Arrangement.spacedBy(18.dp)) {
            VrikshaHeader(onLanguage, onResume, enabled, onBack = onBack)
            Text(stringResource(R.string.choose_crop), fontSize = 38.sp, lineHeight = 41.sp)
            Column(Modifier.weight(1f).verticalScroll(rememberScrollState()), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                Row(Modifier.fillMaxWidth().height(rowHeight), horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                    MosaicCrop("tomato", Modifier.weight(2f), enabled, onSelect)
                    MosaicCrop("potato", Modifier.weight(1f), enabled, onSelect)
                }
                Row(Modifier.fillMaxWidth().height(rowHeight), horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                    MosaicCrop("maize", Modifier.weight(1f), enabled, onSelect)
                    MosaicCrop("pepper", Modifier.weight(2f), enabled, onSelect)
                }
                Row(Modifier.fillMaxWidth().height(rowHeight), horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                    MosaicCrop("rice", Modifier.weight(1f), enabled, onSelect)
                    MosaicCrop("chilli", Modifier.weight(1f), enabled, onSelect)
                    MosaicCrop("cassava", Modifier.weight(1f), enabled, onSelect)
                }
            }
        }
    }
}

private fun region(x: Float, y: Float, width: Float, height: Float): FloatArray {
    val left = (x - width / 2).coerceIn(0f, 1f - width)
    val top = (y - height / 2).coerceIn(0f, 1f - height)
    return floatArrayOf(left, top, left + width, top + height)
}

private fun cropPreview(photo: Bitmap, box: FloatArray): Bitmap {
    val left = (box[0] * photo.width).toInt().coerceIn(0, photo.width - 1)
    val top = (box[1] * photo.height).toInt().coerceIn(0, photo.height - 1)
    val right = kotlin.math.ceil(box[2] * photo.width).toInt().coerceIn(left + 1, photo.width)
    val bottom = kotlin.math.ceil(box[3] * photo.height).toInt().coerceIn(top + 1, photo.height)
    return Bitmap.createBitmap(photo, left, top, right - left, bottom - top)
}

@Composable
private fun ActionButton(label: String, enabled: Boolean = true, action: () -> Unit) {
    Button(onClick = action, enabled = enabled, modifier = Modifier.fillMaxWidth().heightIn(min = 54.dp), shape = RoundedCornerShape(18.dp)) {
        Text(label, fontSize = 20.sp, lineHeight = 26.sp, fontWeight = FontWeight.SemiBold)
    }
}

@Composable
private fun ResultPanel(result: CheckResult, checkedView: String?) {
    val text = LocalContext.current.resources
    val topMatch = result.ranked.firstOrNull()
    val suggestedCondition = BuildConfig.PUBLIC_APP && (result.outcome == CheckOutcome.Identified ||
        (result.outcome == CheckOutcome.Research && topMatch?.isHealthy == false))
    val heading = when (result.outcome) {
        CheckOutcome.Retake -> text.getString(R.string.take_clearer_photo)
        CheckOutcome.CropMismatch -> text.getString(R.string.check_crop)
        CheckOutcome.Identified -> text.localizedCondition(result.conditionId, result.condition ?: text.getString(R.string.check_complete))
        CheckOutcome.Research -> when {
            topMatch == null -> text.getString(R.string.check_complete)
            topMatch.isHealthy -> text.getString(R.string.healthy)
            suggestedCondition -> text.localizedCondition(topMatch.id, topMatch.name)
            else -> text.getString(R.string.possible_condition, text.localizedCondition(topMatch.id, topMatch.name).replaceFirstChar(Char::lowercase))
        }
        CheckOutcome.PhotoPassed -> text.getString(R.string.photo_passed)
        CheckOutcome.Uncertain -> text.getString(R.string.condition_uncertain)
        CheckOutcome.Unavailable -> text.getString(R.string.result_unavailable)
        CheckOutcome.SelectionRequired -> text.getString(R.string.select_leaf)
        CheckOutcome.ClassificationUnavailable -> text.getString(R.string.classification_unavailable)
    }
    Column(
        Modifier.fillMaxWidth().background(Forest, PanelShape).border(1.dp, Outline, PanelShape).padding(20.dp),
        verticalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        if (suggestedCondition) Text(stringResource(R.string.possible_condition_label), color = Sprout, fontWeight = FontWeight.SemiBold)
        Text(heading, fontSize = 29.sp, lineHeight = 34.sp, fontWeight = FontWeight.Bold)
        if (checkedView != null) Text(checkedView, color = Sage)
        if (result.ranked.size > 1) {
            Text(text.getString(R.string.other_matches), color = Sage)
            result.ranked.drop(1).forEach { match ->
                val label = if (match.isHealthy) text.getString(R.string.healthy) else text.localizedCondition(match.id, match.name)
                Text(label, color = Chalk, style = MaterialTheme.typography.titleMedium)
            }
        }
        if (result.detail.isNotBlank()) Text(text.localizedDetail(result), color = Sage, style = MaterialTheme.typography.bodyLarge)
        result.modelVersion?.let { Text(text.getString(R.string.model_version, it), color = Sage, style = MaterialTheme.typography.bodySmall) }
    }
}

@Composable
private fun CarePanel(guide: ConditionCare) {
    val text = LocalContext.current.resources
    var expanded by rememberSaveable { mutableStateOf(false) }
    Column(
        Modifier.fillMaxWidth().background(Forest, PanelShape).border(1.dp, Outline, PanelShape)
            .padding(horizontal = 16.dp, vertical = 4.dp),
    ) {
        TextButton(
            onClick = { expanded = !expanded },
            modifier = Modifier.fillMaxWidth().heightIn(min = 48.dp)
                .semantics { stateDescription = if (expanded) text.getString(R.string.expanded) else text.getString(R.string.collapsed) },
            contentPadding = PaddingValues(horizontal = 4.dp, vertical = 8.dp),
        ) {
            Text(
                text.getString(R.string.care_heading), modifier = Modifier.weight(1f),
                style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.SemiBold,
            )
            Icon(Icons.Filled.KeyboardArrowDown, null, Modifier.rotate(if (expanded) 180f else 0f))
        }
        if (expanded) {
            Column(
                Modifier.padding(horizontal = 4.dp),
                verticalArrangement = Arrangement.spacedBy(10.dp),
            ) {
                guide.steps.forEach { step ->
                    Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                        Text("•", color = Sprout)
                        Text(text.getString(step), style = MaterialTheme.typography.bodyLarge)
                    }
                }
            }
        }
    }
}

@Composable
private fun FramingCorners(modifier: Modifier, color: Color) {
    Canvas(modifier) {
        val length = minOf(24.dp.toPx(), minOf(size.width, size.height) * .24f)
        val stroke = 2.dp.toPx()
        for (x in listOf(0f, size.width)) for (y in listOf(0f, size.height)) {
            drawLine(color, Offset(x, y), Offset(x + if (x == 0f) length else -length, y), stroke)
            drawLine(color, Offset(x, y), Offset(x, y + if (y == 0f) length else -length), stroke)
        }
    }
}

@Composable
private fun CameraScreen(reading: Boolean, loadError: String, closeup: Boolean, back: () -> Unit,
    onLanguage: () -> Unit, onResume: (() -> Unit)?, onPhoto: (File) -> Unit) {
    val context = LocalContext.current
    val text = context.resources
    val owner = LocalLifecycleOwner.current
    val executor = remember { ContextCompat.getMainExecutor(context) }
    val previewView = remember {
        PreviewView(context).apply {
            scaleType = PreviewView.ScaleType.FILL_CENTER
            implementationMode = PreviewView.ImplementationMode.COMPATIBLE
        }
    }
    var capture by remember { mutableStateOf<ImageCapture?>(null) }
    var previewReady by remember { mutableStateOf(false) }
    var takingPhoto by remember { mutableStateOf(false) }
    var error by remember { mutableStateOf("") }
    DisposableEffect(owner) {
        val pending = ProcessCameraProvider.getInstance(context)
        val streamObserver = Observer<PreviewView.StreamState> { state ->
            previewReady = state == PreviewView.StreamState.STREAMING
        }
        previewView.previewStreamState.observe(owner, streamObserver)
        var disposed = false
        var provider: ProcessCameraProvider? = null
        pending.addListener({
            if (!disposed) {
                try {
                    val ready = pending.get()
                    val preview = Preview.Builder().build().also { it.surfaceProvider = previewView.surfaceProvider }
                    val still = ImageCapture.Builder().setCaptureMode(ImageCapture.CAPTURE_MODE_MAXIMIZE_QUALITY).build()
                    ready.bindToLifecycle(owner, CameraSelector.DEFAULT_BACK_CAMERA, preview, still)
                    provider = ready
                    capture = still
                } catch (_: Exception) {
                    error = text.getString(R.string.camera_unavailable)
                }
            }
        }, executor)
        onDispose {
            disposed = true
            previewView.previewStreamState.removeObserver(streamObserver)
            provider?.unbindAll()
        }
    }
    Column(Modifier.fillMaxSize().safeDrawingPadding().padding(horizontal = 20.dp).padding(top = 16.dp, bottom = 128.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
        VrikshaHeader(onLanguage, onResume, enabled = !reading && !takingPhoto, onBack = back)
        Text(if (closeup) text.getString(R.string.take_closeup) else text.getString(R.string.take_leaf_photo), fontSize = 25.sp, fontWeight = FontWeight.Bold)
        Box(Modifier.weight(1f).fillMaxWidth().clip(PanelShape).background(Forest)) {
            AndroidView(factory = { previewView }, modifier = Modifier.fillMaxSize())
            FramingCorners(Modifier.matchParentSize().padding(32.dp), Sprout)
        }
        Text(error.ifEmpty { loadError }.ifEmpty {
            if (closeup) text.getString(R.string.capture_same_leaf) else text.getString(R.string.capture_focus)
        }, color = Sage)
        ActionButton(text.getString(R.string.capture_photo), previewReady && capture != null && !reading && !takingPhoto) {
            val still = capture ?: return@ActionButton
            val destination = try {
                File.createTempFile("leaf-", ".jpg", context.cacheDir)
            } catch (_: Exception) {
                error = text.getString(R.string.camera_save_error)
                return@ActionButton
            }
            still.targetRotation = previewView.display.rotation
            takingPhoto = true
            error = ""
            still.takePicture(ImageCapture.OutputFileOptions.Builder(destination).build(), executor, object : ImageCapture.OnImageSavedCallback {
                override fun onImageSaved(output: ImageCapture.OutputFileResults) {
                    takingPhoto = false
                    if (owner.lifecycle.currentState == androidx.lifecycle.Lifecycle.State.DESTROYED) destination.delete()
                    else onPhoto(destination)
                }
                override fun onError(exception: ImageCaptureException) {
                    destination.delete()
                    takingPhoto = false
                    error = text.getString(R.string.capture_error)
                }
            })
        }
        Spacer(Modifier.height(4.dp))
    }
}

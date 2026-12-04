package ai.vriksha.mobile

import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.CubicBezierEasing
import androidx.compose.animation.core.tween
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.derivedStateOf
import androidx.compose.runtime.getValue
import androidx.compose.runtime.key
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.unit.dp

@Composable
internal fun PageEntrance(route: String, backwards: Boolean, blocked: Boolean = false, content: @Composable () -> Unit) {
    key(route) {
        val progress = remember { Animatable(0f) }
        val settled by remember { derivedStateOf { progress.value == 1f } }
        LaunchedEffect(Unit) {
            progress.animateTo(1f, tween(520, easing = CubicBezierEasing(.2f, .8f, .2f, 1f)))
        }
        Box(Modifier.fillMaxSize().graphicsLayer {
            val value = progress.value
            translationX = (if (backwards) -46.dp else 46.dp).toPx() * (1f - value)
            alpha = (value / .55f).coerceIn(0f, 1f)
        }.then(if (settled && !blocked) Modifier else Modifier.clearAndSetSemantics {})) { content() }
    }
}

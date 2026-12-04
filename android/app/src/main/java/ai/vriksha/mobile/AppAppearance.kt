package ai.vriksha.mobile

import androidx.compose.foundation.Image
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.material3.Typography
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.text.font.Font
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.PathMeasure
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.scale

internal val VrikshaFont = FontFamily(
    Font(R.font.cormorant_upright_regular, FontWeight.Normal),
    Font(R.font.cormorant_upright_semibold, FontWeight.SemiBold),
)

internal fun vrikshaTypography(): Typography {
    val base = Typography()
    return Typography(
        displayLarge = base.displayLarge.copy(fontFamily = VrikshaFont),
        displayMedium = base.displayMedium.copy(fontFamily = VrikshaFont),
        displaySmall = base.displaySmall.copy(fontFamily = VrikshaFont),
        headlineLarge = base.headlineLarge.copy(fontFamily = VrikshaFont),
        headlineMedium = base.headlineMedium.copy(fontFamily = VrikshaFont),
        headlineSmall = base.headlineSmall.copy(fontFamily = VrikshaFont),
        titleLarge = base.titleLarge.copy(fontFamily = VrikshaFont),
        titleMedium = base.titleMedium.copy(fontFamily = VrikshaFont),
        titleSmall = base.titleSmall.copy(fontFamily = VrikshaFont),
        bodyLarge = base.bodyLarge.copy(fontFamily = VrikshaFont),
        bodyMedium = base.bodyMedium.copy(fontFamily = VrikshaFont),
        bodySmall = base.bodySmall.copy(fontFamily = VrikshaFont),
        labelLarge = base.labelLarge.copy(fontFamily = VrikshaFont),
        labelMedium = base.labelMedium.copy(fontFamily = VrikshaFont),
        labelSmall = base.labelSmall.copy(fontFamily = VrikshaFont),
    )
}

@Composable
internal fun FrostedLeafBackground() {
    Image(
        painterResource(R.drawable.frosted_leaf_lines), null,
        Modifier.fillMaxSize(), contentScale = ContentScale.Crop,
    )
}

@Composable
internal fun LeafMark(modifier: Modifier, stems: Float = 1f, leaves: Float = 1f) {
    val paths = remember {
        listOf(
            Path().apply {
                moveTo(54f, 108f)
                cubicTo(52f, 101f, 51f, 96f, 53f, 87f)
                cubicTo(53f, 80f, 56f, 73f, 63f, 67f)
                cubicTo(75f, 51f, 91f, 45f, 101f, 34f)
            },
            Path().apply {
                moveTo(54f, 108f)
                cubicTo(53f, 92f, 48f, 76f, 46f, 60f)
                cubicTo(44f, 50f, 37f, 41f, 31f, 35f)
            },
            Path().apply { moveTo(49f, 86f); cubicTo(31f, 82f, 21f, 68f, 20f, 51f); cubicTo(19f, 36f, 19f, 27f, 10f, 19f); cubicTo(30f, 19f, 45f, 25f, 55f, 40f); cubicTo(49f, 46f, 46f, 52f, 46f, 60f) },
            Path().apply { moveTo(60f, 87f); cubicTo(92f, 86f, 116f, 66f, 117f, 40f); cubicTo(118f, 30f, 116f, 20f, 112f, 9f); cubicTo(106f, 26f, 90f, 26f, 75f, 34f); cubicTo(55f, 43f, 46f, 64f, 49f, 84f) },
        ).map { path -> PathMeasure().apply { setPath(path, false) } }
    }
    Canvas(modifier) {
        scale(size.width / 128f, size.height / 128f, androidx.compose.ui.geometry.Offset.Zero) {
            for ((index, measure) in paths.withIndex()) {
                val progress = (if (index < 2) stems else leaves).coerceIn(0f, 1f)
                if (progress == 0f) continue
                val visible = Path()
                measure.getSegment(0f, measure.length * progress, visible)
                drawPath(visible, Color(0xffddecad), style = Stroke(
                    5f, cap = androidx.compose.ui.graphics.StrokeCap.Round,
                    join = androidx.compose.ui.graphics.StrokeJoin.Round,
                ))
            }
        }
    }
}

package ai.vriksha.mobile

import androidx.activity.compose.BackHandler
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.slideInHorizontally
import androidx.compose.animation.slideOutHorizontally
import androidx.compose.animation.core.tween
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.Refresh
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.paneTitle
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.zIndex
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll

internal val LocalOpenAppDrawer = staticCompositionLocalOf<() -> Unit> { {} }

@Composable
internal fun SecondaryCapsule(label: String, kind: Int = 0, enabled: Boolean = true, modifier: Modifier = Modifier.fillMaxWidth(), onClick: () -> Unit) {
    FilledTonalButton(onClick, enabled = enabled, modifier = modifier.heightIn(min = 56.dp),
        shape = CircleShape, colors = ButtonDefaults.filledTonalButtonColors(
            containerColor = Color(0xff3a5742), contentColor = Color(0xfff1eddd)),
        contentPadding = PaddingValues(start = 7.dp, top = 7.dp, end = 14.dp, bottom = 7.dp)) {
        Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(9.dp)) {
            Box(Modifier.size(36.dp).background(Color(0xffe6e9ce).copy(alpha = if (enabled) 1f else .38f), CircleShape),
                contentAlignment = Alignment.Center) {
            if (kind == 6) Icon(Icons.Filled.Refresh, null, Modifier.size(22.dp), tint = Color(0xff29442f))
            else Canvas(Modifier.size(21.dp)) {
                val ink = Color(0xff29442f); val pen = Stroke(1.8.dp.toPx())
                when(kind) {
                    0 -> {
                        val l = size.width * .3f
                        for(x in listOf(0f,size.width)) for(y in listOf(0f,size.height)) {
                            drawLine(ink,Offset(x,y),Offset(x+if(x==0f) l else -l,y),pen.width)
                            drawLine(ink,Offset(x,y),Offset(x,y+if(y==0f) l else -l),pen.width)
                        }
                    }
                    1 -> {
                        drawRect(ink,Offset(0f,size.height*.2f),Size(size.width,size.height*.65f),style=pen)
                        drawCircle(ink,size.width*.2f,Offset(size.width*.5f,size.height*.52f),style=pen)
                    }
                    2 -> {
                        drawRect(ink,Offset(size.width*.2f,0f),Size(size.width*.8f,size.height*.8f),style=pen)
                        drawLine(ink,Offset(0f,size.height*.2f),Offset(0f,size.height),pen.width)
                        drawLine(ink,Offset(0f,size.height),Offset(size.width*.8f,size.height),pen.width)
                    }
                    4 -> {
                        drawLine(ink,Offset(size.width,size.height*.5f),Offset(0f,size.height*.5f),pen.width)
                        drawLine(ink,Offset(0f,size.height*.5f),Offset(size.width*.4f,size.height*.1f),pen.width)
                        drawLine(ink,Offset(0f,size.height*.5f),Offset(size.width*.4f,size.height*.9f),pen.width)
                    }
                    5 -> {
                        drawLine(ink,Offset(size.width*.5f,0f),Offset(size.width*.5f,size.height*.65f),pen.width)
                        drawLine(ink,Offset(size.width*.22f,size.height*.4f),Offset(size.width*.5f,size.height*.68f),pen.width)
                        drawLine(ink,Offset(size.width*.78f,size.height*.4f),Offset(size.width*.5f,size.height*.68f),pen.width)
                        drawLine(ink,Offset(0f,size.height*.7f),Offset(0f,size.height),pen.width)
                        drawLine(ink,Offset(0f,size.height),Offset(size.width,size.height),pen.width)
                        drawLine(ink,Offset(size.width,size.height),Offset(size.width,size.height*.7f),pen.width)
                    }
                    7 -> {
                        drawLine(ink,Offset(0f,0f),Offset(size.width,size.height),pen.width)
                        drawLine(ink,Offset(size.width,0f),Offset(0f,size.height),pen.width)
                    }
                    else -> {
                        drawCircle(ink,size.width*.3f,Offset(size.width*.4f,size.height*.4f),style=pen)
                        drawLine(ink,Offset(size.width*.62f,size.height*.62f),Offset(size.width,size.height),pen.width)
                        drawLine(ink,Offset(size.width*.25f,size.height*.4f),Offset(size.width*.55f,size.height*.4f),pen.width)
                        drawLine(ink,Offset(size.width*.4f,size.height*.25f),Offset(size.width*.4f,size.height*.55f),pen.width)
                    }
                }
            }
            }
            Text(label, modifier = Modifier.weight(1f), style = MaterialTheme.typography.titleMedium,
                fontSize = 18.sp, lineHeight = 24.sp)
        }
    }
}

@Composable
internal fun RightAppDrawer(open: Boolean, onClose: () -> Unit, onHome: (() -> Unit)?,
    onLanguage: () -> Unit, onResume: (() -> Unit)?) {
    BackHandler(open, onClose)
    val title = stringResource(R.string.open_menu)
    Box(Modifier.fillMaxSize().zIndex(30f)) {
        AnimatedVisibility(open, enter = fadeIn(tween(250)), exit = fadeOut(tween(250))) {
            Box(Modifier.fillMaxSize().background(Color.Black.copy(alpha=.42f)).clickable(onClick=onClose))
        }
        AnimatedVisibility(open, Modifier.align(Alignment.CenterEnd),
            enter = slideInHorizontally(tween(380)) { it }, exit = slideOutHorizontally(tween(300)) { it }) {
            Surface(Modifier.fillMaxHeight().fillMaxWidth(.86f).widthIn(max=360.dp)
                .semantics { paneTitle = title }, shadowElevation=24.dp,
                shape=RoundedCornerShape(topStart=28.dp,bottomStart=28.dp), color=Color(0xff183528)) {
                Box {
                    FrostedLeafBackground()
                    Box(Modifier.matchParentSize().background(Color(0xff344b3a).copy(alpha=.28f)))
                    Column(Modifier.fillMaxSize().safeDrawingPadding().verticalScroll(rememberScrollState()).padding(22.dp),
                        verticalArrangement=Arrangement.spacedBy(16.dp)) {
                        Row(Modifier.fillMaxWidth(), verticalAlignment=Alignment.CenterVertically,
                            horizontalArrangement=Arrangement.SpaceBetween) {
                            LeafMark(Modifier.size(48.dp))
                            IconButton(onClick=onClose) {
                                Icon(Icons.Filled.Close,stringResource(R.string.drawer_close))
                            }
                        }
                        Spacer(Modifier.height(20.dp))
                        onHome?.let { home ->
                            TextButton(onClick={onClose();home()},modifier=Modifier.fillMaxWidth().heightIn(min=56.dp)) {
                                Text(stringResource(R.string.nav_home),Modifier.fillMaxWidth(),style=MaterialTheme.typography.titleLarge)
                            }
                            HorizontalDivider(color=Color(0xff627660).copy(alpha=.6f))
                        }
                        TextButton(onClick={onClose();onLanguage()},modifier=Modifier.fillMaxWidth().heightIn(min=56.dp)) {
                            Text(stringResource(R.string.change_language),Modifier.fillMaxWidth(),style=MaterialTheme.typography.titleLarge)
                        }
                        HorizontalDivider(color=Color(0xff627660).copy(alpha=.6f))
                        TextButton(onClick={onClose();onResume?.invoke()},enabled=onResume!=null,
                            modifier=Modifier.fillMaxWidth().heightIn(min=56.dp)) {
                            Text(stringResource(R.string.resume_saved_check),Modifier.fillMaxWidth(),style=MaterialTheme.typography.titleLarge)
                        }
                    }
                }
            }
        }
    }
}

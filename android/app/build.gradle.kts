plugins {
    id("com.android.application") version "8.8.2"
    id("org.jetbrains.kotlin.android") version "2.1.10"
    id("org.jetbrains.kotlin.plugin.compose") version "2.1.10"
}

val endpoint = providers.gradleProperty("vrikshaEndpoint").orElse("").get()
val leafStudy = providers.gradleProperty("vrikshaLeafStudy").orElse("false").get() == "true"
val researchApp = providers.gradleProperty("vrikshaResearch").orElse("false").get() == "true"
val publicApp = providers.gradleProperty("vrikshaPublic").orElse("false").get() == "true"
val assistantEndpoint = providers.gradleProperty("vrikshaAssistantEndpoint").orElse("").get()
val assistantDebugPort = providers.gradleProperty("vrikshaAssistantDebugPort").orElse("").get()
require(endpoint.isEmpty() || endpoint.matches(Regex("https://[a-zA-Z0-9.:-]+(?:/[a-zA-Z0-9./_-]*)?"))) {
    "Set vrikshaEndpoint to an HTTPS URL. Debug uses the local pilot by default."
}
require(!leafStudy || endpoint.isEmpty()) { "Build the leaf study with the local endpoint." }
require(!leafStudy || !researchApp) { "Choose the leaf study or the research app." }
require(!publicApp || (endpoint.isNotEmpty() && !leafStudy && !researchApp)) {
    "The public photo-check app requires an HTTPS endpoint and its own build."
}
require(assistantEndpoint.isEmpty() || (publicApp && assistantEndpoint.matches(
    Regex("https://[a-zA-Z0-9.-]+(?::[0-9]+)?(?:/[a-zA-Z0-9./_-]*)?")
))) { "The assistant tester build requires the public photo-check build and a separate HTTPS endpoint." }
require(assistantDebugPort.isEmpty() || (publicApp && assistantEndpoint.isEmpty() &&
    (assistantDebugPort.toIntOrNull() ?: 0) in 1..65535)
) { "Set a valid loopback port for the assistant debug build." }

android {
    namespace = "ai.vriksha.mobile"
    compileSdk = 35
    defaultConfig {
        applicationId = "ai.vriksha.mobile"
        minSdk = 28
        targetSdk = 35
        versionCode = if (publicApp) 26 else 6
        versionName = if (assistantEndpoint.isNotEmpty()) "0.12.7-assistant" else if (publicApp) "0.12.7" else "0.6.0"
        manifestPlaceholders["appLabel"] = "vriksha.ai"
        buildConfigField("String", "PHOTO_ENDPOINT", "\"$endpoint\"")
        buildConfigField("String", "ASSISTANT_ENDPOINT", "\"$assistantEndpoint\"")
        buildConfigField("boolean", "LEAF_STUDY", "false")
        buildConfigField("boolean", "RESEARCH_APP", "false")
        buildConfigField("boolean", "PUBLIC_APP", publicApp.toString())
    }
    buildFeatures {
        compose = true
        buildConfig = true
    }
    buildTypes {
        debug {
            val debugEndpoint = endpoint.ifEmpty { "http://127.0.0.1:8877" }
            buildConfigField("String", "PHOTO_ENDPOINT", "\"$debugEndpoint\"")
            if (assistantDebugPort.isNotEmpty()) {
                buildConfigField("String", "ASSISTANT_ENDPOINT", "\"http://127.0.0.1:$assistantDebugPort\"")
                versionNameSuffix = "-assistant-local"
            }
            if (leafStudy) {
                applicationIdSuffix = ".leafstudy"
                buildConfigField("boolean", "LEAF_STUDY", "true")
                manifestPlaceholders["appLabel"] = "Vriksha Leaf Study"
            }
            if (researchApp) {
                applicationIdSuffix = ".research"
                versionNameSuffix = "-research"
                buildConfigField("boolean", "RESEARCH_APP", "true")
                manifestPlaceholders["appLabel"] = "Vriksha Research"
            }
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
}

kotlin { jvmToolchain(17) }

dependencies {
    implementation(platform("androidx.compose:compose-bom:2025.02.00"))
    implementation("androidx.activity:activity-compose:1.10.1")
    implementation("androidx.appcompat:appcompat:1.7.1")
    implementation("androidx.compose.foundation:foundation")
    implementation("androidx.compose.material3:material3")
    implementation("androidx.compose.material:material-icons-core")
    implementation("androidx.lifecycle:lifecycle-runtime-compose:2.8.7")
    implementation("androidx.camera:camera-camera2:1.4.1")
    implementation("androidx.camera:camera-lifecycle:1.4.1")
    implementation("androidx.camera:camera-view:1.4.1")
}

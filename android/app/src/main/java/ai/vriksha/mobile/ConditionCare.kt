package ai.vriksha.mobile

internal data class ConditionCare(
    val source: Int,
    val sourceUrl: String,
    val steps: List<Int>,
)

private const val EarlyBlightGuide =
    "https://extension.umn.edu/agriculture/specialty-crops/vegetable-farming/disease-management/early-blight-in-tomato-and-potato"
private const val LateBlightGuide =
    "https://extension.umn.edu/agriculture/specialty-crops/vegetable-farming/disease-management/late-blight"

private val pepperBacterialSpot = ConditionCare(
    R.string.source_maryland,
    "https://extension.umd.edu/resource/bacterial-leaf-spot-peppers",
    listOf(
        R.string.care_pepper_bacterial_1,
        R.string.care_pepper_bacterial_2,
        R.string.care_pepper_bacterial_3,
    ),
)

private val pepperPowderyMildew = ConditionCare(
    R.string.source_uc_ipm,
    "https://ipm.ucanr.edu/agriculture/peppers/powdery-mildew/",
    listOf(R.string.care_pepper_powdery_1, R.string.care_pepper_powdery_2, R.string.care_pepper_powdery_3),
)

private const val CassavaGuide = "https://www.iita.org/wp-content/uploads/2016/06/Starting_a_cassava_farm.pdf"

internal val conditionCare = mapOf(
    "Tomato___Bacterial_spot" to ConditionCare(
        R.string.source_uc_ipm,
        "https://ipm.ucanr.edu/agriculture/tomato/bacterial-spot/",
        listOf(
            R.string.care_tomato_bacterial_1,
            R.string.care_tomato_bacterial_2,
            R.string.care_tomato_bacterial_3,
        ),
    ),
    "Tomato___Early_blight" to ConditionCare(
        R.string.source_minnesota, EarlyBlightGuide,
        listOf(
            R.string.care_tomato_early_1,
            R.string.care_tomato_early_2,
            R.string.care_tomato_early_3,
        ),
    ),
    "Tomato___Late_blight" to ConditionCare(
        R.string.source_minnesota, LateBlightGuide,
        listOf(
            R.string.care_tomato_late_1,
            R.string.care_tomato_late_2,
            R.string.care_tomato_late_3,
        ),
    ),
    "Tomato___Leaf_Mold" to ConditionCare(
        R.string.source_minnesota,
        "https://extension.umn.edu/agriculture/specialty-crops/vegetable-farming/disease-management/tomato-leaf-mold",
        listOf(
            R.string.care_tomato_mold_1,
            R.string.care_tomato_mold_2,
            R.string.care_tomato_mold_3,
        ),
    ),
    "Tomato___Septoria_leaf_spot" to ConditionCare(
        R.string.source_nc_state,
        "https://content.ces.ncsu.edu/septoria-leaf-spot-of-tomato",
        listOf(
            R.string.care_tomato_septoria_1,
            R.string.care_tomato_septoria_2,
            R.string.care_tomato_septoria_3,
        ),
    ),
    "Tomato___Spider_mites Two-spotted_spider_mite" to ConditionCare(
        R.string.source_uc_ipm,
        "https://ipm.ucanr.edu/home-and-landscape/spider-mites/",
        listOf(
            R.string.care_tomato_mites_1,
            R.string.care_tomato_mites_2,
            R.string.care_tomato_mites_3,
        ),
    ),
    "Tomato___Target_Spot" to ConditionCare(
        R.string.source_florida,
        "https://edis.ifas.ufl.edu/publication/PP351",
        listOf(
            R.string.care_tomato_target_1,
            R.string.care_tomato_target_2,
            R.string.care_tomato_target_3,
        ),
    ),
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus" to ConditionCare(
        R.string.source_uc_ipm,
        "https://ipm.ucanr.edu/agriculture/tomato/tomato-yellow-leaf-curl/",
        listOf(
            R.string.care_tomato_curl_1,
            R.string.care_tomato_curl_2,
            R.string.care_tomato_curl_3,
        ),
    ),
    "Tomato___Tomato_mosaic_virus" to ConditionCare(
        R.string.source_minnesota,
        "https://extension.umn.edu/agriculture/specialty-crops/vegetable-farming/disease-management/tomato-viruses",
        listOf(
            R.string.care_tomato_mosaic_1,
            R.string.care_tomato_mosaic_2,
            R.string.care_tomato_mosaic_3,
        ),
    ),
    "Potato___Early_blight" to ConditionCare(
        R.string.source_minnesota, EarlyBlightGuide,
        listOf(
            R.string.care_potato_early_1,
            R.string.care_potato_early_2,
            R.string.care_potato_early_3,
        ),
    ),
    "Potato___Late_blight" to ConditionCare(
        R.string.source_minnesota, LateBlightGuide,
        listOf(
            R.string.care_potato_late_1,
            R.string.care_potato_late_2,
            R.string.care_potato_late_3,
        ),
    ),
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot" to ConditionCare(
        R.string.source_minnesota,
        "https://extension.umn.edu/agriculture/crop-production/corn/gray-leaf-spot-on-corn",
        listOf(
            R.string.care_maize_gray_1,
            R.string.care_maize_gray_2,
            R.string.care_maize_gray_3,
        ),
    ),
    "Corn_(maize)___Common_rust_" to ConditionCare(
        R.string.source_minnesota,
        "https://extension.umn.edu/agriculture/crop-production/corn/common-rust-on-corn",
        listOf(
            R.string.care_maize_rust_1,
            R.string.care_maize_rust_2,
            R.string.care_maize_rust_3,
        ),
    ),
    "Corn_(maize)___Northern_Leaf_Blight" to ConditionCare(
        R.string.source_purdue,
        "https://www.extension.purdue.edu/extmedia/BP/BP-84-W.pdf",
        listOf(
            R.string.care_maize_northern_1,
            R.string.care_maize_northern_2,
            R.string.care_maize_northern_3,
        ),
    ),
    "rice___bacterial_leaf_blight" to ConditionCare(
        R.string.source_india,
        "https://www.pib.gov.in/PressReleasePage.aspx?PRID=2305956&lang=2&reg=48",
        listOf(
            R.string.care_rice_bacterial_1,
            R.string.care_rice_bacterial_2,
            R.string.care_rice_bacterial_3,
        ),
    ),
    "rice___brown_spot" to ConditionCare(
        R.string.source_irri,
        "https://keyserver.lucidcentral.org/key-server/data/0e090d01-0209-460e-810c-0d060708030c/media/Html/Brown_spot.htm",
        listOf(
            R.string.care_rice_brown_1,
            R.string.care_rice_brown_2,
            R.string.care_rice_brown_3,
        ),
    ),
    "rice___leaf_blast" to ConditionCare(
        R.string.source_irri,
        "https://keyserver.lucidcentral.org/key-server/data/0e090d01-0209-460e-810c-0d060708030c/media/Html/Blast_(Leaf_and_Collar).htm",
        listOf(
            R.string.care_rice_blast_1,
            R.string.care_rice_blast_2,
            R.string.care_rice_blast_3,
        ),
    ),
    "pepper___bacterial_spot" to pepperBacterialSpot,
    "Pepper,_bell___Bacterial_spot" to pepperBacterialSpot,
    "pepper___frogeye_leaf_spot" to ConditionCare(
        R.string.source_nc_state,
        "https://content.ces.ncsu.edu/cercospora-leaf-spot-frogeye-leaf-spot-on-pepper",
        listOf(
            R.string.care_pepper_frogeye_1,
            R.string.care_pepper_frogeye_2,
            R.string.care_pepper_frogeye_3,
        ),
    ),
    "pepper___powdery_mildew" to pepperPowderyMildew,
    "chilli___powdery_mildew" to pepperPowderyMildew,
    "cassava___cassava_bacterial_blight" to ConditionCare(
        R.string.source_iita, CassavaGuide,
        listOf(R.string.care_cassava_clean_cuttings, R.string.care_cassava_clean_tools),
    ),
    "cassava___cassava_mosaic_disease" to ConditionCare(
        R.string.source_iita, CassavaGuide,
        listOf(R.string.care_cassava_clean_cuttings, R.string.care_cassava_resistant),
    ),
)

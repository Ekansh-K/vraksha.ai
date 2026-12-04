# Vriksha Android pilot

One APK installs as `vriksha.ai` (`ai.vriksha.mobile`) on Android 9 or later. Start physical testing on Android 11 or later. The Leaf lens app keeps one private draft with an original photo, an optional close-up, the selected crop, and the original leaf selection.

## Build and install

Use JDK 17 and Android SDK 35. Run these commands from the repository root on Windows.

```powershell
$env:ANDROID_HOME = Join-Path $env:LOCALAPPDATA 'Android/Sdk'
./android/gradlew.bat -p android :app:assembleDebug :app:lintDebug
$apk = 'android/app/build/outputs/apk/debug/app-debug.apk'
$adb = Join-Path $env:ANDROID_HOME 'platform-tools/adb.exe'
& $adb devices -l
$serial = 'emulator-5554' # Replace with the phone's serial for USB testing.
& $adb -s $serial install -r $apk
& $adb -s $serial shell am start -n ai.vriksha.mobile/.MainActivity
```

Use the same signing key to upgrade an existing `ai.vriksha.mobile` install and keep its draft. If a phone still has the older **vriksha.ai Study** app, export any draft you want to keep from that app before removing it. The two package IDs have separate private storage.

## Capture on a phone away from the laptop

1. Transfer the signed pilot APK to the phone through a private channel and open it in Files. If Android asks, allow APK installs for the app opening the file. You can turn that permission off after installing.
2. Tap **Check crop health**, then pick Tomato, Potato, Maize, Bell pepper, Rice, Chilli, or Cassava. Take a field photo or choose one from the gallery. Tap the leaf to check and adjust **Leaf area** if needed. Use **Change crop** to correct the selection before checking. To reopen the previous draft, use **Resume saved check** on the start screen.
3. Tap **Add a close-up** and photograph the same leaf. Use **Original** and **Close-up** to review the pair. Retaking or replacing the close-up keeps the original and its selection. Changing the original starts a new pair.
4. Tap **Save both photos** and choose a location in Files. For an original only, use **Save photo and selection**. Before starting another pair or clearing the draft, make sure the ZIP opens and contains the files you expect.

Capture, gallery import, selection, and ZIP export work offline. A ZIP contains orientation-corrected JPEGs and `selection.json` with the crop choice, original selection, and SHA-256 of each JPEG. Keep the camera's full-resolution original separately if the study needs it. See the [field-photo study and input format](../vriksha/field-photo-pilot.md).

The [crop card artwork](app/src/main/res/drawable-nodpi) was made with the built-in image generator. The prompts called for photorealistic 4:3 crop thumbnails with a centered subject, diffused daylight, natural texture, a soft sage-green background, and no text or borders. The original prompts depicted vine-grown red tomatoes, potatoes with potato leaflets, a partially husked maize ear, and a green bell pepper on the plant. The additional prompts depicted golden paddy panicles on stalks with narrow rice blades, slender red Indian chilli peppers on the plant, and brown cassava roots with a pale cut face and a palmately lobed leaf. The additional files are `crop_rice.webp`, `crop_chilli.webp`, and `crop_cassava.webp`.

## Check photos on AWS

The Canopy V logo settles into the header as the language picker appears. Select a language to open the Field Console home. Tap **Check crop health** to see the crop photo cards. The top-right menu offers **Change language** and **Resume saved check** when a draft exists. The motion follows Android's animation setting.

Choose a crop, then take or upload a leaf photo. Tomato, potato, maize, rice, bell pepper, chilli, and cassava can show a possible condition and an expandable **What you can do** guide. The app asks for a clearer photo when it needs more detail and shows **Condition uncertain** when it cannot offer a match. The app connects to AWS over Wi-Fi or mobile data without an access code. [Hosted classification](../vriksha/cpu-service.md#seven-crop-build)

Review the photo, then tap **Check photo**. When a tomato photo has several or unclear leaf areas, drag the frame corners around one leaf and tap **Check photo** again. You can also tap **Frame a leaf** to mark an area yourself. A blurry photo asks for a retake, and a condition result shows the match and care guide without repeating the photo.

Build this APK with `-PvrikshaPublic=true` and `-PvrikshaEndpoint=https://PILOT_HOST`. For a UI update, increase the version code and sign the new APK with the same key. The package ID is `ai.vriksha.mobile`.

### Assistant tester build

Build with `-PvrikshaPublic=true -PvrikshaEndpoint=https://PHOTO_HOST -PvrikshaAssistantEndpoint=https://ASSISTANT_HOST`. Sign with the same key as the installed APK to keep its draft and language settings. The assistant uses a separate tester code, requested on the first online action. [Assistant deployment](../infra/aws/assistant/README.md)

Tap **Assistant** on the home screen and select **How do I upload a photo?** to try the offline help. Type or say **Open crop check** to open the crop picker. After a check, use **Ask a follow-up** or open **What you can do** and tap **Listen** when a guide is available.

For local QA, replace `-PvrikshaAssistantEndpoint` with `-PvrikshaAssistantDebugPort=8878` and use `adb reverse tcp:8878 tcp:8878` with a compatible stub backend. The loopback port works only in debug builds.

### Private pilot

Build the signed pilot with `-PvrikshaEndpoint=https://PILOT_HOST`, using the Lambda HTTPS base URL. On the phone, tap **Check photo** and enter your tester access code. The app keeps the code in memory for the current session. An expired or rejected code prompts you to enter another when you tap **Retry check**.

**Photo passed quality checks** means the photo-check pilot accepted the image. **Take a clearer photo** gives a reason and opens the camera for the same view. A future qualified service can return **Condition uncertain**. A condition name requires a qualified response with a policy version and a condition for the selected crop. If the service is busy, the app keeps the draft and offers **Retry check**.

Rice, Chilli, and Cassava use the API's photo-quality check without a classification hint. The selected crop stays in the draft and the export ZIP. The app withholds disease names for these crops.

Test both the original and close-up over mobile data with Wi-Fi off and the USB cable unplugged. The first check after an idle period can take over a minute while Lambda loads the model. Interrupt a check, confirm the draft is still visible, and use **Retry check** after reconnecting.

## Check a photo over USB

Start the [DINOv3-Small container](../vriksha/cpu-service.md#dinov3-small-pilot) on the laptop. The service binds to `127.0.0.1:8877`. On the phone, enable USB debugging, connect a data cable, and accept the laptop's debugging prompt. Select the phone's serial from `adb devices -l`; use the emulator's serial when testing there. [Android device setup](https://developer.android.com/studio/run/device)

```powershell
Invoke-RestMethod http://127.0.0.1:8877/health
& $adb -s $serial reverse tcp:8877 tcp:8877
& $adb -s $serial reverse --list
```

Open the default debug APK and tap **Check photo** on the selected preview. The app sends that photo to the laptop. If the service is unavailable, the draft stays on the phone and **Retry check** appears. Reconnect USB and run `adb reverse` again if the mapping disappears. [Android's ADB reverse guide](https://developer.android.com/develop/ui/views/layout/webapps/access-local-server)

The DINOv3-Small pilot gives photo-quality or uncertainty feedback. The server keeps model rankings private. Use `-PvrikshaEndpoint=https://pilot.example.com` with your HTTPS service address if you need to override the endpoint. The default debug build permits cleartext for the loopback pilot. Release builds require HTTPS for a configured endpoint. [Android network security configuration](https://developer.android.com/privacy-and-security/security-config)

## Try automatic tomato leaf suggestions

The study build installs as **Vriksha Leaf Study** alongside the pilot. It sends photos only to the loopback study server through ADB reverse. On a tomato original, tap **Find leaves**, then tap the box or numbered button for the leaf you meant. You can also tap the leaf manually. The app opens **Zoomed leaf**. Tap **Original** to change the selection. **Check photo** checks the crop's original pixels for usable detail before the model resizes them. If it asks for another photo, take or choose a close-up of the same leaf. The original and box stay in the draft. The study returns photo quality feedback. [Detector evaluation and training commands](../vriksha/field-photo-pilot.md#automatic-tomato-leaf-suggestions)

Build with JDK 17 and SDK 35. Install the separate debug app on the test device, then run the server in another terminal with the DINOv3 and detector bundles available. Use the existing `adb` and device serial from [Build and install](#build-and-install).

```powershell
./android/gradlew.bat -p android -PvrikshaLeafStudy=true :app:assembleDebug :app:lintDebug
& $adb -s $serial install -r android/app/build/outputs/apk/debug/app-debug.apk
& $adb -s $serial reverse tcp:8877 tcp:8877
& $adb -s $serial shell am start -n ai.vriksha.mobile.leafstudy/ai.vriksha.mobile.MainActivity

$env:PYTHONPATH = 'vriksha/src;scratch/encoder-study-deps;scratch/foundation-4.46.3'
python -m vriksha.leaf_study_api --bundle scratch/dinov3-pilot/dinov3-small.pt --detector scratch/tomato-leaf-prototype/matched-development/tomato-leaf-ssdlite.pt
```

## Private classification app

The separately signed **Vriksha Research** APK shows model rankings for new photos of tomato, potato, maize, and rice. See the [private app launch guide and model scorecard](../vriksha/docs/private-research-app.md).

## Physical-device checklist

- [ ] Install the signed APK on an Android 11+ phone. If the regular app is already installed, confirm its previous draft opens after the upgrade.
- [ ] Deny camera access once and confirm gallery import still works. Grant camera access and capture with the rear camera. Confirm portrait and landscape photos appear upright in review and in the ZIP.
- [ ] With the phone offline, capture and export a photo pair. Include a scene with nearby leaves, a distracting object or obstruction, or uneven light. Tap the intended leaf in the original before capturing the close-up.
- [ ] Close and reopen the app. Verify both previews, the original tap box, and the crop. Retake the close-up and confirm the original stays intact.
- [ ] Open a single-photo ZIP and a pair ZIP. Confirm `selection.json` and the expected JPEGs are present. Check their SHA-256 values against the record before using exports for evaluation.
- [ ] Check both previews against AWS over mobile data with the hosted APK. Interrupt one check and verify the draft stays intact. Restore connectivity and retry.
- [ ] On the real-photo sample, have an independent reviewer mark the intended leaf and record lighting, clutter, obstruction, and leaf size. Use these records to evaluate whether the tap and close-up improve usable feedback.

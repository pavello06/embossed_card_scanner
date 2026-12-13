## 1.1.0

- Card edge highlight: each side of the frame lights up (with a glow) while a card edge is seen along it. `CardScannerView.showEdgeHighlight`, `highlightColor`.
- `ScanUpdate.edges` (`CardEdges`): sides of the guide with a card edge on that frame, detected in the background worker.
- Switched the TFLite runtime from `tflite_flutter` to `flutter_litert` 4.2 (native libraries bundled). iOS 15.0+ is now required; the Android `kotlin.jvm.target.validation.mode` workaround is no longer needed.
- `CardOverlay`: `edges`, `highlightColor`, `highlightDuration`; it is now a `StatefulWidget` and `CardOverlayPainter` is no longer `const`.

## 1.0.1

- Raised minimum SDK versions: Flutter 3.50.1, Dart 3.14.0.
- Migrated widgets from Flutter Material to `material_ui`.
- iOS: skip rotation for camera frames that are already upright (`cardFrameFromCameraImage`).
- Regenerated `embossed_digits_cnn.tflite` with a default input shape for `tflite_flutter`.
- Fixed camera disposal when the widget is disposed while the camera is initializing.
- Example app: version 1.0.1+2; Android toolchain bumped (Gradle 9.5.0, AGP 9.3.1, Kotlin 2.4.20); `material_ui` dependency.

## 1.0.0

- Headless engine: `scanImage` / `scanFile` for photos; `CardScanSession` (`addFrame`, `process`) for your own frame streams.
- `CardFrame.luma` / `CardFrame.bgra` for frames from any camera source.
- `CardScannerView`: full-screen camera with a card frame (no text), a back button at the top left and a torch at the top right. Both can be hidden (`showBackButton`, `showTorchButton`) or replaced (`backButtonBuilder`, `torchButtonBuilder`).
- `CardScannerController` for the torch and pausing.
- Embossed digit CNN v5 (TFLite).

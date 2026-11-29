import 'package:camera/camera.dart';

import '../api/card_frame.dart';

/// Converts a frame from [CameraController.startImageStream]. Android
/// streams (NV21 / YUV420) use the Y plane directly, iOS BGRA8888 is reduced
/// to luma. [rotation] is usually `CameraDescription.sensorOrientation` for
/// a portrait-locked preview.
///
/// A frame that is already portrait (height > width) is taken as upright and
/// not rotated: camera_avfoundation sets the stream connection's orientation,
/// so iOS frames arrive upright, while Android (CameraX) delivers raw sensor
/// frames that still need [rotation].
CardFrame cardFrameFromCameraImage(CameraImage image, int rotation) {
  final plane = image.planes.first;
  if (image.height > image.width) rotation = 0;
  return image.format.group == ImageFormatGroup.bgra8888
      ? CardFrame.bgra(
          plane.bytes,
          width: image.width,
          height: image.height,
          rowStride: plane.bytesPerRow,
          rotation: rotation,
        )
      : CardFrame.luma(
          plane.bytes,
          width: image.width,
          height: image.height,
          rowStride: plane.bytesPerRow,
          rotation: rotation,
        );
}

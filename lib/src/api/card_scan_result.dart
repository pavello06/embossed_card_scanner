import 'package:meta/meta.dart';

import '../reader/edge_detector.dart';
import '../reader/embossed_reader.dart';
import 'card_number.dart';

/// A card number read with enough confidence to be reported.
class CardScanResult {
  const CardScanResult({required this.number, required this.confidence, required this.readings});

  @internal
  CardScanResult.fromEmbossed(EmbossedResult result)
    : this(number: result.digits, confidence: result.minDigitProb, readings: result.readings);

  /// 16 digits, no spaces.
  final String number;

  /// Lowest averaged probability among the 16 digits (0..1).
  final double confidence;

  /// Number of frames (or crops of one photo) that were combined.
  final int readings;

  /// `1234 5678 9012 3456`.
  String get formatted => CardNumber.format(number);

  /// Whether [number] passes the Luhn checksum.
  bool get passesLuhn => CardNumber.passesLuhn(number);

  @override
  String toString() => 'CardScanResult($formatted, confidence ${confidence.toStringAsFixed(2)}, $readings readings)';
}

/// Outcome of one frame fed to a scan session.
class ScanUpdate {
  const ScanUpdate({
    this.result,
    this.partial,
    this.cardDetected = false,
    this.edges = CardEdges.none,
    this.skipped = false,
  });

  /// The frame was dropped because the previous one is still being processed.
  static const dropped = ScanUpdate(skipped: true);

  /// Set once the number is confirmed across frames.
  final CardScanResult? result;

  /// Current best guess (16 digits) while still collecting frames, for UI feedback.
  final String? partial;

  /// A digit row was found in the guide on this frame.
  final bool cardDetected;

  /// Sides of the guide along which a card edge was seen on this frame.
  final CardEdges edges;

  /// The frame was not processed (see [dropped]); other fields are empty.
  final bool skipped;
}

/// Which sides of the card guide have a card edge along them.
class CardEdges {
  const CardEdges({this.top = false, this.right = false, this.bottom = false, this.left = false});

  @internal
  CardEdges.fromMask(int mask)
    : this(
        top: mask & CardEdgeDetector.top != 0,
        right: mask & CardEdgeDetector.right != 0,
        bottom: mask & CardEdgeDetector.bottom != 0,
        left: mask & CardEdgeDetector.left != 0,
      );

  /// No edge found.
  static const none = CardEdges();

  /// All four edges found: the card fills the guide.
  static const all = CardEdges(top: true, right: true, bottom: true, left: true);

  final bool top;
  final bool right;
  final bool bottom;
  final bool left;

  /// The sides in clockwise order: top, right, bottom, left.
  List<bool> get sides => [top, right, bottom, left];

  /// Number of sides found (0..4).
  int get count => sides.where((s) => s).length;

  @internal
  int get mask =>
      (top ? CardEdgeDetector.top : 0) |
      (right ? CardEdgeDetector.right : 0) |
      (bottom ? CardEdgeDetector.bottom : 0) |
      (left ? CardEdgeDetector.left : 0);

  @override
  bool operator ==(Object other) => other is CardEdges && other.mask == mask;

  @override
  int get hashCode => mask;

  @override
  String toString() => 'CardEdges(top: $top, right: $right, bottom: $bottom, left: $left)';
}

import 'dart:math' as math;
import 'dart:typed_data';

import 'frame_crop.dart';

/// Finds which sides of the card guide have a card edge next to them, for
/// the "edges light up" feedback.
///
/// Each side is checked in a band across the guide line (the card is rarely
/// placed exactly on it). The side is split into segments; in each one the
/// brightness profile across the side, averaged along the segment, gives the
/// strongest step and where it is. A side counts as found when most segments
/// see a clear step of the same sign and the steps lie on one straight line:
/// a card edge is a long straight boundary, table or cloth texture is not.
class CardEdgeDetector {
  static const top = 1, right = 2, bottom = 4, left = 8;

  /// Half-width of the band searched across each side, as a fraction of the
  /// guide's shorter side.
  static const band = 0.08;

  /// Part of each side next to the corners that is skipped (rounded corners,
  /// fingers holding the card).
  static const cornerMargin = 0.1;

  static const segments = 8;

  /// Segments that must agree for a side to count.
  static const minSegments = 6;

  /// Minimal brightness step (gray levels, 0..255) of a segment.
  static const minStep = 14.0;

  /// Width (px) of the averaging window on each side of a step.
  static const stepWindow = 3;

  /// Allowed distance (as a fraction of the guide's shorter side, plus 2 px)
  /// of a segment's step from the fitted edge line.
  static const lineTolerance = 0.015;

  /// Steepest edge slope accepted (a card tilted by ~6 degrees).
  static const maxSlope = 0.1;

  /// Bit mask of [top], [right], [bottom], [left] for [guide] (upright
  /// coordinates) in [frame].
  static int detect(LumaFrame frame, math.Rectangle<double> guide) {
    var mask = 0;
    for (final (bit, x0, y0, ax, ay, length, cx, cy) in [
      (top, guide.left, guide.top, 1.0, 0.0, guide.width, 0.0, 1.0),
      (right, guide.left + guide.width, guide.top, 0.0, 1.0, guide.height, 1.0, 0.0),
      (bottom, guide.left, guide.top + guide.height, 1.0, 0.0, guide.width, 0.0, 1.0),
      (left, guide.left, guide.top, 0.0, 1.0, guide.height, 1.0, 0.0),
    ]) {
      if (_side(frame, guide, x0, y0, ax, ay, length, cx, cy)) mask |= bit;
    }
    return mask;
  }

  /// Whether a card edge runs along the side starting at ([x0], [y0]) in
  /// direction ([ax], [ay]) for [length] px; ([cx], [cy]) points across it.
  static bool _side(
    LumaFrame frame,
    math.Rectangle<double> guide,
    double x0,
    double y0,
    double ax,
    double ay,
    double length,
    double cx,
    double cy,
  ) {
    final short = math.min(guide.width, guide.height);
    final half = math.max((short * band).round(), stepWindow * 2);
    final n = half * 2 + 1; // profile samples, 1 px apart, centered on the side
    final usable = length * (1 - 2 * cornerMargin);
    final segLength = usable / segments;
    final alongSamples = math.max(4, (segLength / 3).round());
    final profile = Float64List(n);

    final positions = <double>[], centers = <double>[];
    final signs = <int>[];
    for (var s = 0; s < segments; s++) {
      profile.fillRange(0, n, 0);
      final segStart = length * cornerMargin + s * segLength;
      for (var a = 0; a < alongSamples; a++) {
        final t = segStart + (a + 0.5) * segLength / alongSamples;
        final px = x0 + ax * t, py = y0 + ay * t;
        for (var k = 0; k < n; k++) {
          final d = (k - half).toDouble();
          profile[k] += frame.sampleUpright(px + cx * d, py + cy * d);
        }
      }
      for (var k = 0; k < n; k++) {
        profile[k] /= alongSamples;
      }
      // Strongest step: mean of the window after k minus the window before.
      var best = 0.0;
      var bestK = -1;
      for (var k = stepWindow; k < n - stepWindow; k++) {
        var before = 0.0, after = 0.0;
        for (var w = 1; w <= stepWindow; w++) {
          before += profile[k - w];
          after += profile[k + w];
        }
        final step = (after - before) / stepWindow;
        if (step.abs() > best.abs()) {
          best = step;
          bestK = k;
        }
      }
      if (bestK < 0 || best.abs() < minStep) continue;
      positions.add((bestK - half).toDouble());
      centers.add(segStart + segLength / 2);
      signs.add(best > 0 ? 1 : -1);
    }
    if (positions.length < minSegments) return false;

    // Keep the majority sign: a card edge is brighter on the same side all along.
    final sign = signs.fold(0, (a, b) => a + b) >= 0 ? 1 : -1;
    final xs = <double>[], ys = <double>[];
    for (var i = 0; i < signs.length; i++) {
      if (signs[i] == sign) {
        xs.add(centers[i]);
        ys.add(positions[i]);
      }
    }
    return _onOneLine(xs, ys, short * lineTolerance + 2);
  }

  /// Fits a line through the points, dropping the worst one until all are
  /// within [tolerance]; true if at least [minSegments] remain on a line no
  /// steeper than [maxSlope].
  static bool _onOneLine(List<double> xs, List<double> ys, double tolerance) {
    while (xs.length >= minSegments) {
      final count = xs.length;
      final mx = xs.reduce((a, b) => a + b) / count;
      final my = ys.reduce((a, b) => a + b) / count;
      var sxx = 0.0, sxy = 0.0;
      for (var i = 0; i < count; i++) {
        sxx += (xs[i] - mx) * (xs[i] - mx);
        sxy += (xs[i] - mx) * (ys[i] - my);
      }
      final slope = sxx == 0 ? 0.0 : sxy / sxx;
      var worst = -1;
      var worstErr = tolerance;
      for (var i = 0; i < count; i++) {
        final err = (ys[i] - (my + slope * (xs[i] - mx))).abs();
        if (err > worstErr) {
          worstErr = err;
          worst = i;
        }
      }
      if (worst < 0) return slope.abs() <= maxSlope;
      xs.removeAt(worst);
      ys.removeAt(worst);
    }
    return false;
  }
}

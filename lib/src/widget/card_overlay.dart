import 'dart:math' as math;

import 'package:flutter/foundation.dart';
import 'package:material_ui/material_ui.dart';

import '../api/card_scan_result.dart';
import '../api/guide.dart';

/// Darkens everything except a card-shaped cutout ([cardGuideRect]) and
/// outlines the cutout. Sides listed in [edges] light up in
/// [highlightColor], fading in and out as they change.
class CardOverlay extends StatefulWidget {
  const CardOverlay({
    super.key,
    this.overlayColor = Colors.black54,
    this.frameColor = Colors.white,
    this.frameRadius = 12,
    this.frameStrokeWidth = 2,
    this.edges = CardEdges.none,
    this.highlightColor = defaultHighlightColor,
    this.highlightDuration = const Duration(milliseconds: 200),
    this.child,
  });

  /// Default [highlightColor].
  static const defaultHighlightColor = Color(0xFF34C759);

  /// Color of the area around the cutout.
  final Color overlayColor;

  /// Color of the cutout outline.
  final Color frameColor;

  /// Corner radius of the cutout.
  final double frameRadius;

  /// Width of the cutout outline; 0 hides it (highlighted sides still show).
  final double frameStrokeWidth;

  /// Sides of the cutout to highlight, e.g. [ScanUpdate.edges].
  final CardEdges edges;

  /// Color of highlighted sides and their glow.
  final Color highlightColor;

  /// How long a side takes to light up or fade out.
  final Duration highlightDuration;

  /// Painted above the overlay; fills the available space by default.
  final Widget? child;

  @override
  State<CardOverlay> createState() => _CardOverlayState();
}

class _CardOverlayState extends State<CardOverlay> with TickerProviderStateMixin {
  late final List<AnimationController> _sides;

  @override
  void initState() {
    super.initState();
    final lit = widget.edges.sides;
    _sides = [
      for (var i = 0; i < 4; i++)
        AnimationController(vsync: this, duration: widget.highlightDuration, value: lit[i] ? 1 : 0),
    ];
  }

  @override
  void didUpdateWidget(CardOverlay oldWidget) {
    super.didUpdateWidget(oldWidget);
    final lit = widget.edges.sides;
    for (var i = 0; i < 4; i++) {
      final side = _sides[i]..duration = widget.highlightDuration;
      if (lit[i]) {
        side.forward();
      } else {
        side.reverse();
      }
    }
  }

  @override
  void dispose() {
    for (final side in _sides) {
      side.dispose();
    }
    super.dispose();
  }

  @override
  Widget build(BuildContext context) => CustomPaint(
    painter: CardOverlayPainter(
      overlayColor: widget.overlayColor,
      frameColor: widget.frameColor,
      frameRadius: widget.frameRadius,
      frameStrokeWidth: widget.frameStrokeWidth,
      highlightColor: widget.highlightColor,
      sideGlow: _sides,
    ),
    child: widget.child ?? const SizedBox.expand(),
  );
}

/// Paints [CardOverlay]; usable directly in a [CustomPaint].
class CardOverlayPainter extends CustomPainter {
  /// [sideGlow] holds how lit each side is (0..1), clockwise from the top;
  /// pass animations to repaint as they run.
  CardOverlayPainter({
    required this.overlayColor,
    required this.frameColor,
    required this.frameRadius,
    required this.frameStrokeWidth,
    this.highlightColor = CardOverlay.defaultHighlightColor,
    this.sideGlow = const [],
  }) : assert(sideGlow.isEmpty || sideGlow.length == 4),
       super(repaint: sideGlow.isEmpty ? null : Listenable.merge(sideGlow));

  final Color overlayColor;
  final Color frameColor;
  final double frameRadius;
  final double frameStrokeWidth;
  final Color highlightColor;
  final List<ValueListenable<double>> sideGlow;

  /// Width of highlighted sides when the outline is hidden.
  static const _hiddenOutlineWidth = 2.0;

  @override
  void paint(Canvas canvas, Size size) {
    final g = cardGuideRect(size.width, size.height);
    final rect = Rect.fromLTWH(g.left, g.top, g.width, g.height);
    final radius = math.min(frameRadius, rect.shortestSide / 2);
    final card = RRect.fromRectAndRadius(rect, Radius.circular(radius));
    canvas.drawDRRect(RRect.fromRectAndRadius(Offset.zero & size, Radius.zero), card, Paint()..color = overlayColor);
    if (frameStrokeWidth > 0) {
      canvas.drawRRect(
        card,
        Paint()
          ..color = frameColor
          ..style = PaintingStyle.stroke
          ..strokeWidth = frameStrokeWidth,
      );
    }
    final width = frameStrokeWidth > 0 ? frameStrokeWidth : _hiddenOutlineWidth;
    for (var i = 0; i < sideGlow.length; i++) {
      final t = sideGlow[i].value.clamp(0.0, 1.0);
      if (t == 0) continue;
      final path = _sidePath(rect, radius, i);
      canvas
        ..drawPath(
          path,
          Paint()
            ..color = highlightColor.withValues(alpha: highlightColor.a * 0.7 * t)
            ..style = PaintingStyle.stroke
            ..strokeCap = StrokeCap.round
            ..strokeWidth = width * 3
            ..maskFilter = const MaskFilter.blur(BlurStyle.normal, 6),
        )
        ..drawPath(
          path,
          Paint()
            ..color = Color.lerp(frameColor, highlightColor, t)!
            ..style = PaintingStyle.stroke
            ..strokeCap = StrokeCap.round
            ..strokeWidth = width * (1 + 0.5 * t),
        );
    }
  }

  /// Side [side] (0 top, 1 right, 2 bottom, 3 left) of the rounded [rect],
  /// running from the middle of one corner arc to the middle of the next.
  static Path _sidePath(Rect rect, double radius, int side) {
    final corners = [rect.topLeft, rect.topRight, rect.bottomRight, rect.bottomLeft];
    if (radius <= 0) {
      return Path()
        ..moveTo(corners[side].dx, corners[side].dy)
        ..lineTo(corners[(side + 1) % 4].dx, corners[(side + 1) % 4].dy);
    }
    // Arc centers, inset by the radius, and where each corner's arc starts.
    final centers = [
      rect.topLeft + Offset(radius, radius),
      rect.topRight + Offset(-radius, radius),
      rect.bottomRight + Offset(-radius, -radius),
      rect.bottomLeft + Offset(radius, -radius),
    ];
    const starts = [math.pi, math.pi * 1.5, 0.0, math.pi * 0.5];
    final next = (side + 1) % 4;
    return Path()
      ..addArc(Rect.fromCircle(center: centers[side], radius: radius), starts[side] + math.pi / 4, math.pi / 4)
      ..arcTo(Rect.fromCircle(center: centers[next], radius: radius), starts[next], math.pi / 4, false);
  }

  @override
  bool shouldRepaint(CardOverlayPainter oldDelegate) =>
      overlayColor != oldDelegate.overlayColor ||
      frameColor != oldDelegate.frameColor ||
      frameRadius != oldDelegate.frameRadius ||
      frameStrokeWidth != oldDelegate.frameStrokeWidth ||
      highlightColor != oldDelegate.highlightColor ||
      !listEquals(sideGlow, oldDelegate.sideGlow);
}

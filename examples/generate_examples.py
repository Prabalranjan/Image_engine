"""Generate the example design files used by the README and the demo script.

Run with::

    python examples/generate_examples.py

Each file is built to exercise a *specific* part of the engine, so that running
the analyzer over them demonstrates a known, intended behaviour rather than
whatever a random production file happens to contain.

===========================  ===================================================
File                          What it demonstrates
===========================  ===================================================
``plate_with_holes.svg``      declared units, subpath splitting, layer intent
``bracket.dxf``               endpoint welding, bulge arcs, a floating island
``clean_panel.svg``           a design that scores 100
``problem_panel.svg``         thin webs, tiny holes, duplicates, an open contour
``unitless.dxf``              the ``$INSUNITS = 0`` assumed-units path
===========================  ===================================================
"""

from __future__ import annotations

import math
from pathlib import Path

import ezdxf

HERE = Path(__file__).parent


def write_plate_with_holes() -> Path:
    """A tidy SVG: physical units, a rounded outline, holes and an engraving."""
    path = HERE / "plate_with_holes.svg"
    path.write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg"
     xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape"
     width="200mm" height="120mm" viewBox="0 0 200 120">
  <title>Mounting plate</title>
  <g inkscape:label="CUT">
    <rect x="10" y="10" width="180" height="100" rx="8" ry="8"/>
    <circle cx="35" cy="35" r="6"/>
    <circle cx="165" cy="35" r="6"/>
    <circle cx="35" cy="85" r="6"/>
    <circle cx="165" cy="85" r="6"/>
    <path d="M 80 45 L 120 45 L 120 75 L 80 75 Z"/>
    <path d="M 90 55 L 110 55 L 110 65 L 90 65 Z"/>
  </g>
  <g inkscape:label="ENGRAVE">
    <path d="M 60 100 C 70 90, 90 90, 100 100"/>
  </g>
</svg>
""",
        encoding="utf-8",
    )
    return path


def write_bracket() -> Path:
    """A realistic DXF: fragmented outline, bulge slot, and a floating island."""
    path = HERE / "bracket.dxf"
    drawing = ezdxf.new("R2010", setup=True)
    drawing.header["$INSUNITS"] = 4  # millimetres
    msp = drawing.modelspace()

    # The outline arrives as four unconnected LINE entities, exactly as a
    # converted or traced file would deliver it. Endpoint welding turns these
    # into one closed contour before analysis.
    corners = [(0, 0), (200, 0), (200, 120), (0, 120)]
    for index in range(4):
        msp.add_line(
            corners[index], corners[(index + 1) % 4], dxfattribs={"layer": "CUT"}
        )

    for centre in [(30, 30), (170, 30), (30, 90), (170, 90)]:
        msp.add_circle(centre, 6, dxfattribs={"layer": "CUT"})

    # A rounded slot expressed with bulges: ignoring them would turn the
    # semicircular caps into straight chords.
    msp.add_lwpolyline(
        [
            (80, 55, 0, 0, 0.0),
            (120, 55, 0, 0, 1.0),
            (120, 65, 0, 0, 0.0),
            (80, 65, 0, 0, 1.0),
        ],
        format="xyseb",
        close=True,
        dxfattribs={"layer": "CUT"},
    )

    # A square of material inside a circular cut-out: nesting depth 2, so it
    # falls through the machine bed unless a bridge is added.
    msp.add_circle((100, 95), 15, dxfattribs={"layer": "CUT"})
    msp.add_lwpolyline(
        [(96, 91), (104, 91), (104, 99), (96, 99)],
        close=True,
        dxfattribs={"layer": "CUT"},
    )

    msp.add_ellipse((40, 60), major_axis=(10, 0), ratio=0.5, dxfattribs={"layer": "CUT"})
    msp.add_spline([(20, 110), (50, 112), (80, 108), (110, 112)], dxfattribs={"layer": "ENGRAVE"})
    msp.add_text("PART 1", dxfattribs={"layer": "NOTES", "height": 5}).set_placement((10, 10))

    drawing.saveas(str(path))
    return path


def write_clean_panel() -> Path:
    """A design with no defects at all, which should score 100."""
    holes = "".join(
        f'<circle cx="{x}" cy="{y}" r="8"/>'
        for x, y in [(60, 60), (140, 60), (220, 60), (100, 140), (180, 140)]
    )
    path = HERE / "clean_panel.svg"
    path.write_text(
        f"""<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg"
     width="280mm" height="200mm" viewBox="0 0 280 200">
  <title>Clean decorative panel</title>
  <rect x="10" y="10" width="260" height="180" rx="12" ry="12"/>
  {holes}
</svg>
""",
        encoding="utf-8",
    )
    return path


def write_problem_panel() -> Path:
    """A design that trips most of the analyzers at once."""
    tiny = "".join(
        f'<circle cx="{30 + i * 12}" cy="30" r="0.4"/>' for i in range(8)
    )
    path = HERE / "problem_panel.svg"
    path.write_text(
        f"""<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg"
     width="200mm" height="150mm" viewBox="0 0 200 150">
  <title>Panel with deliberate manufacturing defects</title>

  <!-- Outer boundary -->
  <rect x="5" y="5" width="190" height="140"/>

  <!-- Tiny holes: below the kerf-limited minimum diameter -->
  {tiny}

  <!-- Two cut-outs leaving a 0.4 mm web between them -->
  <rect x="30" y="60" width="60" height="25"/>
  <rect x="30" y="85.4" width="60" height="25"/>

  <!-- Duplicated contour: stacked exactly on top of itself -->
  <rect x="120" y="60" width="40" height="30"/>
  <rect x="120" y="60" width="40" height="30"/>

  <!-- A hole with a floating island inside it -->
  <circle cx="150" cy="115" r="20"/>
  <rect x="143" y="108" width="14" height="14"/>

  <!-- An open contour: cuts a slit rather than releasing a part -->
  <path d="M 20 125 L 60 125 L 60 138 L 20 138"/>
</svg>
""",
        encoding="utf-8",
    )
    return path


def write_unitless_dxf() -> Path:
    """A DXF with no declared units, to demonstrate the assumed-scale warning."""
    path = HERE / "unitless.dxf"
    drawing = ezdxf.new("R2010")
    drawing.header["$INSUNITS"] = 0  # unitless
    msp = drawing.modelspace()
    msp.add_lwpolyline(
        [(0, 0), (80, 0), (80, 50), (0, 50)], close=True, dxfattribs={"layer": "CUT"}
    )
    msp.add_circle((40, 25), 10, dxfattribs={"layer": "CUT"})
    drawing.saveas(str(path))
    return path


def main() -> None:
    """Write every example file."""
    builders = (
        write_plate_with_holes,
        write_bracket,
        write_clean_panel,
        write_problem_panel,
        write_unitless_dxf,
    )
    for build in builders:
        written = build()
        print(f"wrote {written.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()

"""Generate the animated random-walk SVG used in the GitHub profile README.

A cryptographically random 32-bit seed is chosen every time this script runs.
Set DIFFUSION_SEED to an integer if you need a reproducible render.

The SVG contains several independently generated random-walk scenes and cycles
through them, so the motion itself changes while the README is open. A static
GitHub README cannot execute Python on each browser refresh; rerun this script
whenever you want a newly generated set of trajectories.
"""

from pathlib import Path
import os
import secrets

import numpy as np

WIDTH, HEIGHT = 900, 220
PADDING_X, PADDING_Y = 36, 52
N_PARTICLES = 10
N_STEPS = 28
N_SCENES = 5
SCENE_SECONDS = 6
CYCLE_SECONDS = N_SCENES * SCENE_SECONDS

seed_env = os.getenv("DIFFUSION_SEED")
SEED = int(seed_env) if seed_env is not None else secrets.randbits(32)
rng = np.random.default_rng(SEED)


def make_scene_paths() -> tuple[list[str], list[tuple[float, float]]]:
    """Return SVG path strings and starting coordinates for one scene."""
    steps = rng.normal(0.0, 1.0, size=(N_PARTICLES, N_STEPS, 2))
    walks = np.cumsum(steps, axis=1)

    walks -= walks.mean(axis=1, keepdims=True)
    max_abs = np.max(np.abs(walks), axis=(1, 2), keepdims=True)
    walks = walks / np.maximum(max_abs, 1e-9)

    centers_x = np.linspace(100, WIDTH - 100, N_PARTICLES)
    centers_y = np.where(np.arange(N_PARTICLES) % 2 == 0, 118, 148)

    paths: list[str] = []
    starts: list[tuple[float, float]] = []

    for i, walk in enumerate(walks):
        x = centers_x[i] + walk[:, 0] * 54
        y = centers_y[i] + walk[:, 1] * 42
        x = np.clip(x, PADDING_X, WIDTH - PADDING_X)
        y = np.clip(y, PADDING_Y, HEIGHT - 24)

        commands = " ".join(
            f"L {px:.1f} {py:.1f}" for px, py in zip(x[1:], y[1:])
        )
        paths.append(f"M {x[0]:.1f} {y[0]:.1f} {commands}")
        starts.append((float(x[0]), float(y[0])))

    return paths, starts


scenes = [make_scene_paths() for _ in range(N_SCENES)]

svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" role="img" aria-labelledby="title desc">
  <title id="title">Python mini-lab: animated 2D random walk</title>
  <desc id="desc">Particles follow several NumPy-generated random-walk scenes. Generation seed: {SEED}.</desc>
  <style>
    .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace; }}
    .trail {{ fill: none; stroke: #484f58; stroke-width: 1; opacity: .36; }}
    .particle {{ fill: #58a6ff; }}
  </style>
  <rect x="1" y="1" width="898" height="218" rx="10" fill="#0b1220" stroke="#2f81f7" stroke-width="1.4"/>
  <text x="24" y="31" class="mono" font-size="14" fill="#8b949e">python mini-lab · numpy.random.normal → 2D diffusion</text>
'''

# Each scene is visible for SCENE_SECONDS, then the next independently generated
# set of paths takes over. The complete set repeats after CYCLE_SECONDS.
for scene_index, (paths, starts) in enumerate(scenes):
    scene_begin = scene_index * SCENE_SECONDS
    # 0 -> visible for ~20% of the cycle -> hidden for the rest.
    visible_end = (SCENE_SECONDS - 0.12) / CYCLE_SECONDS
    fade_end = SCENE_SECONDS / CYCLE_SECONDS

    svg += f'''  <g opacity="0">
    <animate attributeName="opacity"
             begin="{scene_begin}s"
             dur="{CYCLE_SECONDS}s"
             repeatCount="indefinite"
             values="1;1;0;0"
             keyTimes="0;{visible_end:.5f};{fade_end:.5f};1" />
'''

    for i, path in enumerate(paths):
        sx, sy = starts[i]
        # Keep each particle's path traversal synchronized with the scene window.
        particle_begin = scene_begin + (i * 0.07)
        particle_duration = SCENE_SECONDS - 0.5 + (i % 3) * 0.13

        svg += f'    <path d="{path}" class="trail"/>\n'
        svg += f'    <circle cx="{sx:.1f}" cy="{sy:.1f}" r="2.4" class="particle" opacity="0.22"/>\n'
        svg += f'''    <circle r="4.6" class="particle" opacity="0.92">
      <animateMotion dur="{particle_duration:.2f}s"
                     begin="{particle_begin:.2f}s"
                     repeatCount="indefinite"
                     path="{path}" />
    </circle>
'''

    svg += "  </g>\n"

svg += f'''  <text x="876" y="201" text-anchor="end" class="mono" font-size="12" fill="#8b949e">seed = {SEED}</text>
</svg>
'''

out = Path(__file__).resolve().parents[1] / "assets" / "diffusion.svg"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(svg, encoding="utf-8")
print(f"wrote {out} (seed={SEED}, scenes={N_SCENES})")

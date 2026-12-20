"""Draw the power-simulator logo: the null and alternative distributions, with the power region filled.

Writes a light version (the default) and a dark version for dark pages.

Usage: python docs/make_logo.py docs/source/_static
"""
import os
import sys
import numpy as np

AMBER = '#ffc233'
themes = {'power_simulator_logo.svg': dict(tile='#ffffff', line='#16213a', null='#9aa7c2'),
          'power_simulator_logo_dark.svg': dict(tile='#16213a', line='#f4f6fb', null='#7f93bd')}

baseline, height = 196, 122          # pixels
critical_value, effect = 1.645, 2.6  # in standard deviations of the null distribution


def to_x(value):
    return 24 + (value + 3.0) / 8.3 * 208


def bell(mean, low, high, n=80):
    return [(to_x(v), baseline - height * np.exp(-0.5 * (v - mean) ** 2)) for v in np.linspace(low, high, n)]


def path(points, close=False):
    """SVG path through a list of (x, y) points."""
    d = ' '.join('%s%.1f %.1f' % ('M' if i == 0 else 'L', x, y) for i, (x, y) in enumerate(points))
    return d + (' Z' if close else '')


def logo(tile, line, null):
    curve = 'fill="none" stroke="%s" stroke-width="6" stroke-linecap="round" stroke-linejoin="round"'
    power = [(to_x(critical_value), baseline)] + bell(effect, critical_value, 5.3) + [(to_x(5.3), baseline)]
    return '\n'.join([
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256" width="256" height="256" role="img" '
        'aria-label="power-simulator">',
        '<title>power-simulator</title>',
        '<rect x="2" y="2" width="252" height="252" rx="44" fill="%s"/>' % tile,
        '<path d="%s" fill="%s"/>' % (path(power, True), AMBER),
        '<path d="%s" %s/>' % (path(bell(0, -3, 3.4)), curve % null),
        '<path d="%s" %s/>' % (path(bell(effect, -0.8, 5.3)), curve % line),
        '<path d="M%.1f 52 V%d" stroke="%s" stroke-width="4" stroke-dasharray="7 8" stroke-linecap="round"/>'
        % (to_x(critical_value), baseline, line),
        '<path d="M22 %d H234" stroke="%s" stroke-width="6" stroke-linecap="round"/>' % (baseline, line),
        '</svg>', ''])


for name, colours in themes.items():
    with open(os.path.join(sys.argv[1], name), 'w') as handle:
        handle.write(logo(**colours))

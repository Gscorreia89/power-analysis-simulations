"""Sphinx configuration of the power-simulator documentation."""
import os
import re
import sys

# The package is in the src folder of the repository
sys.path.insert(0, os.path.abspath(os.path.join('..', '..', 'src')))

project = 'power-simulator'
author = 'Gonçalo Correia'
copyright = '2018, ' + author
version = '0.2'
release = '0.2.0'

extensions = ['sphinx.ext.autodoc',
              'sphinx.ext.intersphinx',
              'sphinx.ext.mathjax',
              'sphinx.ext.viewcode']

source_suffix = {'.rst': 'restructuredtext'}
master_doc = 'index'
language = 'en'
exclude_patterns = []
pygments_style = 'sphinx'
html_theme = 'alabaster'
html_static_path = ['_static']
html_logo = '_static/power_simulator_logo.svg'
html_favicon = '_static/power_simulator_logo.svg'

autodoc_member_order = 'bysource'
# Optional dependencies, which are not required to build the documentation
autodoc_mock_imports = ['pyChemometrics', 'matplotlib']

intersphinx_mapping = {'python': ('https://docs.python.org/3', None),
                       'numpy': ('https://numpy.org/doc/stable', None),
                       'scipy': ('https://docs.scipy.org/doc/scipy', None),
                       'sklearn': ('https://scikit-learn.org/stable', None)}

_field = re.compile(r'^:(param|return|returns|rtype|raise|raises)\b')
# For example ":param int, float or numpy.ndarray variables:" or ":param None, str or float weighting_scheme:"
_param_with_type = re.compile(r'^:param\s+([^:]+)\s+(\w+):\s*(.*)$')


def _join_wrapped_fields(app, what, name, obj, options, lines):
    """
    The docstrings wrap the text of a field (":param x: ...") on to lines with the same indentation as the
    field, which reStructuredText reads as the end of the field list. Join these lines to their field, and move
    the types which are not a single word to a ":type x:" field.
    """
    joined = []
    in_field = False
    for line in lines:
        text = line.strip()
        if _field.match(text):
            joined.append(text)
            in_field = True
        elif in_field and text:
            joined[-1] += ' ' + text
        else:
            joined.append(line)
            in_field = False

    result = []
    for line in joined:
        match = _param_with_type.match(line)
        if match and ' ' in match.group(1):
            result.append(':param {0}: {1}'.format(match.group(2), match.group(3)))
            result.append(':type {0}: {1}'.format(match.group(2), match.group(1)))
        else:
            result.append(line)
    lines[:] = result


def setup(app):
    app.connect('autodoc-process-docstring', _join_wrapped_fields)

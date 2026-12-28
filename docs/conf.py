from importlib import metadata

# Configuration file for the Sphinx documentation builder.
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------

project = "FujiSampler"
author = "Justin B. Kinney"
copyright = f"2026, {author}"

# The full version, including alpha/beta/rc tags
version = release = metadata.version("fujisampler")


# -- General configuration ---------------------------------------------------

extensions = [
    "nbsphinx",
    "numpydoc",
    "sphinx.ext.autodoc",
]

autosummary_generate = True
numpydoc_show_class_members = False

# Notebooks are pre-executed and committed with outputs; do not re-run them.
nbsphinx_execute = "never"

# Preserve bookmarks to the original tutorial headings.
nbsphinx_prolog = """
{% set old_title = {
    "usage/lac": "The-lac-promoter-(single-trait)",
    "usage/gb1": "GB1-(two-traits)"
}.get(env.docname) %}
{% if old_title %}
.. raw:: html

   <span id="{{ old_title }}"></span>
{% endif %}
"""

# Keep links to other site pages out of standalone notebook downloads.
nbsphinx_epilog = """
{% if env.docname == "usage/quickstart" %}
Continue with :doc:`/guide/choosing-a-method` to compare both libraries.
{% else %}
.. seealso::

   :doc:`/guide/choosing-a-method` and :doc:`/api`.
{% endif %}

:download:`Download this notebook </{{ env.docname }}.ipynb>`
"""

master_doc = "index"

exclude_patterns = ["_build", "build", "html", "**.ipynb_checkpoints"]

# -- Options for HTML output -------------------------------------------------

html_theme = "sphinx_rtd_theme"

html_logo = "_static/fujisampler_logo.png"

html_theme_options = {
    "logo_only": True,
    "collapse_navigation": False,
    "navigation_depth": 2,
}

html_static_path = ["_static"]

html_css_files = [
    "custom.css",
]

from importlib import metadata

# Configuration file for the Sphinx documentation builder.
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------

project = "FujiSampler"
author = "Justin B. Kinney"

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

master_doc = "index"

exclude_patterns = ["_build", "build", "html", "**.ipynb_checkpoints"]

# -- Options for HTML output -------------------------------------------------

html_theme = "sphinx_rtd_theme"

html_logo = "_static/fujisampler_logo.png"

html_theme_options = {
    "style_nav_header_background": "#ffffff",
}

html_static_path = ["_static"]

html_css_files = [
    "custom.css",
]

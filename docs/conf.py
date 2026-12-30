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

# Keep old tutorial bookmarks pointing to the corresponding sections.
legacy_anchors = {
    "usage/quickstart": {
        "Load-the-promoter-model": ["Score-the-wild-type-promoter"],
        "Draw-a-mean-constrained-library": ["Draw-a-library", "Check-the-first-sequence"],
        "Compare-with-uniformly-random-DNA": ["How-do-the-scores-vary?"],
    },
    "usage/lac": {
        "The-lac-promoter": ["The-lac-promoter-(single-trait)"],
        "The-additive-model": ["Where-does-wild-type-fall?"],
        "Genotypic-density": ["How-common-are-high-scores?"],
        "Mean-constrained-sampling": ["How-does-the-spread-change-as-the-target-moves?"],
        "Region-constrained-sampling": ["What-if-every-score-must-lie-between-5-and-7?"],
        "Region-spanning-sampling": ["How-can-we-cover-the-full-range-of-scores?"],
        "Interpreting-the-model": ["What-limits-this-interpretation?", "Interpreting-the-scores"],
    },
    "usage/gb1": {
        "Protein-GB1": ["GB1-(two-traits)"],
        "The-two-energy-models": ["Which-two-quantities-are-additive?"],
        "Regions-of-low,-medium-and-high-binding": ["Regions-of-low,-intermediate-and-high-binding"],
        "Mean-constrained-sampling": ["Can-both-energy-targets-be-reached-together?"],
        "Region-constrained-sampling": ["Where-do-sequences-fall-inside-the-same-box?"],
    },
}

# Keep site navigation and download links out of standalone notebooks.
nbsphinx_prolog = """
.. rst-class:: notebook-download

:download:`Download this notebook </{{ env.docname }}.ipynb>`{% if env.docname in ("usage/lac", "usage/gb1") %}.
Some plotting cells use functions defined in earlier cells.
{% endif %}
"""

nbsphinx_epilog = """
{% if env.docname == "usage/quickstart" %}
Continue with :doc:`/guide/choosing-a-method` to compare all three methods.
{% else %}
.. seealso::

   :doc:`/guide/choosing-a-method` and :doc:`/api`.
{% endif %}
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

html_js_files = ["tilt.js"]


def format_notebook(app, doctree, docname):
    """Keep old anchors and format the notebook introduction and plots."""
    from pathlib import Path

    import nbformat
    from docutils import nodes

    source = Path(app.env.doc2path(docname))
    if app.builder.format != "html" or source.suffix != ".ipynb":
        return
    aliases = legacy_anchors.get(docname, {})
    for section in doctree.findall(nodes.section):
        if section["ids"]:
            section["ids"].extend(aliases.get(section["ids"][0], []))

    # nbsphinx places the prolog above the title. Put it after the introduction.
    download = next(p for p in doctree.findall(nodes.paragraph)
                    if "notebook-download" in p["classes"])
    download.parent.remove(download)
    title_section = next(doctree.findall(nodes.section), doctree)
    intro = next((p for p in title_section if isinstance(p, nodes.paragraph)), None)
    title_section.insert(title_section.index(intro) + 1 if intro is not None else 1, download)

    notebook = nbformat.read(source, as_version=4)
    cells = [c for c in notebook.cells if c.cell_type == "code" and c.source.strip()]
    inputs = [node for node in doctree.findall(nodes.container)
              if "nbinput" in node["classes"]]
    for cell, node in zip(cells, inputs, strict=True):
        if "plot" in cell.metadata.get("tags", []):
            start = '<details class="plot-code"><summary>Show plotting code</summary>'
            parent = node.parent
            index = parent.index(node)
            # nbsphinx does not pass the cell's alt text to the output image.
            if "alt" in cell.metadata:
                output = node.next_node(nodes.container, descend=False, siblings=True)
                if output is None or "nboutput" not in output["classes"]:
                    raise ValueError(f"Missing plot output in {docname}, cell {cell.id}")
                image, = output.findall(nodes.image)
                image["alt"] = cell.metadata["alt"]
            parent.insert(index, nodes.raw("", start, format="html"))
            parent.insert(index + 2, nodes.raw("", "</details>", format="html"))


def describe_landscape(app, what, name, obj, options, lines):
    """Use the guide's terminology in the public release's Landscape docstring."""
    if name != "fujisampler.Landscape":
        return
    for i, line in enumerate(lines):
        lines[i] = line.replace(
            "An additive trait landscape: scores objects and its density of states.",
            "An additive model for calculating trait values and estimating genotypic density.",
        ).replace("assembly of scored parts.", "assembly of parts with known trait contributions.")


def setup(app):
    app.connect("autodoc-process-docstring", describe_landscape)
    app.connect("doctree-resolved", format_notebook)

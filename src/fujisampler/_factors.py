"""Factors and their levels: the model's categorical structure.

A landscape is ``L`` independent **factors**, each with its own set of
**levels**. Exactly one level is chosen per factor, and each level carries a
``K``-vector of additive trait contributions. Factors generalize sequence
positions and levels generalize characters: when every factor has the same set
of single-character levels, a choice of levels is an ordinary sequence.

This module owns everything about the categorical structure and the string
rendering of a choice; the numeric core in :mod:`fujisampler._cgf` and
:mod:`fujisampler._multitrait` sees only padded ``(L, Cmax)`` arrays plus the
log-weight array :attr:`FactorSet.logw`.

Representation
--------------
Trait contributions are stored as left-justified padded arrays of shape
``(L, Cmax)``, where ``Cmax`` is the largest number of levels at any factor.
Entry ``theta[l, c]`` is the contribution of ``labels[l][c]`` for
``c < n_levels[l]``, and ``0.0`` beyond that.

Padding is excluded from the model by :attr:`FactorSet.logw`, an additive
log-weight array that is ``0.0`` on real levels and ``-inf`` on padding, so
tilted probabilities are ``p_lc ~ exp(beta . theta_lc + logw_lc)``. The
exclusion must live in an additive log-weight, never in ``theta`` itself: a
negative ``beta`` would turn a ``-inf`` in ``theta`` into ``+inf``. When no
factor needs padding, ``logw`` is ``None`` and every numeric routine takes its
original unpadded code path.
"""

import string as _string

import numpy as np

# Standard alphabets selectable by name. Every entry is a single character.
NAMED_ALPHABETS = {
    'dna': list('ACGT'),
    'rna': list('ACGU'),
    'protein': list('ACDEFGHIKLMNPQRSTVWY'),
    'protein*': list('ACDEFGHIKLMNPQRSTVWY*'),
}


# ======================================================================
# Template parsing
# ======================================================================
def _parse_template(template, names, L):
    """Decompose a ``str.format`` template into ``(literal, factor)`` parts.

    Returns a list of ``(literal, factor_index_or_None)``: the literal text is
    emitted, then the chosen level of that factor. A trailing literal has
    ``None`` as its factor.
    """
    if names is not None:
        by_name = {nm: i for i, nm in enumerate(names)}
    else:
        by_name = {}

    parts = []
    seen = set()
    for literal, field, spec, conv in _string.Formatter().parse(template):
        if field is None:
            if literal:
                parts.append((literal, None))
            continue
        if spec or conv:
            raise ValueError(
                f"template field {{{field}}} may not carry a format spec or "
                "conversion; use a plain {name} or {index}."
            )
        if field == "":
            raise ValueError(
                "template fields must be named or numbered; got an empty "
                "{} placeholder."
            )
        if field.isdigit():
            idx = int(field)
            if not (0 <= idx < L):
                raise ValueError(
                    f"template refers to factor {idx}, but there are {L} "
                    f"factors (valid indices 0..{L - 1})."
                )
        elif field in by_name:
            idx = by_name[field]
        else:
            known = (", ".join(repr(n) for n in names) if names
                     else "the factors are unnamed; use {0}, {1}, ...")
            raise ValueError(
                f"template refers to unknown factor {field!r}; known: {known}."
            )
        parts.append((literal, idx))
        seen.add(idx)

    missing = sorted(set(range(L)) - seen)
    if missing:
        shown = (", ".join(repr(names[i]) for i in missing) if names
                 else ", ".join(str(i) for i in missing))
        raise ValueError(
            f"template omits factor(s) {shown}; every factor must appear at "
            "least once."
        )
    return parts


# ======================================================================
# FactorSet
# ======================================================================
class FactorSet:
    """The categorical structure of a landscape: ``L`` factors and their levels.

    Parameters
    ----------
    labels : sequence of sequence of str
        ``labels[l]`` lists the level labels of factor ``l``, in the order
        matching the columns of the padded ``theta`` arrays.
    names : sequence of str, optional
        Factor names. Required to use named fields in ``template``.
    template : str, optional
        A ``str.format`` template assembling the chosen levels into one
        string, e.g. ``'{up}TTT{m35}'``. Literal text is fixed scaffolding
        outside the model. ``None`` concatenates the chosen levels in factor
        order.

    Attributes
    ----------
    L, Cmax : int
    n_levels : ndarray, shape (L,)
    mask : ndarray of bool, shape (L, Cmax)
        True on real levels, False on padding.
    logw : ndarray, shape (L, Cmax), or None
        ``0.0`` on real levels and ``-inf`` on padding; ``None`` when no
        factor needs padding.
    """

    def __init__(self, labels, *, names=None, template=None):
        labels = [list(x) for x in labels]
        L = len(labels)
        if L < 1:
            raise ValueError("a landscape needs at least one factor")

        for l, levs in enumerate(labels):
            if len(levs) < 1:
                raise ValueError(
                    f"factor {l} has no levels; every factor needs at least "
                    "one. A level with no measured effect is excluded from "
                    "the model, so check for an all-NaN row."
                )
            bad = [x for x in levs if not (isinstance(x, str) and x)]
            if bad:
                raise ValueError(
                    f"level labels of factor {l} must be non-empty strings; "
                    f"got {bad!r}"
                )
            if len(set(levs)) != len(levs):
                dup = sorted({x for x in levs if levs.count(x) > 1})
                raise ValueError(
                    f"factor {l} repeats the level label(s) {dup!r}; labels "
                    "must be unique within a factor."
                )

        if max(len(x) for x in labels) < 2:
            raise ValueError(
                "every factor has a single level, so the landscape describes "
                "exactly one object and has no trait variation. At least one "
                "factor must have two or more levels."
            )

        if names is not None:
            names = [str(n) for n in names]
            if len(names) != L:
                raise ValueError(
                    f"got {len(names)} factor names for {L} factors")
            if len(set(names)) != len(names):
                raise ValueError("factor names must be unique")

        self.labels = labels
        self.names = names
        self.template = template
        self.L = L
        self.n_levels = np.array([len(x) for x in labels], dtype=int)
        self.Cmax = int(self.n_levels.max())

        self.mask = (np.arange(self.Cmax)[None, :]
                     < self.n_levels[:, None])
        if self.mask.all():
            self.logw = None
        else:
            self.logw = np.where(self.mask, 0.0, -np.inf)

        self._parts = (_parse_template(template, names, L)
                       if template is not None
                       else [("", l) for l in range(L)])

        # Rendering/parsing properties.
        self.single_char = all(len(x) == 1 for levs in labels for x in levs)
        self.uniform = (self.single_char
                        and all(levs == labels[0] for levs in labels))
        # Per-factor level width, or None when a factor's levels differ in
        # length (which makes a rendered string impossible to split).
        self._widths = []
        for levs in labels:
            w = {len(x) for x in levs}
            self._widths.append(w.pop() if len(w) == 1 else None)

    # ------------------------------------------------------------------
    @property
    def alphabet(self):
        """The shared single-character alphabet, or ``None`` if there is none.

        Defined only when every factor has the same set of single-character
        levels, which is the case for an ordinary fixed-alphabet landscape.
        """
        return list(self.labels[0]) if self.uniform else None

    @property
    def plain_sequences(self):
        """True when a rendered string is just the levels, one char per factor."""
        return self.single_char and self.template is None

    @property
    def parsable(self):
        """True when a rendered string can be split back into levels."""
        return all(w is not None for w in self._widths)

    def __repr__(self):
        return (f"FactorSet(L={self.L}, n_levels="
                f"{self.n_levels.tolist()!r}, uniform={self.uniform})")

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------
    def level_array(self):
        """``(L, Cmax)`` array of level labels, padding repeating label 0."""
        width = max(len(x) for levs in self.labels for x in levs)
        out = np.empty((self.L, self.Cmax), dtype=f'<U{width}')
        for l, levs in enumerate(self.labels):
            out[l, :len(levs)] = levs
            out[l, len(levs):] = levs[0]      # never selected; keeps dtype
        return out

    def levels_of(self, indices):
        """Chosen level labels for an ``(n, L)`` index matrix.

        Returns a list of ``n`` tuples of ``L`` level labels.
        """
        indices = np.asarray(indices)
        chosen = self.level_array()[np.arange(self.L)[None, :], indices]
        return [tuple(row) for row in chosen.tolist()]

    def strings(self, indices):
        """Assemble an ``(n, L)`` index matrix into a list of ``n`` strings."""
        indices = np.asarray(indices)
        n, L = indices.shape
        if L != self.L:
            raise ValueError(
                f"indices has {L} columns but there are {self.L} factors")
        if n == 0:
            return []

        chosen = self.level_array()[np.arange(self.L)[None, :], indices]

        if self.plain_sequences:
            # One character per factor: reinterpret each row of L single
            # characters as one length-L string, with no per-character work.
            return chosen.astype('<U1').view(f'<U{self.L}').reshape(n).tolist()

        out = None
        for literal, l in self._parts:
            piece = (np.full(n, literal) if l is None
                     else (np.char.add(literal, chosen[:, l]) if literal
                           else chosen[:, l]))
            out = piece if out is None else np.char.add(out, piece)
        return out.tolist()

    def assemble(self, levels):
        """Assemble one tuple of level labels into its string."""
        levels = list(levels)
        if len(levels) != self.L:
            raise ValueError(
                f"got {len(levels)} levels for {self.L} factors")
        return "".join(
            literal + ("" if l is None else levels[l])
            for literal, l in self._parts
        )

    # ------------------------------------------------------------------
    # Parsing
    # ------------------------------------------------------------------
    def _unparsable_message(self):
        bad = [l for l, w in enumerate(self._widths) if w is None]
        shown = (", ".join(repr(self.names[l]) for l in bad) if self.names
                 else ", ".join(str(l) for l in bad))
        return (
            f"the levels of factor(s) {shown} differ in length, so an "
            "assembled string cannot be split back into levels. Pass "
            "`levels=` instead of `seq=`/`seqs=`."
        )

    @property
    def width(self):
        """Total length of an assembled string, or None if it varies."""
        if not self.parsable:
            return None
        return sum(len(lit) + (0 if l is None else self._widths[l])
                   for lit, l in self._parts)

    def parse(self, s):
        """Split an assembled string into a tuple of level indices.

        Raises ``ValueError`` if the string does not match the template and
        the per-factor level widths, or if the levels of some factor differ
        in length (so no split is determined).
        """
        if not self.parsable:
            raise ValueError(self._unparsable_message())

        width = self.width
        if len(s) != width:
            noun = "sequence" if self.plain_sequences else "string"
            raise ValueError(
                f"{noun} length {len(s)} does not match this landscape's "
                f"assembled length {width}" +
                (f" (L={self.L})." if self.plain_sequences else ".")
            )

        if self.plain_sequences:
            # One character per factor, no template: index directly.
            out = []
            for l, ch in enumerate(s):
                try:
                    out.append(self.labels[l].index(ch))
                except ValueError:
                    if self.uniform:
                        raise ValueError(
                            f"character {ch!r} not in alphabet "
                            f"{self.labels[0]}."
                        ) from None
                    who = repr(self.names[l]) if self.names else str(l)
                    raise ValueError(
                        f"character {ch!r} at position {l} is not a level of "
                        f"factor {who}; its levels are {self.labels[l]!r}."
                    ) from None
            return tuple(out)

        found = {}
        pos = 0
        for literal, l in self._parts:
            if not s.startswith(literal, pos):
                raise ValueError(
                    f"expected the fixed text {literal!r} at offset {pos} of "
                    f"{s!r}, which does not match this landscape's template."
                )
            pos += len(literal)
            if l is None:
                continue
            w = self._widths[l]
            chunk = s[pos:pos + w]
            pos += w
            try:
                idx = self.labels[l].index(chunk)
            except ValueError:
                name = repr(self.names[l]) if self.names else str(l)
                raise ValueError(
                    f"{chunk!r} at offset {pos - w} is not a level of factor "
                    f"{name}; its levels are {self.labels[l]!r}."
                ) from None
            if l in found and found[l] != idx:
                raise ValueError(
                    f"factor {l} appears more than once in the template but "
                    f"the string gives different levels for it."
                )
            found[l] = idx
        return tuple(found[l] for l in range(self.L))


# ======================================================================
# Builders: user input -> (padded thetas, FactorSet)
# ======================================================================
def resolve_alphabet(alphabet, C):
    """Resolve an alphabet of single characters to a list of length ``C``.

    ``alphabet`` is either a standard name (``'dna'``, ``'rna'``,
    ``'protein'``, ``'protein*'``) or an explicit sequence of
    single-character labels.
    """
    if alphabet is None:
        raise ValueError(
            "alphabet is required; pass a standard name "
            f"({', '.join(repr(k) for k in NAMED_ALPHABETS)}) or a list of "
            "single-character labels."
        )
    if isinstance(alphabet, str):
        if alphabet not in NAMED_ALPHABETS:
            raise ValueError(
                f"unknown alphabet name {alphabet!r}; choose from "
                f"{', '.join(repr(k) for k in NAMED_ALPHABETS)}, or pass a "
                "list of single-character labels."
            )
        alphabet = list(NAMED_ALPHABETS[alphabet])
    else:
        alphabet = list(alphabet)
    bad = [a for a in alphabet if not (isinstance(a, str) and len(a) == 1)]
    if bad:
        raise ValueError(
            f"alphabet entries must be single characters; got {bad!r}")
    if len(set(alphabet)) != len(alphabet):
        raise ValueError(f"alphabet has repeated characters: {alphabet!r}")
    if len(alphabet) != C:
        raise ValueError(f"alphabet has length {len(alphabet)} but C={C}")
    return alphabet


def validate_theta(theta):
    """Ensure one dense ``theta`` is a 2D float array with L >= 1, C >= 1."""
    theta = np.asarray(theta, dtype=float)
    if theta.ndim != 2:
        raise ValueError(f"theta must be 2D, got {theta.ndim}D")
    L, C = theta.shape
    if L < 1:
        raise ValueError(f"theta must have L >= 1, got L={L}")
    if C < 1:
        raise ValueError(f"theta must have C >= 1, got C={C}")
    return theta


def validate_thetas(thetas):
    """Validate a list of K dense theta matrices, all with the same (L, C)."""
    if not isinstance(thetas, (list, tuple)) or len(thetas) < 1:
        raise ValueError("thetas must be a non-empty list of arrays")
    result = [validate_theta(t) for t in thetas]
    shape0 = result[0].shape
    for i, t in enumerate(result[1:], 1):
        if t.shape != shape0:
            raise ValueError(
                f"All theta matrices must have the same shape; "
                f"thetas[0] has shape {shape0}, thetas[{i}] has shape "
                f"{t.shape}"
            )
    return result


def from_theta(thetas, alphabet, *, template=None):
    """Build padded thetas and a FactorSet from dense ``(L, C)`` arrays.

    ``NaN`` marks a level with no measured effect, which is excluded from the
    model. A finite value, including ``0.0``, is an effect of that size. The
    ``NaN`` pattern must be identical across the ``K`` arrays.

    Parameters
    ----------
    thetas : list of ndarray, each shape (L, C)
    alphabet : str or sequence of str
    template : str, optional

    Returns
    -------
    padded : list of ndarray, each shape (L, Cmax)
    factors : FactorSet
    """
    thetas = validate_thetas(list(thetas))
    L, C = thetas[0].shape
    alphabet = resolve_alphabet(alphabet, C)

    keep = ~np.isnan(thetas[0])                       # (L, C)
    for k, t in enumerate(thetas[1:], 1):
        if not np.array_equal(~np.isnan(t), keep):
            rows = np.unique(np.where(~np.isnan(t) != keep)[0])
            raise ValueError(
                "the NaN pattern must be identical across the arrays in "
                f"`thetas`: a level is either in the model or not, for every "
                f"trait. thetas[0] and thetas[{k}] disagree at factor(s) "
                f"{rows.tolist()}."
            )

    n_levels = keep.sum(axis=1)
    empty = np.where(n_levels == 0)[0]
    if empty.size:
        raise ValueError(
            f"factor(s) {empty.tolist()} have no levels with data (every "
            "entry is NaN). Every factor needs at least one level; a NaN "
            "excludes a level rather than giving it zero effect."
        )

    if keep.all():
        labels = [list(alphabet)] * L
        padded = thetas
    else:
        Cmax = int(n_levels.max())
        labels = [[alphabet[c] for c in np.where(keep[l])[0]]
                  for l in range(L)]
        padded = []
        for t in thetas:
            p = np.zeros((L, Cmax))
            for l in range(L):
                p[l, :n_levels[l]] = t[l, keep[l]]
            padded.append(p)

    return padded, FactorSet(labels, template=template)


def from_factors(factors, *, template=None, n_traits=None):
    """Build padded thetas and a FactorSet from per-factor level mappings.

    Parameters
    ----------
    factors : sequence of mapping, or mapping of str to mapping
        Each factor maps a level label to its trait contribution: a scalar
        for ``K=1`` or a length-``K`` sequence for ``K>=2``. A dict of
        mappings also names the factors, in insertion order.
    template : str, optional
    n_traits : int, optional
        ``K``. Inferred from the contribution shape when not given.

    Returns
    -------
    padded : list of ndarray, each shape (L, Cmax)
    factors : FactorSet
    """
    if isinstance(factors, dict):
        names = list(factors.keys())
        mappings = list(factors.values())
    else:
        names = None
        mappings = list(factors)

    if not mappings:
        raise ValueError("`factors` is empty; a landscape needs at least "
                         "one factor")

    labels, values = [], []
    for l, m in enumerate(mappings):
        who = repr(names[l]) if names else str(l)
        if not isinstance(m, dict):
            raise ValueError(
                f"factor {who} must be a mapping from level label to trait "
                f"contribution; got {type(m).__name__}."
            )
        labels.append(list(m.keys()))
        values.append(list(m.values()))

    # Resolve K from the first contribution, then require agreement.
    first = values[0][0]
    inferred = 1 if np.ndim(first) == 0 else int(np.shape(first)[0])
    if n_traits is None:
        K = inferred
    else:
        K = int(n_traits)
        if inferred != K:
            raise ValueError(
                f"n_traits={K} but the first contribution has {inferred} "
                "value(s)."
            )
    if K < 1:
        raise ValueError(f"K must be at least 1; got {K}")

    L = len(labels)
    Cmax = max(len(x) for x in labels)
    padded = [np.zeros((L, Cmax)) for _ in range(K)]
    for l, (levs, vals) in enumerate(zip(labels, values)):
        who = repr(names[l]) if names else str(l)
        for c, (lab, v) in enumerate(zip(levs, vals)):
            arr = np.atleast_1d(np.asarray(v, dtype=float))
            if arr.shape != (K,):
                raise ValueError(
                    f"level {lab!r} of factor {who} has {arr.size} trait "
                    f"value(s) but K={K}. Every level must carry the same "
                    "number of traits."
                )
            if not np.all(np.isfinite(arr)):
                raise ValueError(
                    f"level {lab!r} of factor {who} has a non-finite "
                    f"contribution {v!r}. To leave a level out of the model, "
                    "omit it rather than giving it NaN."
                )
            for k in range(K):
                padded[k][l, c] = arr[k]

    return padded, FactorSet(labels, names=names, template=template)

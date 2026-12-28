"""Example additive-model datasets bundled with fujisampler.

Each loader returns a ready-to-use :class:`~fujisampler.Landscape` built from
empirical additive-model parameters, together with the wild-type sequence.

* :func:`load_lac` -- single-trait model of the *E. coli* lac promoter
  (Kinney 2010; Tareen 2022).
* :func:`load_gb1` -- two-trait (binding + folding energy) model of protein
  GB1 (Olson 2014; Otwinowski 2018). Use :func:`gb1_p_bound` to convert
  trait vectors to the fraction bound.
"""

from importlib.resources import files

import numpy as np
import pandas as pd

from fujisampler.landscape import Landscape

LAC_WT = (
    "AATTAATGTGAGTTAGCTCACTCATTAGGCACCCCAGGCTTTACACTTTATGCTTCCGGCTCGTATGTTGTGTGG"
)
GB1_WT = "QYKLILNGKTLKGETTTEAVDAATAEKVFKQYANDNGVDGEWTYDDATKTFTVTE"


def _data_path(name):
    return files("fujisampler.data") / name


def load_lac():
    """Load the lac-promoter single-trait landscape.

    Returns
    -------
    landscape : Landscape
        A ``K=1`` landscape over a 75 bp DNA region (alphabet ``ACGT``).
    wt_seq : str
        The wild-type promoter sequence.
    """
    df = pd.read_csv(_data_path("lac_theta.csv"), index_col=0)
    landscape = Landscape(theta=df.values, alphabet=list(df.columns))
    return landscape, LAC_WT


def load_gb1():
    """Load the GB1 two-trait (binding, folding) landscape.

    Returns
    -------
    landscape : Landscape
        A ``K=2`` landscape over 55 residues (20-letter amino-acid alphabet);
        trait 0 is binding energy and trait 1 is folding energy (kcal/mol).
    wt_seq : str
        The wild-type GB1 sequence.
    """
    gb = pd.read_csv(_data_path("otwinowski_gb_data.csv.gz"))
    gf = pd.read_csv(_data_path("otwinowski_gf_data.csv.gz"))
    theta_bind = gb.drop(columns=gb.columns[0]).values.T
    theta_fold = gf.drop(columns=gf.columns[0]).values.T
    alphabet = gb.iloc[:, 0].tolist()
    landscape = Landscape(thetas=[theta_bind, theta_fold], alphabet=alphabet)
    return landscape, GB1_WT


def gb1_p_bound(phi, kT=0.59):
    """Fraction of GB1 bound to IgG given trait values.

    Parameters
    ----------
    phi : array_like
        Trait vector(s) ``[binding_energy, folding_energy]`` in kcal/mol;
        shape ``(2,)`` or ``(n, 2)``.
    kT : float
        Thermal energy scale in kcal/mol.

    Returns
    -------
    ndarray
        Fraction bound, in ``[0, 1]``.
    """
    phi = np.asarray(phi, dtype=float)
    dg_bind = phi[..., 0]
    dg_fold = phi[..., 1]
    return 1.0 / (1.0 + np.exp(dg_bind / kT) * (1.0 + np.exp(dg_fold / kT)))

"""Calls of the listed-change pin F456-223-phonopy-gamma (FIX2-P456k; Marcus's round 213, question 6 (a)): which modes at
Gamma `mace analyze phonopy`'s thermal properties sum, given the three acoustic modes' rounding noise of one sign.

phonopy sums a mode into Cv, F, S and E when its frequency is above the cutoff (no cutoff: above 0), so in 1.1.6 an
acoustic mode at Gamma whose noise came out positive (dev-intel18: +5.380e-08 and +8.478e-08 THz on phonopy's
NaCl-CRYSTAL example; dev-amd20 and dev-amd24: all three negative) was summed, R/N_q more in Cv for each. The call
builds a phonon stand-in (phonopy's run_mesh result: q-points and frequencies; a run_thermal_properties with or
without phonopy 4.8.6's exclude_gamma_acoustic) and applies `mace.phonopy_bridge.collect.gamma_acoustic_excluded`,
the arguments the product passes to run_thermal_properties, then phonopy's rule; no phonopy is needed. ``text``:
"plus" or "minus" (the noise's sign), "plus-new" with phonopy 4.8.6's exclude_gamma_acoustic."""
import numpy as np

#: the three acoustic modes' noise at Gamma (THz, dev-intel18's magnitudes) and three optical modes; a second q-point
GAMMA_NOISE = (5.141e-08, 5.380e-08, 8.478e-08)
GAMMA_OPTICAL = (4.45, 4.45, 7.40)
OTHER_Q = (1.21, 1.21, 2.30, 4.60, 4.60, 7.10)


class _Mesh:
    def __init__(self, sign):
        self.qpoints = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]])
        self.frequencies = np.array([[sign * f for f in GAMMA_NOISE] + list(GAMMA_OPTICAL), list(OTHER_Q)])


class _OldPhonon:
    """A phonopy without exclude_gamma_acoustic (before 4.8.6)."""
    def __init__(self, sign):
        self.mesh = _Mesh(sign)

    def run_thermal_properties(self, t_min=0, t_max=1000, t_step=10, temperatures=None, cutoff_frequency=None,
                               pretend_real=False, band_indices=None, is_projection=False):
        raise NotImplementedError


class _NewPhonon(_OldPhonon):
    def run_thermal_properties(self, t_min=0, t_max=1000, t_step=10, temperatures=None, cutoff_frequency=None,
                               pretend_real=False, band_indices=None, is_projection=False,
                               exclude_gamma_acoustic=False):
        raise NotImplementedError


def gamma_modes_summed(text):
    """[acoustic modes at Gamma summed, modes at Gamma summed, the argument passed] for the noise ``text``."""
    from mace.phonopy_bridge.collect import gamma_acoustic_excluded
    sign = 1.0 if text.startswith("plus") else -1.0
    phonon = (_NewPhonon if text.endswith("-new") else _OldPhonon)(sign)
    kw = gamma_acoustic_excluded(phonon)
    f = phonon.mesh.frequencies[0]
    acoustic = np.argsort(np.abs(f))[:3]
    if kw.get("exclude_gamma_acoustic"):
        summed = [i for i in range(len(f)) if i not in set(acoustic) and f[i] > 0]
    else:
        cut = kw.get("cutoff_frequency") or 0.0
        summed = [i for i in range(len(f)) if f[i] > cut]
    return [sum(1 for i in summed if i in set(acoustic)), len(summed), sorted(kw)]

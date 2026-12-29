# Energy references (eV/atom, VASP-PBE)

Rewritten for v1.2. All values come from Γ-point calculations with a 520 eV cutoff and the
same pseudopotentials as the amorphous cells. Three kinds of reference are used; do not mix
them.

**Correction to v1.1.** The v1.1 table gave −6.4141 eV/atom as the lowest amorphous energy of
GeO₂. That structure is a frame of a calculation that heats crystalline α-quartz, so it is a
crystal. The correct value is −6.3633 eV/atom, 50 meV/atom above α-quartz.

## 1. Relaxed crystal

| family | energy | structure |
|---|---|---|
| GeO₂ | −6.4133 | α-quartz (rutile type −6.4083: PBE misorders the two) |
| SiO₂ | −7.9045 | α-quartz (COD 5000035) |
| Si | −5.424 | diamond |
| TiO₂ | −8.946 | anatase (rutile −8.9095) |
| HfO₂ | −11.090 | monoclinic |
| NbO₂ | −9.2824 | crystal of the training data |
| ZrO₂ | −9.5936 | monoclinic |
| Ta₂O₅ | −9.7532 | B phase |
| Ti₄₄Ge₅₆O₂₀₀ | −7.559 | lowest training structure |
| Ta₄₀Zr₄₀O₁₈₀ | −9.6795 | 40 ZrO₂ (monoclinic) + 20 Ta₂O₅ (B phase) |

A 2×2×2 k-point mesh changes the adopted values by less than 1 meV/atom.

## 2. Lowest known amorphous structure

| family | energy | above the crystal | source |
|---|---|---|---|
| GeO₂ | −6.3633 | +0.050 | generated, DFT-relaxed |
| SiO₂ | −7.864 | +0.041 | training data |
| Si | −5.267 | +0.157 | training data |
| TiO₂ | −8.85477 | +0.091 | generated, DFT-relaxed |
| HfO₂ | −10.93669 | +0.153 | generated, DFT-relaxed |
| NbO₂ | −9.1401 | +0.142 | training data |
| ZrO₂ | −9.45167 | +0.142 | training data (36 structures) |
| Ta₂O₅ | −9.70360 | +0.050 | training data (18 structures) |
| Ta₄₀Zr₄₀O₁₈₀ | −9.57126 | +0.108 | generated, DFT-relaxed; a UMA melt-quench reaches −9.5731 |

## 3. Energy zero used by the models

A conditioned model must be given the excess energy above the lowest energy of its own
training data. For the production generator these values are GeO₂ −6.4138, TiO₂ −8.946,
Ti–Ge–O −7.559, HfO₂ −11.090, SiO₂ −7.864, Si −5.424, NbO₂ −9.2824 and Zr–Ta–O −9.5356.
They define the meaning of a request and are not physical references.

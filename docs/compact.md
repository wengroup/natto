# Compact coordinates

An ICT of weight $\ell$ has $3^\ell$ entries but only $2\ell + 1$ independent ones.
`natto.compact` stores $2\ell + 1$ literal components and builds every operator in
those coordinates, exactly.

## Which components

Write $T(a, b, c)$ for the component with $a$ indices $x$, $b$ indices $y$ and $c$
indices $z$. Tracelessness gives, for $c \ge 2$,

$$
T(a, b, c) = -T(a + 2, b, c - 2) - T(a, b + 2, c - 2),
$$

so every component reduces to those with at most one $z$ index. Those are kept, in
the order

$$
x^\ell,\ x^{\ell-1}y,\ \ldots,\ y^\ell,\quad x^{\ell-1}z,\ \ldots,\ y^{\ell-1}z,
$$

for example $(T_{xx}, T_{xy}, T_{yy}, T_{xz}, T_{yz})$ at weight two. Axes are
$x, y, z = 0, 1, 2$, the order of every natto array, and the Levi-Civita symbol has
$\varepsilon_{012} = +1$: the $(1, 1) \to 1$ coupling is the right-handed cross
product.

## Maps and metric

- The lift $U_\ell$ is an integer matrix with $T = U_\ell q$.
- The selection $S_\ell$ gathers $q = S_\ell T$, and $S_\ell U_\ell = I$. It does not
  project: gathering a tensor that is not symmetric and traceless gives the
  coordinates of a different ICT.
- The metric $G_\ell = U_\ell^{\mathsf T} U_\ell$ gives the Frobenius product,
  $\langle T, T' \rangle = q^{\mathsf T} G_\ell q'$. It is not the identity:
  $G_2$ has the cross term from $T_{zz} = -T_{xx} - T_{yy}$. A rotation acts by
  $D_\ell(R) = S_\ell R^{\otimes \ell} U_\ell$, with
  $D^{\mathsf T} G D = G$ and $D(R)^{-1} = D(R^{\mathsf T})$, not $D^{\mathsf T}$.

## Couplings and harmonics

`get_compact_coupling(l1, l2, l3)` is $S_{l_3} K (U_{l_1} \otimes U_{l_2})$, with $K$
the coupling operator in its Legendre normalization. Paths with odd
$l_1 + l_2 + l_3$ contain one Levi-Civita symbol and pick up $\det R$ under an
improper rotation; routing those into inversion or time-reversal sectors is up to
the model.

`get_compact_harmonic(ell)` is the Legendre-normalized harmonic of a unit vector as a
polynomial: a matrix over the degree-$\ell$ monomials $x^a y^b z^c$ of
`get_monomials(ell)`, including each monomial's multiplicity in the polyadic and the
trace projection.

## Physical tensors

`get_compact_extraction` and `get_compact_embedding` compose natto's extraction and
embedding operators with the selection and the lift. Summing the embeddings of every
weight and channel rebuilds the tensor. For the dual basis,
$\langle B_p U x, B_q U y \rangle = g_{pq}\, x^{\mathsf T} G_\ell y$ with $g$ the
channel Gram matrix of `get_gram_matrices`; for the orthonormal basis $g = I$.

.. _sar_bp_func:

sar_bp
#######

Synthetic aperture radar backprojection. The sar_bp operator is currently in the experimental
namespace as its API is subject to change.

.. versionadded:: head

.. doxygenfunction:: sar_bp(const ImageType &initial_image, const RangeProfilesType &range_profiles, const PlatPosType &platform_positions, const VoxLocType &voxel_locations, const RangeToMcpType &range_to_mcp, const SarBpParams &params)
.. doxygenenum:: matx::SarBpComputeType
.. doxygenenum:: matx::SarBpFeature
.. doxygenenum:: matx::SarBpPixelZMode
.. doxygenstruct:: matx::PropSarBpTaylorFastAddThirdOrder
.. doxygenstruct:: matx::PropSarBpPixelZIsZero
.. doxygenstruct:: matx::PropSarBpPixelZIsFixed
.. doxygenstruct:: matx::SarBpParams
   :members:
.. doxygenfunction:: matx::SarBpUsesPhaseLUT

TaylorFast Range Approximation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``SarBpComputeType::TaylorFast`` approximates the range from each pulse to each
pixel by expanding the range about a reference pixel for the current thread
block. The goal is to replace most per-pixel range work with arithmetic in a
local coordinate system, while computing the expensive reference quantities once
per pulse and per thread block. By default, ``TaylorFast`` keeps terms through
second order in the local pixel offset. Users can add the third-order term with
the ``PropSarBpTaylorFastAddThirdOrder`` property. The third-order term is most
useful for short stand-off ranges where the second-order approximation may not
provide sufficient accuracy.

The derivation of the Taylor approximation follows.
For pulse :math:`p`, let :math:`a_p` be the platform position and let :math:`m_p` be the
range to the motion compensation point. For image pixel position :math:`x`, the
range quantity used by backprojection is

.. math::

   \Delta R_p(x) = \|x - a_p\| - m_p.

For a thread block, choose a reference pixel :math:`x_0` near the center of the
block. Define

.. math::

   r_0 = x_0 - a_p, \qquad R_0 = \|r_0\|, \qquad u = \frac{r_0}{R_0},

where :math:`u` is the unit vector pointing from the platform position to the reference pixel. Hereafter, we generally drop
the :math:`p` subscript for brevity. For any pixel in the same thread block, write its local offset as

.. math::

   d = x - x_0.

Then the exact range to the pixel is

.. math::

   R(d) = \|r_0 + d\| = \|(x_0 - a_p) + (x - x_0)\| = \|x - a_p\|.

Decompose :math:`d` into the component along :math:`u` and the component perpendicular
to :math:`u`:

.. math::

   s = u \cdot d.

Here, :math:`s` is the signed scalar projection of :math:`d` along :math:`u` and :math:`u` is the
along-range direction. The perpendicular, or cross-range, vector
is then :math:`d - s u`. The squared norm of this perpendicular component is:

.. math::

   \begin{aligned}
   \|d - s u\|^2
     &= d \cdot d - 2s(u \cdot d) + s^2(u \cdot u) \\
     &= \|d\|^2 - 2s(u \cdot d) + s^2 \\
     &= \|d\|^2 - 2s^2 + s^2 \\
     &= \|d\|^2 - s^2
   \end{aligned}

We denote this squared norm term as :math:`q`:

.. math::

   q = \|d\|^2 - s^2.

Mathematically, :math:`q` is the squared perpendicular distance from the local pixel
to the pulse-to-reference-pixel line. With these definitions, recall that
:math:`R(d) = \|r_0 + d\|`. Thus,

.. math::

   \begin{aligned}
   R(d)^2 &= \|r_0 + d\|^2 \\
          &= \|R_0 u + d\|^2 = (R_0 u + d) \cdot (R_0 u + d) \\
          &= R_0^2 (u \cdot u) + 2 R_0 (u \cdot d) + d \cdot d \\
          &= R_0^2 + 2 R_0 s + \|d\|^2 \\
          &= R_0^2 + 2 R_0 s + s^2 + q \\
          &= (R_0 + s)^2 + q
   \end{aligned}

where we used :math:`q = \|d\|^2 - s^2` and thus :math:`\|d\|^2 = s^2 + q`.

Finally,

.. math::

   R(d) = \sqrt{(R_0 + s)^2 + q}.

:math:`R(d)` is the exact range to the pixel :math:`x` and the range difference relative to the block reference is

.. math::

   \Delta R(d) = R(d) - R_0.

We started this section with the differential range from pixel :math:`x` to the motion compensation range
:math:`m_p`. We can now write this as:

.. math::

   \begin{aligned}
   \Delta R_p(x) &= \|x - a_p\| - m_p \\
                 &= R_p(x) - m_p \\
                 &= (R_0 + \Delta R(d)) - m_p \\
                 &= \Delta R(d) + (R_0 - m_p)
   \end{aligned}

The bin coordinate for pixel :math:`x` is typically:

.. math::

   b(x) = \frac{\Delta R_p(x)}{\Delta r} + b_{\mathrm{offset}}

Here :math:`\Delta r` is the range-bin spacing and :math:`b_{\mathrm{offset}}` is the centered
range-bin offset used by the SAR backprojection operator. Range profiles are expected to use
the FFT-shift convention, so zero differential range is at
:math:`b_{\mathrm{offset}} = \lfloor N/2 \rfloor` for :math:`N` range bins. We can now
reformulate this as:

.. math::

   \begin{aligned}
   b(x) &= \frac{\Delta R_p(x)}{\Delta r} + b_{\mathrm{offset}} \\
        &= \frac{\Delta R(d) + (R_0 - m_p)}{\Delta r} + b_{\mathrm{offset}} \\
        &= \frac{\Delta R(d)}{\Delta r} + \frac{R_0 - m_p}{\Delta r} + b_{\mathrm{offset}}
   \end{aligned}

We can precompute the right-hand terms as:

.. math::

   b_0 = \frac{R_0 - m_p}{\Delta r} + b_{\mathrm{offset}}

and thus:

.. math::

   b(x) = b_0 + \frac{\Delta R(d)}{\Delta r}

The following sections derive an approximation of :math:`\Delta R(d)` using a Taylor series expansion.

Derivation of the Taylor Expansion
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Starting from

.. math::

   R(d) = \sqrt{R_0^2 + 2 R_0 s + \|d\|^2},

factor out :math:`R_0`:

.. math::

   R(d)
     = R_0
       \sqrt{1 + \frac{2s}{R_0} + \frac{\|d\|^2}{R_0^2}}.

Let

.. math::

   y = \frac{2s}{R_0} + \frac{\|d\|^2}{R_0^2}.

The scalar Taylor series is applied to the one-variable function
:math:`f(y) = \sqrt{1 + y}` about :math:`y = 0`:

.. math::

   f(y) = \sqrt{1 + y}
     = 1 + \frac{y}{2} - \frac{y^2}{8} + \frac{y^3}{16}
       + O(y^4),

so

.. math::

   R(d)
     = R_0
       \left(
         1 + \frac{y}{2} - \frac{y^2}{8} + \frac{y^3}{16}
       \right)
       + O(R_0 y^4).

The order used by ``TaylorFast`` is not the number of scalar Taylor-series
terms retained in :math:`f(y)`. It is the order in the local pixel offset
:math:`d`. Recall that :math:`s = u \cdot d`, so :math:`s` is linear in :math:`d`.

The following table shows how the scalar Taylor-series terms contribute to the
local-offset orders used by the ``TaylorFast`` approximation.

.. list-table::
   :header-rows: 1
   :widths: 24 42 34

   * - Scalar term
     - Contribution
     - Local-offset order
   * - :math:`R_0`
     - :math:`R_0`
     - Zeroth order. This is the reference range and cancels in :math:`\Delta R(d) = R(d) - R_0`.
   * - :math:`R_0 y / 2`
     - :math:`s + \dfrac{s^2 + q}{2R_0}`
     - First-order term :math:`s`; second-order term :math:`(s^2 + q)/(2R_0)`.
   * - :math:`-R_0 y^2 / 8`
     - :math:`-\dfrac{s^2}{2R_0} - \dfrac{s(s^2 + q)}{2R_0^2} + O(d^4)`
     - Second-order term :math:`-s^2/(2R_0)`; third-order term :math:`-s(s^2 + q)/(2R_0^2)`.
   * - :math:`R_0 y^3 / 16`
     - :math:`\dfrac{s^3}{2R_0^2} + O(d^4)`
     - Third-order term :math:`s^3/(2R_0^2)`.

The first-order local-offset term is therefore

.. math::

   s.

The second-order local-offset terms are

.. math::

   R_0
   \left(
     \frac{s^2 + q}{2 R_0^2}
     - \frac{4s^2}{8 R_0^2}
   \right)
   =
   \frac{q}{2 R_0}.

The third-order local-offset terms are

.. math::

   R_0
   \left(
     -\frac{4s(s^2 + q)}{8 R_0^3}
     + \frac{8s^3}{16 R_0^3}
   \right)
   =
   -\frac{s q}{2 R_0^2}.

Combining terms gives

.. math::

   R(d)
     =
     R_0
     + s
     + \frac{q}{2 R_0}
     - \frac{s q}{2 R_0^2}
     + O\left(\frac{\|d\|^4}{R_0^3}\right).

Equivalently, the local range delta is

.. math::

   \Delta R(d)
     =
     s
     + \frac{q}{2 R_0}
     - \frac{s q}{2 R_0^2}
     + O\left(\frac{\|d\|^4}{R_0^3}\right).


Second-Order Approximation
^^^^^^^^^^^^^^^^^^^^^^^^^^

The second-order approximation keeps the linear along-range term and the
quadratic cross-range correction:

.. math::

   \Delta R(d)
     =
     s + \frac{q}{2 R_0}.

We then compute the bin coordinate as

.. math::

   b(d) \approx b_0 + \frac{1}{\Delta r}
            \left(s + \frac{q}{2R_0}\right).

The leading omitted term is

.. math::

   \epsilon(d)
     \approx
     -\frac{s q}{2 R_0^2}.

This is the default ``TaylorFast`` implementation. It is most accurate when the pixel block
is small relative to the platform stand-off range and when the along-range
offset :math:`s` remains small.

Third-Order Approximation
^^^^^^^^^^^^^^^^^^^^^^^^^

The ``PropSarBpTaylorFastAddThirdOrder`` property instantiates a ``TaylorFast``
kernel variant that also keeps the cubic term:

.. math::

   \Delta R(d)
     =
     s
     + \frac{q}{2 R_0}
     - \frac{s q}{2 R_0^2}.

The corresponding bin coordinate is

.. math::

   b(d) \approx b_0 + \frac{1}{\Delta r}
            \left(
              s
              + \frac{q}{2R_0}
              - \frac{s q}{2R_0^2}
            \right).

With the third-order term included, the leading omitted fourth-order terms are

.. math::

   \epsilon(d)
     \approx
     \frac{s^2 q}{2 R_0^3}
     - \frac{q^2}{8 R_0^3}.

Compared to the second-order form, this requires additional per-pixel arithmetic
and will thus have correspondingly lower throughput than the second-order form.
Keeping the third-order term avoids the short-range accuracy loss that occurs when
the image block is large relative to :math:`R_0` or when the platform is close enough
that the :math:`s q / R_0^2` term is no longer negligible.

Accuracy Considerations
^^^^^^^^^^^^^^^^^^^^^^^

The approximation is local to a thread block. Its accuracy depends on the ratio
between the maximum local pixel offset and :math:`R_0`. For satellite-scale data,
:math:`R_0` is typically very large compared to the dimensions of a CUDA thread block, so
the second-order approximation is likely sufficient. It is an assumption that adjacent
pixels are spatially near one another and thus a compact pixel tile has a relatively small
spatial extent.

For shorter stand-off ranges, larger image tiles, or geometries where the look direction varies rapidly across
a thread block, the third-order term becomes more important. The third-order
property uses a separate kernel instantiation, which avoids a run-time order
dispatch inside the backprojection kernel.

``TaylorFast`` also requires that, for every pulse, each pixel lie within
:math:`2^{22}` (4,194,304) range bins of its thread block's reference pixel.
Pixels beyond that limit are backprojected from the wrong range bins without
an error, although the reads stay within the range profile. The limit is far
larger than the local offsets for which the approximation is accurate: with
0.1 m range bins, it corresponds to more than 400 km of range within one
thread block.

TaylorFast Phase Synthesis
~~~~~~~~~~~~~~~~~~~~~~~~~~

Each backprojected sample is multiplied by the phase factor
:math:`e^{i\phi}` with :math:`\phi = \alpha (b - b_{\mathrm{offset}})`, where
:math:`\alpha = 4 \pi f_c \Delta r / c` is the phase advance per range bin and
:math:`b` is the sample's range-bin coordinate. The full angle spans many
revolutions, so it cannot be formed directly in single precision. The other
reduced-precision compute types gather the integer-bin phase from a
precomputed lookup table (the ``PhaseLUTOptimization`` feature). ``TaylorFast``
instead synthesizes the phase from quantities it already has, and so ignores
the feature.

``TaylorFast`` splits each pixel's bin as :math:`b = J + n + w`, where
:math:`J` is the per-pulse integer bin of the thread block's reference pixel,
:math:`n` is the pixel's integer offset from it, and :math:`w` is the
interpolation weight. Then

.. math::

   \phi = \alpha (J - b_{\mathrm{offset}}) + \alpha n + \alpha w,

and each term may be reduced modulo :math:`2\pi` independently.

- With :math:`\alpha / 2\pi = h + \rho_{\mathrm{frac}}` revolutions per bin and
  :math:`h` an integer, only :math:`\rho_{\mathrm{frac}}` matters for an
  integer number of bins. It is quantized once on the host as the fixed-point
  fractions :math:`Q` (32 bits) and :math:`Q_{64}` (64 bits), in which one
  revolution is :math:`2^{32}` and :math:`2^{64}`, respectively.
- The reference term :math:`\alpha (J - b_{\mathrm{offset}})` is formed once per
  pulse per thread block as the ``uint64_t`` product
  :math:`Q_{64} (J - b_{\mathrm{offset}})`, whose upper 32 bits give a 32-bit
  binary angle in which one revolution is :math:`2^{32}` ticks. Truncating
  rather than rounding to ticks costs at most one tick
  (:math:`1.5 \times 10^{-9}` rad).
- The integer-bin phase is the ``uint32_t`` product :math:`Q n`. Rounding
  :math:`\rho_{\mathrm{frac}}` to :math:`Q` leaves at most half a tick of error
  per bin, so this term's error grows with :math:`|n|`, up to
  :math:`|n| \pi / 2^{32}` rad (about :math:`10^{-6}` rad for
  :math:`|n| \approx 1300`).
- In both products, unsigned wraparound performs the reduction modulo one
  revolution exactly, including for negative offsets.
- The reference ticks and :math:`Q n` are added as integers, converted to
  the units of the fast sine/cosine intrinsic (revolutions or radians; see
  :ref:`sar_bp_fast_sincos`), and the fractional-bin term :math:`\alpha w`
  is added in single precision, in the same units, before the sine/cosine
  evaluation. In revolutions, the conversion rounds to the nearest
  :math:`2^{-23}` revolution and contributes at most :math:`2^{-24}`
  revolution (:math:`3.7 \times 10^{-7}` rad) of phase error. The addition
  of :math:`\alpha w` contributes at most
  :math:`2^{-24} (2 + |\alpha w| / 2\pi)` revolution, which grows with
  :math:`|\alpha w|`.

The same :math:`n` and :math:`w` select and weight the two range-profile
samples used for linear interpolation. ``TaylorFast`` therefore reads no
lookup table, allocates no workspace for one, and needs no complex multiply to
apply the integer-bin phase.

.. _sar_bp_fast_sincos:

Fast Sine/Cosine and CUDA Toolkit Version
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The single-precision phase evaluations (the per-sample fractional-bin phase
increment applied with ``PhaseLUTOptimization`` in the ``Float``, ``Mixed``,
and ``FloatFloat`` compute types, and the synthesized phase in ``TaylorFast``)
use a fast hardware sine/cosine approximation. Which intrinsic is used depends
on the CUDA toolkit:

- With CUDA 13.5 or later, MatX forms these phases in revolutions and uses
  ``__sincos2pif``. This saves one multiply per pixel per pulse compared with
  ``__sincosf``, which scales its radian argument by :math:`1/2\pi` before
  the hardware evaluation.
- With earlier toolkits, MatX forms the phases in radians and uses
  ``__sincosf``.

The two paths have the same magnitude error, but the revolution path avoids
the rounding of the :math:`1/2\pi` prescale. This rounding dominates the phase
error when the argument spans many revolutions, as the fractional-bin term
does at X band. Images formed by these compute types are therefore slightly
more accurate, and not bit-identical, when built with CUDA 13.5 or later. The
``Double`` compute type and the direct (non-LUT) phase paths use full-accuracy
sine/cosine and are unaffected.

Pixel Height (Z) Assumptions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

SAR images are frequently formed on a flat focal plane, so every output pixel
shares the same height (z) coordinate -- very often ``z = 0`` (a ground plane at
the reference height). When that holds, the per-pulse, per-pixel range
computation carries a redundant pixel-z term that can be elided. MatX exposes
this as two opt-in, compile-time properties:

- ``PropSarBpPixelZIsZero`` asserts that every pixel has ``z = 0``. The kernel
  drops the pixel-z term from the per-pulse range computation.
- ``PropSarBpPixelZIsFixed`` asserts that every pixel shares one (arbitrary,
  possibly non-zero) z value. On the shared-cache compute paths the uniform
  per-pulse z contribution is hoisted out of the per-pixel inner loop.

Both are *compile-time assumptions that are not validated at run time*; set one
only when it actually holds for the supplied ``voxel_locations``. With neither
property set (the default), each pixel may have a distinct z coordinate, which is
the correct choice for terrain- or DEM-based focusing. If both are set,
``PropSarBpPixelZIsZero`` (the stronger assumption) takes precedence. Callers who
set neither are unaffected: the default kernel is unchanged, and only the
variants you opt into are additionally instantiated.

Whether ``z`` is literally ``0``/constant depends on the coordinate frame of
``voxel_locations``. A flat focal plane expressed in a scene-local East-North-Up
frame (height along z) satisfies these assumptions, whereas a grid expressed in
ECEF generally does not, since even a flat plane then has all three coordinates
varying per pixel.

Examples
~~~~~~~~

.. literalinclude:: ../../../../test/00_transform/SarBp.cu
   :language: cpp
   :start-after: example-begin sar-bp-1
   :end-before: example-end sar-bp-1
   :dedent:

The ``PropSarBpTaylorFastAddThirdOrder`` property is a compile-time MatX operator property. The compute type is
selected separately through ``SarBpParams``; the property only adds the
third-order term to a ``TaylorFast`` launch:

.. literalinclude:: ../../../../test/00_transform/SarBp.cu
   :language: cpp
   :start-after: example-begin sar-bp-2
   :end-before: example-end sar-bp-2
   :dedent:

The property only affects ``SarBpComputeType::TaylorFast``. Other compute types
continue to use their ordinary kernel instantiations.

When the image is formed on the ``z = 0`` plane, the ``PropSarBpPixelZIsZero``
property lets the kernel skip the pixel-z term in the per-pulse range
computation. Like ``PropSarBpTaylorFastAddThirdOrder``, it is a compile-time
property applied to the operator, independent of the compute type selected
through ``SarBpParams``:

.. literalinclude:: ../../../../test/00_transform/SarBp.cu
   :language: cpp
   :start-after: example-begin sar-bp-3
   :end-before: example-end sar-bp-3
   :dedent:

``PropSarBpPixelZIsFixed`` is the analogous property for a constant, non-zero
focal-plane height. These assumptions are not validated at run time, so set them
only when the supplied voxel z coordinates actually satisfy them.

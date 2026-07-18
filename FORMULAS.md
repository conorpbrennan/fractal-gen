# Candidate fractal formulas beyond `z -> z^p + c`

Proposal deliverable (no code). The engine's constraint is not "is it pretty"
but **is it perturbation-friendly** -- the whole tier A/B/C architecture assumes:

1. A **bounded reference orbit** `Z_n` (current storage buffer holds `|Z_n|<=256`
   as plain double-float; promoted to floatexp on read).
2. A **delta recurrence** `d_{n+1} = f(Z_n, d_n) + dc` that is cancellation-free
   (so the small per-pixel delta keeps its significant bits).
3. Ideally a **polynomial** map, so the delta is a finite binomial (M6a) and a
   **series approximation** in `dc` exists (M7 -> tier C).

Formulas are grouped by how well they fit that gate. Aesthetic claims follow the
deep-zoom literature: K.I. Martin (SuperFractalThing, the original
perturbation+series-approximation note), Robert Munafo (mrob.com Mandelbrot
encyclopedia / naming), Pauldelbrot (glitch criterion) and Zhuoran (rebasing) --
both already in this engine's lineage -- and Karl Runmo / "Claude" (Kalles
Fraktaler), the reference deep-zoom renderer that ships most of these.

---

## Tier 1 -- drop-in now: polynomial / abs-variant quadratics

These reuse almost all existing machinery. The reference orbit stays bounded,
the delta stays cancellation-free, and (for the pure-polynomial ones) M7 series
approximation applies unchanged. Best beauty-to-effort ratio -- do these first.

### Burning Ship -- `z -> (|Re z| + i|Im z|)^2 + c`
The most famous "next" fractal after Mandelbrot. The absolute-value fold breaks
the conformal symmetry, producing the "ship" hull, antenna/rigging filaments,
and dense organic superstructures that look mechanical and alive at once. Deep
zoom reveals repeating armadas. **Feasibility: high.** The map is quadratic in
the folded variable; perturbation is standard and well-documented in Kalles
Fraktaler. The one subtlety: `|Re(Z+d)| = sign(Re Z)*Re d` only while the sign
doesn't flip, so the delta step carries the reference's component signs and must
detect a sign flip (analogous to rebasing). No new numeric types needed --
reuses the existing floatexp df suite.

### Tricorn / Mandelbar -- `z -> conj(z)^2 + c`
Complex conjugation before squaring. Produces a striking 3-fold-symmetric
"tricorn" with smooth scalloped edges and delicate connecting filaments -- a
calmer, more classical beauty than the Ship. **Feasibility: high.** Quadratic;
the conjugate just flips the sign of the imaginary part in the delta recurrence.

### Celtic / Buffalo / Perpendicular / Heart family
All are one-line abs-variants of the quadratic (abs on Re only, Im only, or on
the output real part). Munafo/Kalles catalogue ~a dozen. Each has a distinct
signature (Celtic's cardioid cusps, Buffalo's horned bulbs). **Feasibility:
high** -- once Burning Ship's sign-tracking delta exists, these are enum
variants over "which components get `abs`".

**Recommended packaging:** a `Formula` enum in `RenderParams` (like `p_re/p_im`
today), threaded through `Uniforms` + `SolveKey` + `ReferenceOrbit::compute` and
a `select` in the WGSL solve kernel. This is the same seam M6a used for `p`.

---

## Tier 2 -- moderate work: extra state or higher-degree polynomials

### Phoenix -- `z_{n+1} = z_n^2 + c + p * z_{n-1}`
Uses the *previous* iterate. Yields flowing, feather/flame-like Julia structures
with a swept, dynamic quality unlike anything in the Mandelbrot family.
**Feasibility: moderate.** The reference orbit stores two terms `(Z_n, Z_{n-1})`
and the delta recurrence becomes a coupled pair `(d_n, d_{n-1})`. Bounded orbit,
cancellation-free -- fits the engine, just a wider state vector.

### Higher-degree / lacunary polynomials -- e.g. `z -> z^2 + z^3/scale + c`
Sums of powers. Already within M6a's integer-power binomial machinery if
generalized from a single `z^p` to a small polynomial in `z`. Aesthetically
gives multibrot-like symmetry breaking with asymmetric bud placement.
**Feasibility: moderate** -- the delta is a sum of binomials; series
approximation (M7) still applies since it's polynomial.

---

## Tier 3 -- research-grade: rational maps

### Nova / relaxed Newton -- `z -> z - a*(z^p - 1)/(p*z^{p-1}) + c`
Root-basin fractals: smooth Newton basins (three or more coloured "petals" for
`p=3`) laced with Julia-like fractal boundaries. A completely different, softer
aesthetic -- watercolour basins rather than lightning filaments.
**Feasibility: research-grade.** Rational map -> the delta needs a
division (`fe_div`/`df_div` -- note M6b tier-B already introduces these), and the
reference orbit can pass near poles (`z -> 0`), which needs guarding. No simple
escape-radius bailout; colour by which root the orbit converges to.

### Magnet I / II -- e.g. `z -> ((z^2 + c - 1)/(2z + c - 2))^2`
From renormalization of the Ising model. Metallic, organic "magnet" bulbs.
**Feasibility: research-grade** for the same reason (rational + division in the
delta).

---

## Tier 4 -- needs different machinery (note, don't build now)

### Transcendental -- `z -> c*sin(z)`, `c*exp(z)`, `z -> z - tan(z)`, etc.
Infinitely detailed, ethereal, non-repeating textures. **But** they break two
core engine assumptions: the reference orbit is **unbounded** (so the 256-cap
double-float storage and floatexp-of-df delta don't hold), and there is **no
finite escape radius** -- escape is defined by the imaginary part running to
infinity, not `|z|>R`. Deep zoom on transcendental maps is a separate research
area (unbounded-orbit perturbation) and does not fit tier A/B/C as built. Worth a
DIRECT-tier-only "gallery mode" someday, but not perturbation deep zoom.

---

## Recommendation

Ship **Tier 1** as a single `Formula` enum feature: Burning Ship + Tricorn +
the abs-family. It is the biggest aesthetic payoff for the least new numerics
(no new precision types, reuses the M6a `p`-plumbing seam), it deep-zooms on the
existing tier A/B, and M7 series approximation extends to the polynomial ones
for free. Phoenix is the natural Tier-2 follow-up. Treat Nova/Magnet and the
transcendental maps as explicitly out of the current perturbation scope until
the division-in-delta path (started in M6b tier-B) and an unbounded-orbit
strategy exist.

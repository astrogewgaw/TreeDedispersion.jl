"""
    TreePlan(
        fₕ, Δf, nf, δt; regrid = true, ntree = nextpow(2, nf), dmₕ = nothing,
        nlevels = nothing
    )
    TreePlan(spec::DynamicSpectrum; kw...)

Precomputed tables for Taylor tree dedispersion of `nf` channels, sampled every
`δt` seconds.

Channel `c` (`1 ≤ c ≤ nf`) is centred at `fₕ - (c - 1) * Δf / nf` MHz, so `fₕ`
is the centre of the highest channel and `Δf` is the total bandwidth; `fₗ` is
the centre of the lowest channel. The channels are summed into the `N = ntree`
rows of the tree (a power of two), row 0 at the top of the band:

  - With `regrid = true` (the default), channel `c` goes to the row nearest to
    its place on a grid uniform in `f⁻²`, `round((f⁻² - fₕ⁻²) / (fₗ⁻² - fₕ⁻²) *
    (N - 1))`. A dispersed pulse then lies on a straight line across the rows.
    Channels that share a row are summed, and rows that no channel lands on are
    left empty. Raising `ntree` above `nf` makes channels share rows less often.
  - With `regrid = false`, channel `c` is row `c - 1`, with empty rows below
    the band up to `N`, as in SIGPROC's `tree`. The tree then follows lines
    straight in frequency, not in `f⁻²`.

The tree sums row `r` at a lag of `L(r, k)` samples for its output `k`, `0 ≤ k
< N`: a staircase approximation to `k r / (N - 1)`, with `L(0, k) = 0` and
`L(N - 1, k) = k`. Output `k` is at DM `k * δdm`, where `δdm` is the DM whose
delay from `fₕ` to `fₗ` is one sample (`regrid = true`). With `regrid =
false`, `δdm` is scaled by `(nf - 1) / (N - 1)`, the lag of the lowest channel
per unit of `k`.

Higher DMs are reached by repeating the tree at coarser time resolutions. Level
`i` (`1 ≤ i ≤ nlevels`) sums every `2^(i - 1)` adjacent samples first, and
keeps outputs `N ÷ 2 ≤ k < N` when `i > 1`, at DMs `k * 2^(i - 1) * δdm`. Pass
`dmₕ` to get just enough levels to reach that DM, or `nlevels` to set their
number; the default is a single level.
"""
struct TreePlan <: AbstractDedispersionPlan
    nf::Int
    ntree::Int
    nstages::Int
    nlevels::Int
    regrid::Bool
    rows::Vector{Int}       # 0-based tree row of each channel
    rowptr::Vector{Int}     # channels in row r: rowchans[rowptr[r+1]:rowptr[r+2]-1]
    rowchans::Vector{Int}
    δdm::Float64
end

function TreePlan(
        fₕ::Real,
        Δf::Real,
        nf::Integer,
        δt::Real;
        regrid::Bool = true,
        ntree::Integer = nextpow(2, max(nf, 2)),
        dmₕ::Union{Nothing, Real} = nothing,
        nlevels::Union{Nothing, Integer} = nothing,
    )
    fₗ = checkband(fₕ, Δf, nf, δt; minchans = 2, strict = true)
    ntree ≥ 2 && ispow2(ntree) ||
        throw(ArgumentError("ntree must be a power of two, at least 2, got $ntree"))
    regrid ||
        ntree ≥ nf ||
        throw(
        ArgumentError(
            "without regridding, ntree = $ntree must be at least nf = $nf"
        ),
    )
    isnothing(dmₕ) ||
        isnothing(nlevels) ||
        throw(ArgumentError("give dmₕ or nlevels, not both"))
    isnothing(nlevels) ||
        nlevels ≥ 1 ||
        throw(ArgumentError("need at least one level, got nlevels = $nlevels"))
    isnothing(dmₕ) ||
        dmₕ ≥ 0 ||
        throw(ArgumentError("DMs must be non-negative, got dmₕ = $dmₕ"))

    N = Int(ntree)
    freq(c) = chanfreq(fₕ, Δf, nf, c)
    span = inv(fₗ)^2 - inv(fₕ)^2
    rows = if regrid
        [round(Int, (inv(freq(c))^2 - inv(fₕ)^2) / span * (N - 1)) for c in 1:nf]
    else
        collect(0:(nf - 1))
    end

    order = sortperm(rows)                  # stable, so channels keep their order
    rowptr = zeros(Int, N + 1)
    rowptr[1] = 1
    for r in rows
        rowptr[r + 2] += 1
    end
    cumsum!(rowptr, rowptr)

    δdm = δt / (𝓓 * span) * (regrid ? 1 : (nf - 1) / (N - 1))
    L = if !isnothing(nlevels)
        Int(nlevels)
    elseif isnothing(dmₕ)
        1
    else
        L = 1
        while (N - 1) * 2^(L - 1) * δdm < dmₕ
            L += 1
        end
        L
    end
    return TreePlan(nf, N, trailing_zeros(N), L, regrid, rows, rowptr, order, δdm)
end

"""Number of channels of `plan`."""
nchans(plan::TreePlan) = plan.nf

"""Number of levels, each at twice the sampling time of the last, in `plan`."""
nlevels(plan::TreePlan) = plan.nlevels

"""
    kmin(plan, i)

Smallest tree output kept at level `i`: all of them at level 1, and the upper
half at the coarser levels, whose lower half the finer levels already cover.
"""
kmin(plan::TreePlan, i::Integer) = i == 1 ? 0 : plan.ntree ÷ 2

"""Number of DM trials at level `i` of `plan`."""
ndms(plan::TreePlan, i::Integer = 1) = plan.ntree - kmin(plan, i)

"""
    dms(plan, i = 1)

DMs (pc cm⁻³) of the outputs at level `i` of `plan`, one per column.
"""
function dms(plan::TreePlan, i::Integer = 1)
    return (kmin(plan, i):(plan.ntree - 1)) .* (2^(i - 1) * plan.δdm)
end

"""
    nsamples(plan, nt, i = 1)

Number of fully dedispersed output samples at level `i` from `nt` input
samples: the number of whole samples there, `fld(nt, 2^(i - 1))`, less the
largest lag in the tree, `ntree - 1`.
"""
function nsamples(plan::TreePlan, nt::Integer, i::Integer = 1)
    return fld(nt, 2^(i - 1)) - (plan.ntree - 1)
end

function Base.show(io::IO, plan::TreePlan)
    return print(
        io,
        "TreePlan(",
        plan.nf,
        " channels in ",
        plan.ntree,
        " rows",
        plan.regrid ? ", regridded" : "",
        ", ",
        plan.nlevels,
        plan.nlevels == 1 ? " level" : " levels",
        ", DMs up to ",
        last(dms(plan, plan.nlevels)),
        ")",
    )
end

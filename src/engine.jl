"""Samples per time tile: the output length of one unit of work."""
const TIMETILE = 1024

"""
    chunksize(N)

Output samples dedispersed per pass over the intermediate array, which holds
`chunksize(N) + N - 1` samples of all `N` rows. Each pass recomputes `N - 1`
samples of the first half of the tree, so a chunk is several times longer than
that.
"""
chunksize(N::Int) = max(4N, 16384)

"""
    level!(out, X, plan, i)

Level `i` of the tree on the time-first `nx × nf` data `X`, at that level's
resolution, into `out`, of size `(nx - ntree + 1) × ndms(plan, i)`.

The tree of rank `n` is split as pirate's notes do, into ranks `m = n ÷ 2` and
`n' = n - m`, with `G = 2^m` and `H = 2^n'`. Output `k = d H + k'` sums row
`g G + j` at lag

    L(g G + j, k) = L(j, d) + d g + L(g, k')

so the tree runs in two phases, each made of small independent trees:

 1. For each of the `H` groups of `G` adjacent rows, a tree of rank `m` (lags
    `L(j, d)`), into the intermediate array `Y`.
 2. For each `d`, the `H` groups' outputs `d`, each lagged by `d g`, through a
    tree of rank `n'` (lags `L(g, k')`).

Each unit of work is one tree over one time tile, small enough to stay in cache.
The data is processed in chunks of [`chunksize`](@ref) outputs, to bound the
size of `Y`.
"""
function level!(out::AbstractMatrix{A}, X::AbstractMatrix, plan::TreePlan, i::Int) where {A}
    N, n = plan.ntree, plan.nstages
    m = n ÷ 2
    G = 1 << m
    k₀ = kmin(plan, i)
    nout = size(out, 1)
    T = chunksize(N)
    Y = Matrix{A}(undef, min(T, nout) + N - G, N)
    for t₀ in 0:T:(nout - 1)
        cnt = min(T, nout - t₀)
        Xc = view(X, (t₀ + 1):(t₀ + cnt + N - 1), :)
        Yc = view(Y, 1:(cnt + N - G), :)
        groups!(Yc, Xc, plan, m)
        combine!(view(out, (t₀ + 1):(t₀ + cnt), :), Yc, m, n - m, k₀)
    end
    return out
end

"""Scratch for one task: two buffers for a tree of up to `2^r` rows."""
function treescratch(::Type{A}, r::Int) where {A}
    return _ -> (
        Matrix{A}(undef, TIMETILE + (1 << r) - 1, 1 << r),
        Matrix{A}(undef, TIMETILE + (1 << r) - 1, 1 << r),
    )
end

"""
    groups!(Y, X, plan, m)

Phase 1 of [`level!`](@ref): the channels of `X` summed into the tree's rows,
and every group of `2^m` rows through a tree of rank `m`. Column `g G + d + 1`
of `Y` gets output `d` of group `g`.
"""
function groups!(Y::AbstractMatrix{A}, X::AbstractMatrix, plan::TreePlan, m::Int) where {A}
    G = 1 << m
    ny = size(Y, 1)
    ntiles = cld(ny, TIMETILE)
    ngroups = plan.ntree ÷ G
    tforeach(
        ntiles * ngroups; scratch = treescratch(A, max(m, plan.nstages - m))
    ) do u, (S₁, S₂)
        g = (u - 1) % ngroups
        t₀ = ((u - 1) ÷ ngroups) * TIMETILE
        cnt = min(TIMETILE, ny - t₀)
        @inbounds for j in 0:(G - 1)
            loadrow!(S₁, j + 1, X, plan, g * G + j, t₀, cnt + G - 1)
        end
        R = tree!(S₁, S₂, m, cnt + G - 1)
        @inbounds for d in 0:(G - 1)
            @simd for t in 1:cnt
                Y[t₀ + t, g * G + d + 1] = R[t, d + 1]
            end
        end
    end
    return Y
end

"""
    loadrow!(S, col, X, plan, r, t₀, n)

`S[t, col] = Σ_c X[t₀ + t, c]` for `t ∈ 1:n`, over the channels `c` in tree
row `r`, or zero if there are none.
"""
@inline function loadrow!(
        S::AbstractMatrix{A},
        col::Int,
        X::AbstractMatrix,
        plan::TreePlan,
        r::Int,
        t₀::Int,
        n::Int,
    ) where {A}
    lo, hi = plan.rowptr[r + 1], plan.rowptr[r + 2] - 1
    if lo > hi
        @inbounds @simd for t in 1:n
            S[t, col] = zero(A)
        end
        return S
    end
    c = plan.rowchans[lo]
    @inbounds @simd for t in 1:n
        S[t, col] = A(X[t₀ + t, c])
    end
    for q in (lo + 1):hi
        c = plan.rowchans[q]
        @inbounds @simd for t in 1:n
            S[t, col] += A(X[t₀ + t, c])
        end
    end
    return S
end

"""
    combine!(out, Y, m, n′, k₀)

Phase 2 of [`level!`](@ref): for each `d`, output `d` of every group `g`,
lagged by `d g`, through a tree of rank `n′`. Output `k = d 2^n′ + k′` goes to
column `k - k₀ + 1` of `out` if `k ≥ k₀`.
"""
function combine!(
        out::AbstractMatrix{A}, Y::AbstractMatrix{A}, m::Int, n′::Int, k₀::Int
    ) where {A}
    G, H = 1 << m, 1 << n′
    nout = size(out, 1)
    ntiles = cld(nout, TIMETILE)
    d₀ = k₀ ÷ H                         # trees with no output k ≥ k₀ are skipped
    nd = G - d₀
    tforeach(ntiles * nd; scratch = treescratch(A, max(m, n′))) do u, (S₁, S₂)
        d = d₀ + (u - 1) % nd
        t₀ = ((u - 1) ÷ nd) * TIMETILE
        cnt = min(TIMETILE, nout - t₀)
        @inbounds for g in 0:(H - 1)
            o = t₀ + d * g
            col = g * G + d + 1
            @simd for t in 1:(cnt + H - 1)
                S₁[t, g + 1] = Y[o + t, col]
            end
        end
        R = tree!(S₁, S₂, n′, cnt + H - 1)
        @inbounds for k′ in 0:(H - 1)
            k = d * H + k′
            k ≥ k₀ || continue
            @simd for t in 1:cnt
                out[t₀ + t, k - k₀ + 1] = R[t, k′ + 1]
            end
        end
    end
    return out
end

function allocout(plan::TreePlan, ::Type{T}, nt) where {T}
    return [
        Matrix{acctype(T)}(undef, max(0, nsamples(plan, nt, i)), ndms(plan, i)) for
            i in 1:nlevels(plan)
    ]
end

function checkio(outs::AbstractVector{<:AbstractMatrix}, It::AbstractMatrix, plan::TreePlan)
    nt, nf = size(It)
    nf == plan.nf || throw(DimensionMismatch("input has $nf channels, plan has $(plan.nf)"))
    L = nlevels(plan)
    nsamples(plan, nt, L) ≥ 1 || throw(
        ArgumentError(
            "$nt samples are too few to dedisperse fully: level $L needs " *
                "$(2^(L - 1)) × $(plan.ntree) samples",
        ),
    )
    length(outs) == L ||
        throw(DimensionMismatch("got $(length(outs)) outputs for $L levels"))
    for i in 1:L
        sz = (nsamples(plan, nt, i), ndms(plan, i))
        size(outs[i]) == sz ||
            throw(DimensionMismatch("output $i has size $(size(outs[i])), expected $sz"))
    end
    return nothing
end

"""
    dedisperse_kernel!(outs, It, plan::TreePlan)

[`treedd!`](@ref) on time-first `nt × nf` data `It`, with `outs` already
checked. Level `i + 1` is formed from the data of level `i` by summing adjacent
pairs of samples.
"""
function dedisperse_kernel!(
        outs::AbstractVector{<:AbstractMatrix}, It::AbstractMatrix{T}, plan::TreePlan
    ) where {T <: Real}
    L = nlevels(plan)
    A = acctype(T)
    X = It
    for i in 1:L
        i > 1 && (X = downsample2(X, A))
        level!(outs[i], X, plan, i)
    end
    return outs
end

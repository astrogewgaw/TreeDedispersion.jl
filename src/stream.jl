"""
    Dedisperser(plan::TreePlan, T = Float32) -> TreeDedisperser

Tree dedispersion of a stream of data, block by block. Feed it blocks with
[`process!`](@ref); the outputs at each level, stacked in order, are exactly
what [`treedd`](@ref) gives on the whole stream at once.

The input samples that later outputs still need are kept between blocks, in a
buffer of eltype `T` at level 1, and of the summing type at coarser levels.
"""
mutable struct TreeDedisperser{T <: Real, A <: Real} <: AbstractDedisperser
    plan::TreePlan
    buf::Matrix{T}              # level 1 samples, time-first
    bufs::Vector{Matrix{A}}     # samples at levels 2, 3, …
    ns::Vector{Int}             # pending samples at each level
    odd::Matrix{A}              # nf × (nlevels - 1): an unpaired sample per level
    hasodd::Vector{Bool}
end

function Dedisperser(plan::TreePlan, ::Type{T} = Float32) where {T <: Real}
    return TreeDedisperser(plan, T)
end

function TreeDedisperser(plan::TreePlan, ::Type{T} = Float32) where {T <: Real}
    A = acctype(T)
    L = nlevels(plan)
    return TreeDedisperser{T, A}(
        plan,
        Matrix{T}(undef, 0, plan.nf),
        [Matrix{A}(undef, 0, plan.nf) for _ in 2:L],
        zeros(Int, L),
        Matrix{A}(undef, plan.nf, L - 1),
        falses(L - 1),
    )
end

"""
    pairsums!(sd, i, X)

The samples of level `i + 1` that the new samples `X` at level `i` complete,
by summing adjacent pairs; an unpaired last sample is kept for the next block.
"""
function pairsums!(sd::TreeDedisperser{T, A}, i::Int, X::AbstractMatrix) where {T, A}
    nb, nf = size(X)
    h = sd.hasodd[i]
    m = h + nb
    D = Matrix{A}(undef, m ÷ 2, nf)
    @inbounds for c in 1:nf
        for u in 1:(m ÷ 2)
            j = 2u - h                  # index in X of the pair's second sample
            a = j == 1 ? sd.odd[c, i] : A(X[j - 1, c])
            D[u, c] = a + A(X[j, c])
        end
        isodd(m) && nb > 0 && (sd.odd[c, i] = A(X[nb, c]))
    end
    sd.hasodd[i] = isodd(m)
    return D
end

"""
    process!(sd::TreeDedisperser, I)

Adds the `nf × nb` block `I` (or a lazy transpose of time-first `nb × nf`
data) to the stream, and returns every output sample that can now be fully
dedispersed: a vector with one matrix per level, each with one column per DM,
and possibly no rows.
"""
function process!(sd::TreeDedisperser{T, A}, I::AbstractMatrix{<:Real}) where {T, A}
    plan = sd.plan
    It = timefirst(I)
    nf = size(It, 2)
    nf == plan.nf ||
        throw(DimensionMismatch("input has $nf channels, plan has $(plan.nf)"))

    L = nlevels(plan)
    outs = Vector{Matrix{A}}(undef, L)
    new = It
    for i in 1:L
        if i == 1
            sd.buf, n = appendrows(sd.buf, sd.ns[1], new)
            buf = sd.buf
        else
            sd.bufs[i - 1], n = appendrows(sd.bufs[i - 1], sd.ns[i], new)
            buf = sd.bufs[i - 1]
        end
        nout = max(0, n - (plan.ntree - 1))
        outs[i] = Matrix{A}(undef, nout, ndms(plan, i))
        nout ≥ 1 && level!(outs[i], view(buf, 1:n, :), plan, i)
        sd.ns[i] = droprows!(buf, n, nout)
        i < L && (new = pairsums!(sd, i, new))
    end
    return outs
end

"""
    reset!(sd::TreeDedisperser)

Drops the pending samples, to start a new stream.
"""
function reset!(sd::TreeDedisperser)
    fill!(sd.ns, 0)
    fill!(sd.hasodd, false)
    return sd
end

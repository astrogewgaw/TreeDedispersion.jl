using Aqua
using Test
using Random
using TreeDedispersion
using TimeDomainRadioData
using TreeDedispersion: acctype

const fₕ = 498.4375
const Δf = 200.0
const δt = 1.31072e-3

wide(x::Integer) = Int(x)
wide(x::Real) = Float64(x)

"""The `nt × N` tree rows of time-first data: channels summed into rows."""
function treerows(It, p)
    return [
        sum((wide(It[t, c]) for c in 1:p.nf if p.rows[c] == r); init = 0) for
            t in axes(It, 1), r in 0:(p.ntree - 1)
    ]
end

"""
Reference: the tree on the columns of `R`, by its top-down recursion. Output
`k` (column `k + 1`) has `size(R, 1) - size(R, 2) + 1` samples.
"""
function naivetree(R)
    nt, N = size(R)
    N == 1 && return R
    h = N ÷ 2
    a, b = naivetree(R[:, 1:h]), naivetree(R[:, (h + 1):N])
    n = nt - N + 1
    return reduce(
        hcat,
        [
            a[1:n, d + 1] + b[(1 + d + β):(n + d + β), d + 1] for d in 0:(h - 1) for
                β in 0:1
        ],
    )
end

"""Lag of row `r` in output `k` of a tree of rank `n`, in closed form."""
lag(r, k, n) =
if n == 0
    0
elseif r < 2^(n - 1)
    lag(r, k >> 1, n - 1)
else
    (k >> 1) + (k & 1) + lag(r - 2^(n - 1), k >> 1, n - 1)
end

"""Reference: the tree as a direct sum over channels, at the closed-form lags."""
function lagsum(It, p)
    nout = nsamples(p, size(It, 1))
    lags = [lag(p.rows[c], k, p.nstages) for c in 1:p.nf, k in 0:(p.ntree - 1)]
    return [
        sum(wide(It[t + lags[c, k], c]) for c in 1:p.nf) for
            t in 1:nout, k in 1:p.ntree
    ]
end

"""Reference: every level, from the data downsampled by 2^(i - 1) by cascaded pair sums."""
function naive(It, p)
    X = map(wide, It)
    outs = Matrix[]
    for i in 1:nlevels(p)
        i > 1 && (X = X[1:2:(end - 1), :] + X[2:2:end, :])
        D = naivetree(treerows(X, p))
        push!(outs, D[:, (TreeDedispersion.kmin(p, i) + 1):end])
    end
    return outs
end

function bitrev(x, nbits)
    return nbits ≤ 1 ? x : sum(((x >> (i - 1)) & 1) << (nbits - i) for i in 1:nbits)
end

"""
A straight port of SIGPROC's `taylor_flt` (`src/tree.c`), on `nchn` rows of
`nt` samples each, zero-padded to `nt + 2 nchn` as `tree` pads them. Returns
the `nt × nchn` result, read out in DM order through the bit-reverse map.
"""
function taylor_flt(It)
    nt, nchn = size(It)
    ndat1 = nt + 2nchn
    buf = zeros(Float64, ndat1 * nchn)
    for c in 1:nchn
        buf[(c - 1) * ndat1 .+ (1:nt)] = It[:, c]
    end
    npts = nt + nchn
    nstages = trailing_zeros(nchn)
    nmem = 1
    for istages in 0:(nstages - 1)
        nmem *= 2
        for isec in 0:(nchn ÷ nmem - 1)
            ndelay = -1
            koff = isec * nmem
            for ipair in 0:2:(nmem - 2)
                ioff1 = (bitrev(ipair, istages + 1) + koff) * ndat1
                i2 = (bitrev(ipair + 1, istages + 1) + koff) * ndat1
                ndelay += 1
                for i1 in ioff1:(npts + ioff1 - 1)
                    itemp = buf[i1 + 1] + buf[i2 + ndelay + 1]
                    buf[i2 + 1] = buf[i1 + 1] + buf[i2 + ndelay + 2]
                    buf[i1 + 1] = itemp
                    i2 += 1
                end
            end
        end
    end
    return [buf[bitrev(k, nstages) * ndat1 + t] for t in 1:nt, k in 0:(nchn - 1)]
end

"""Reference: direct dedispersion at `dm`, with every channel delayed relative to `fₕ`."""
function direct(It, dm)
    nt, nf = size(It)
    f = [fₕ - (c - 1) * Δf / nf for c in 1:nf]
    delays = [
        round(Int, TreeDedispersion.𝓓 * dm * (f[c]^-2 - fₕ^-2) / δt) for c in 1:nf
    ]
    return [
        sum(wide(It[t + delays[c], c]) for c in 1:nf) for
            t in 1:(nt - maximum(delays))
    ]
end

# FRB 010724, the Lorimer burst: 2 s of Parkes data around the burst, at a DM
# of 375 pc cm⁻³. After its SIGPROC header come 2000 spectra of 96 channels of
# 3 MHz, highest first (centred at 1516.5 MHz), one every millisecond.
function lorimer()
    return reshape(
        read(joinpath(@__DIR__, "data", "frb010724.fil"))[(end - 96 * 2000 + 1):end],
        96,
        :,
    )
end

@testset "TreeDedispersion.jl" begin
    rng = Xoshiro(42)

    @testset "TreePlan" begin
        p = TreePlan(fₕ, Δf, 64, δt)
        f = [fₕ - (c - 1) * Δf / 64 for c in 1:64]
        x = (f .^ -2 .- fₕ^-2) ./ (f[end]^-2 - fₕ^-2)
        @test p.ntree == 64 && p.nstages == 6 && nlevels(p) == 1 && p.regrid
        @test p.rows == round.(Int, 63 .* x)
        @test (first(p.rows), last(p.rows)) == (0, 63)
        @test issorted(p.rows)
        for r in 0:63
            @test p.rowchans[p.rowptr[r + 1]:(p.rowptr[r + 2] - 1)] ==
                findall(==(r), p.rows)
        end
        @test p.δdm ≈ δt / (TreeDedispersion.𝓓 * (f[end]^-2 - fₕ^-2))
        @test dms(p) ≈ (0:63) .* p.δdm
        @test ndms(p) == 64
        @test nsamples(p, 10_000) == 10_000 - 63

        q = TreePlan(fₕ, Δf, 48, δt; regrid = false)
        @test q.ntree == 64 && q.rows == 0:47
        @test q.δdm ≈
            47 / 63 * δt / (TreeDedispersion.𝓓 * ((fₕ - 47Δf / 48)^-2 - fₕ^-2))
        @test TreePlan(fₕ, Δf, 48, δt; ntree = 256).ntree == 256

        r = TreePlan(fₕ, Δf, 64, δt; dmₕ = 20.0)
        @test last(dms(r, nlevels(r))) ≥ 20.0 > last(dms(r, nlevels(r) - 1))
        @test nlevels(TreePlan(fₕ, Δf, 64, δt; dmₕ = 0.0)) == 1
        s = TreePlan(fₕ, Δf, 64, δt; nlevels = 3)
        @test nlevels(s) == 3
        @test ndms(s, 2) == ndms(s, 3) == 32
        @test dms(s, 2) ≈ (32:63) .* 2s.δdm
        @test dms(s, 3) ≈ (32:63) .* 4s.δdm
        @test nsamples(s, 10_000, 3) == 2500 - 63

        @test_throws ArgumentError TreePlan(fₕ, Δf, 1, δt)
        @test_throws ArgumentError TreePlan(fₕ, 0.0, 64, δt)
        @test_throws ArgumentError TreePlan(fₕ, Δf, 64, 0.0)
        @test_throws ArgumentError TreePlan(100.0, 200.0, 64, δt)
        @test_throws ArgumentError TreePlan(fₕ, Δf, 64, δt; ntree = 48)
        @test_throws ArgumentError TreePlan(fₕ, Δf, 64, δt; ntree = 1)
        @test_throws ArgumentError TreePlan(fₕ, Δf, 64, δt; ntree = 32, regrid = false)
        @test_throws ArgumentError TreePlan(fₕ, Δf, 64, δt; nlevels = 0)
        @test_throws ArgumentError TreePlan(fₕ, Δf, 64, δt; dmₕ = -1.0)
        @test_throws ArgumentError TreePlan(fₕ, Δf, 64, δt; dmₕ = 10.0, nlevels = 2)
    end

    @testset "closed-form lags, rank $n" for n in 0:8
        N = 2^n
        @test all(lag(0, k, n) == 0 for k in 0:(N - 1))
        @test all(lag(N - 1, k, n) == k for k in 0:(N - 1))
        @test all(
            lag(r, k, n) ≤ lag(r + 1, k, n) for r in 0:(N - 2), k in 0:(N - 1)
        )
        N > 1 && @test all(
            abs(lag(r, k, n) - k * r / (N - 1)) ≤ n / 2 + 1 for
                r in 0:(N - 1), k in 0:(N - 1)
        )
        R = rand(rng, -50:50, 300 + N, N)
        @test naivetree(R) == [
            sum(R[t + lag(r, k, n), r + 1] for r in 0:(N - 1)) for
                t in 1:301, k in 0:(N - 1)
        ]
    end

    @testset "matches reference: nf = $nf, ntree = $N, regrid = $regrid, levels = $L" for (
                nf, N,
            ) in (
                (2, 2), (3, 4), (8, 8), (37, 64), (64, 64), (64, 256), (200, 256),
            ),
            regrid in (true, false),
            L in (1, 3)

        It = rand(rng, UInt8, 3000, nf)
        p = TreePlan(fₕ, Δf, nf, δt; ntree = N, regrid, nlevels = L)
        outs = treedd(transpose(It), p)
        @test eltype(outs[1]) == Int32
        @test outs == naive(It, p)
        @test outs[1] == lagsum(It, p)
    end

    @testset "matches SIGPROC's taylor_flt: nf = $nf" for nf in (2, 8, 64, 256)
        It = rand(rng, UInt8, 2000, nf)
        out = only(treedd(transpose(It), TreePlan(fₕ, Δf, nf, δt; regrid = false)))
        @test out == taylor_flt(It)[1:size(out, 1), :]
    end

    @testset "eltype $T" for T in (Bool, Int8, UInt16, Int16, Float32, Float64)
        It = rand(rng, T, 3001, 48)
        p = TreePlan(fₕ, Δf, 48, δt; nlevels = 2)
        outs = treedd(transpose(It), p)
        @test eltype(outs[1]) == eltype(outs[2]) == acctype(T)
        @test all(outs .≈ naive(It, p))
    end

    @testset "layouts" begin
        I = rand(rng, UInt8, 64, 5000)
        It = permutedims(I)
        p = TreePlan(fₕ, Δf, 64, δt; nlevels = 2)
        ref = naive(It, p)
        @test treedd(I, p) == ref
        @test treedd(view(I, :, :), p) == ref
        @test treedd(transpose(It), p) == ref
        @test treedd(It', p) == ref
        @test treedd(PermutedDimsArray(It, (2, 1)), p) == ref
    end

    @testset "in-place, and the plan-free methods" begin
        I = rand(rng, UInt8, 64, 5000)
        p = TreePlan(fₕ, Δf, 64, δt; ntree = 128, dmₕ = 10.0)
        ref = treedd(I, p)
        @test treedd(I, fₕ, Δf, δt; ntree = 128, dmₕ = 10.0) == ref
        outs = [zeros(Int32, size(o)) for o in ref]
        @test treedd!(outs, I, p) === outs
        @test outs == ref
        foreach(o -> fill!(o, 0), outs)
        @test treedd!(outs, I, fₕ, Δf, δt; ntree = 128, dmₕ = 10.0) === outs
        @test outs == ref
    end

    @testset "long input, in several chunks" begin
        # Longer than one chunk of the engine, which then recomputes the overlap.
        It = rand(rng, UInt8, TreeDedispersion.chunksize(1024) + 3000, 16)
        p = TreePlan(fₕ, Δf, 16, δt; ntree = 1024, regrid = false)
        @test only(treedd(transpose(It), p)) == lagsum(It, p)
    end

    @testset "streaming: levels = $L, blocks of $nb" for L in (1, 3),
            nb in (1, 97, 1000, 20_000)

        I = rand(rng, Float32, 64, 20_000)
        p = TreePlan(fₕ, Δf, 64, δt; nlevels = L)
        ref = treedd(I, p)
        sd = Dedisperser(p)
        outs = [process!(sd, I[:, t:min(t + nb - 1, end)]) for t in 1:nb:size(I, 2)]
        @test all(o -> length(o) == L, outs)
        @test all(o -> all(size(o[i], 2) == ndms(p, i) for i in 1:L), outs)
        @test [reduce(vcat, getindex.(outs, i)) for i in 1:L] == ref

        # Lazy transposes of time-first blocks are taken as is.
        reset!(sd)
        It = permutedims(I)
        touts = [
            process!(sd, transpose(It[t:min(t + nb - 1, end), :])) for
                t in 1:nb:size(It, 1)
        ]
        @test [reduce(vcat, getindex.(touts, i)) for i in 1:L] == ref
    end

    @testset "streaming 8-bit data" begin
        I = rand(rng, UInt8, 64, 5000)
        p = TreePlan(fₕ, Δf, 64, δt; nlevels = 2)
        sd = Dedisperser(p, UInt8)
        outs = [process!(sd, I[:, t:min(t + 332, end)]) for t in 1:333:size(I, 2)]
        @test eltype(outs[1][1]) == Int32
        @test [reduce(vcat, getindex.(outs, i)) for i in 1:2] == treedd(I, p)
    end

    @testset "errors" begin
        p = TreePlan(fₕ, Δf, 64, δt; nlevels = 2)
        @test_throws ArgumentError treedd(zeros(UInt8, 64, 127), p)
        @test size.(treedd(zeros(UInt8, 64, 128), p)) == [(65, 64), (1, 32)]
        @test_throws DimensionMismatch treedd(zeros(UInt8, 32, 10_000), p)
        @test_throws DimensionMismatch treedd!(
            [zeros(Int32, 10, 64), zeros(Int32, 10, 32)],
            zeros(UInt8, 64, 10_000),
            p,
        )
        @test_throws DimensionMismatch treedd!(
            [zeros(Int32, 9937, 64)], zeros(UInt8, 64, 10_000), p
        )
        @test_throws DimensionMismatch process!(
            Dedisperser(p), zeros(UInt8, 32, 100)
        )
    end

    @testset "recovers a simulated burst at DM index $k" for k in (40, 170, 250)
        nf, nt, t₀, w = 256, 8192, 3000, 8
        p = TreePlan(fₕ, Δf, nf, δt; ntree = 256)
        dm = dms(p)[k + 1]
        I = rand(rng, UInt8(0):UInt8(20), nf, nt)
        f = [fₕ - (c - 1) * Δf / nf for c in 1:nf]
        for c in 1:nf
            τ = t₀ + round(Int, TreeDedispersion.𝓓 * dm * (f[c]^-2 - fₕ^-2) / δt)
            I[c, τ:(τ + w - 1)] .+= 0x0a
        end

        DMT = only(treedd(I, p))
        excess(X) = maximum(X) - sum(X) / length(X)
        t, j = Tuple(argmax(DMT))
        # A w-sample boxcar is nearly flat over ±w DM steps, each a sample of
        # extra delay across the band.
        @test abs(j - (k + 1)) ≤ w
        @test t₀ - w ≤ t ≤ t₀ + w
        @test maximum(DMT[:, k + 1]) ≥ 0.9 * maximum(direct(permutedims(I), dm))

        # Without regridding, the tree follows straight lines in frequency
        # instead of the ν⁻² sweep, and misses much of the burst at high DM.
        lin = only(treedd(I, TreePlan(fₕ, Δf, nf, δt; regrid = false)))
        k > 100 && @test excess(lin) < 0.75 * excess(DMT)
    end

    @testset "FRB 010724, the Lorimer burst" begin
        I = lorimer()
        p = TreePlan(1516.5, 288.0, 96, 1.0e-3; dmₕ = 500.0)
        outs = treedd(I, p)
        @test length(outs) == 3
        # Level 3 sums every 4 samples, at DMs from 275 to 545.
        t, d = Tuple(argmax(outs[3]))
        @test abs(dms(p, 3)[d] - 375) ≤ 10
        @test abs(4 * (t - 1) - 689) ≤ 4
    end

    @testset "TimeDomainRadioData" begin
        I = lorimer()
        spec = DynamicSpectrum(
            I;
            fch1 = 1516.5,
            foff = -3.0,
            tsamp = 1.0e-3,
            tstart = 52133.0,
            info = ObservationInfo(source = "FRB 010724"),
        )
        p = TreePlan(spec; dmₕ = 500.0)
        ref = TreePlan(1516.5, 288.0, 96, 1.0e-3; dmₕ = 500.0)
        @test (p.rows, p.δdm, nlevels(p)) == (ref.rows, ref.δdm, nlevels(ref))

        outs = treedd(spec, p)
        @test outs isa Vector{<:DMTransform}
        @test length(outs) == nlevels(p) == 3
        for (i, (o, r)) in enumerate(zip(outs, treedd(I, p)))
            @test parent(o) == r
            @test dms(o) == dms(p, i)
            @test ndms(o) == ndms(p, i)
            @test nsamples(o) == nsamples(p, spec, i) == nsamples(p, 2000, i)
            @test (sampletime(o), starttime(o), source(o)) ==
                (2^(i - 1) * 1.0e-3, 52133.0, "FRB 010724")
            @test reffreq(o) == 1516.5
        end
        t, d = Tuple(argmax(outs[3]))
        @test abs(dms(outs[3])[d] - 375) ≤ 10
        @test abs(times(outs[3])[t] - 0.689) ≤ 0.004
        @test map(parent, treedd(spec; dmₕ = 500.0)) == map(parent, outs)

        bufs = [similar(parent(o)) for o in outs]
        r = treedd!(bufs, spec, p)
        @test all(parent(x) === b for (x, b) in zip(r, bufs)) && r == outs

        # The same band stored lowest frequency first gives the same result.
        up = DynamicSpectrum(
            reverse(I; dims = 1); fch1 = 1231.5, foff = 3.0, tsamp = 1.0e-3
        )
        @test map(parent, treedd(up, p)) == map(parent, outs)

        # Data stored time-first, behind a lazy transpose.
        tf = DynamicSpectrum(
            transpose(permutedims(I)); fch1 = 1516.5, foff = -3.0, tsamp = 1.0e-3
        )
        @test map(parent, treedd(tf, p)) == map(parent, outs)
    end

    @testset "Aqua" begin
        Aqua.test_all(TreeDedispersion)
    end
end

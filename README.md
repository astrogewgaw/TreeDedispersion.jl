<div align="center">
<h1><code>TreeDedispersion.jl</code></h1>
<h4><i>Tree dedispersion, in Julia.</i></h4>
<br/>

![License][license]
![GitHub Stars][stars]
[![Gitmoji Badge][gitmoji_badge]][gitmoji]
[![CI][ci_badge]][ci]
[![Coverage][coverage_badge]][coverage]
[![Code Style: Blue][blue_badge]][blue]
[![Code Style: Runic][runic_badge]][runic]

<br/>
</div>

<div align="justify">

This package implements the **tree dedispersion algorithm** of [**Taylor (1974)**][taylor] in pure Julia, as used by `tree` in [**`SIGPROC`**][sigproc]. Direct dedispersion sums every frequency channel separately for every trial DM, which takes about $N^2$ additions per output sample for $N$ channels and $N$ DMs. The tree shares partial sums between DMs instead:

1. Adjacent pairs of channels are summed at a delay of 0 and of 1 sample between them, giving pairs at two delays each.
2. Adjacent pairs of pairs are then summed at delays of 0 to 3 samples across each group of four, reusing the sums of the last step, and so on.
3. After $\log_2 N$ such stages, the $N = 2^n$ channels have been summed along every line with a delay of $k = 0, 1, \ldots, N - 1$ samples across the band.

This cuts the work to $N \log_2 N$ additions per output sample. The price is that the tree only sums along straight lines, as staircases: the delay of channel $r$ at DM index $k$ is within about $\log_2 N / 2$ samples of $k r / (N - 1)$. A dispersed pulse, though, arrives at a delay proportional to $\nu^{-2}$, which is not a straight line in frequency.

To fix that, the channels are first **regridded**, as in [**Manchester and Taylor (1977)**][mt77] and [**`pirate`**][pirate]. Each channel is summed into one of $N$ rows evenly spaced in $\nu^{-2}$ rather than in $\nu$. Rows that no channel lands on stay empty. A dispersed pulse then lies on a straight line across the rows, to within half a sample. To reach DMs beyond a delay of $N - 1$ samples across the band, the tree is repeated at coarser **levels**: level $i$ first sums every $2^{i - 1}$ adjacent samples, and keeps delays of $N / 2$ to $N - 1$ of its own samples, which the finer levels do not reach.

Install it by typing and running:

```bash
] add TreeDedispersion
```

in the Julia REPL.

## Usage

```julia
using TreeDedispersion

# I: an nf × nt dynamic spectrum, with the highest frequency channel first.
# fₕ: centre of the highest channel (MHz), Δf: total bandwidth (MHz),
# δt: sampling time (s).

DMTs = treedd(I, fₕ, Δf, δt)                    # one matrix per level
DMTs = treedd(I, fₕ, Δf, δt; dmₕ = 1000.0)      # enough levels to reach DM 1000
DMTs = treedd(I, fₕ, Δf, δt; regrid = false)    # straight lines, as in SIGPROC
```

Unlike direct or subband dedispersion, the tree sets its own DMs. At level 1, output $k$ is at DM $k \, \delta \mathrm{DM}$, where $\delta \mathrm{DM}$ is the DM whose delay across the band is one sample; at level $i$, the step is $2^{i - 1} \delta \mathrm{DM}$. `dms(plan, i)` gives the DMs of level `i`, one per column of its output. The number of rows, `ntree`, defaults to the next power of two from the number of channels. Raising it means fewer channels share a row near the top of the band, where channels are closest together in $\nu^{-2}$. With `regrid = false`, channel $c$ is row $c - 1$, and the output is the same, sample for sample, as SIGPROC's `taylor_flt`.

Only **fully dedispersed** samples are returned: every frequency channel contributes to each one. Each level's output is an `nsamples × ndms` matrix, so each DM's time series is a contiguous column. Data too short to give even one such sample at every level throws an `ArgumentError`.

The tree runs on a tiled, SIMD-vectorised and multithreaded engine. It splits a tree of $N$ rows into two phases of small trees of about $\sqrt{N}$ rows each, which stay in cache, as described in the notes of [**`pirate`**][pirate]. Start Julia with `-t auto` to use every core. To dedisperse data repeatedly with the same parameters, build the plan once:

```julia
plan = TreePlan(fₕ, Δf, nf, δt; ntree = 1024, nlevels = 3)
outs = treedd(I, plan)                      # outs[i]: nsamples(plan, nt, i) × ndms(plan, i)
treedd!(outs, I, plan)                      # in place
dms(plan, 2)                                # the DMs of level 2
```

The engine reads each channel's samples contiguously, so an `nf × nt` matrix is transposed once before dedispersion. If your data is already stored time-first (`nt × nf`, as `It`), pass it as a lazy transpose, `transpose(It)` or `It'`, and no copy is made:

```julia
outs = treedd(transpose(It), plan)
```

To dedisperse a long observation block by block, use a `Dedisperser`. It keeps the samples that later outputs still need between blocks, at every level. Stacked in order, its outputs are exactly what `treedd` gives on the whole observation:

```julia
td = Dedisperser(plan, UInt8)               # buffers the input as UInt8
for block ∈ blocks                          # each an nf × nb matrix
    outs = process!(td, block)              # every output sample now ready, per level
end
```

8-bit data is summed exactly into `Int32` outputs. Floating-point data keeps its own precision.

## The shared API

`TreeDedispersion` is built on [**`DedispersionBase.jl`**](https://github.com/astrogewgaw/DedispersionBase.jl), and has the same API as its sibling packages: only the names, `treedd` and `TreePlan`, and the keywords of the plan change. Every form takes either a plain `nf × nt` matrix `I`, with the centre of its highest channel `fₕ` and its total bandwidth `Δf` (both in MHz) and its sampling time `δt` (in seconds), or a TimeDomainRadioData `DynamicSpectrum` `spec`, which carries them, in either channel order. The latter returns `DMTransform`s, with their start time, sampling time and reference frequency set.

```julia
plan = TreePlan(fₕ, Δf, nf, δt; kw...)  # the tree sets its own DMs
plan = TreePlan(spec; kw...)            # the band and sampling of a DynamicSpectrum

outs = treedd(I, plan)                  # I: nf × nt, highest frequency first
outs = treedd(I, fₕ, Δf, δt; kw...)     # building the plan on the way
dmts = treedd(spec, plan)               # one DMTransform per level
dmts = treedd(spec; kw...)
treedd!(outs, …)                        # in place, for every form above

sd = Dedisperser(plan)                  # a stream, block by block
out = process!(sd, block)               # every output sample now ready
reset!(sd)                              # start a new stream
```

`dedisperse` and `dedisperse!` do the same as `treedd` and `treedd!`, for the plan of any of these packages. Delays use the dispersion constant `KDM = 4.1488064239 × 10³` MHz² pc⁻¹ cm³ s.

## Example

Here is the time series of **FRB 010724**, the [**Lorimer burst**](https://doi.org/10.1126/science.1147532), dedispersed by `TreeDedispersion.jl` at the trial nearest to its DM of 375 pc cm$^{-3}$. Reaching DM 500 takes three levels of the tree, and the third sums every 4 samples first, so its time series has a resolution of 4 ms:

<br/>

![Plot: Dedispersed time series of FRB 010724 via TreeDedispersion.jl](./assets/frb010724_treedd.png)

The data are 2 seconds around the burst from beam 7 of the Parkes multibeam receiver, which recorded 96 channels of 3 MHz, from 1230 to 1518 MHz, with 1-bit samples every millisecond. The burst saturated the digitisers in beam 6, the brightest, so beam 7 is used instead. The data come from the [**Parkes archival FRB data**](https://dmc.datacentral.org.au/dataset/parkes-frbs-archival-data) released by Evan Keane, and are included in this package, whose tests also run on them, as a SIGPROC filterbank file [**here**](./test/data/frb010724.fil):

```julia
using TreeDedispersion

# Skip the SIGPROC header: the data are 2000 samples of 96 8-bit channels.
data = read("test/data/frb010724.fil")
I = reshape(data[end-96*2000+1:end], 96, :)
plan = TreePlan(1516.5, 288.0, 96, 1e-3; dmₕ = 500.0)
outs = treedd(I, plan)                             # one matrix per level
d = argmin(abs.(dms(plan, 3) .- 375.0))            # DM 373.5
ts = outs[3][:, d]
```

The plot can be made again with [**this script**](./scripts/plot/plot_example.jl):

```bash
julia --project=scripts/plot -e 'using Pkg; Pkg.instantiate()'
julia --project=scripts/plot scripts/plot/plot_example.jl
```

</div>

[gitmoji]: https://gitmoji.dev
[sigproc]: https://github.com/SixByNine/sigproc
[pirate]: https://github.com/kmsmith137/pirate
[taylor]: https://ui.adsabs.harvard.edu/abs/1974A%26AS...15..367T
[mt77]: https://ui.adsabs.harvard.edu/abs/1977puls.book.....M
[gitmoji_badge]: https://img.shields.io/badge/gitmoji-%20😜%20😍-FFDD67.svg?style=for-the-badge
[stars]: https://img.shields.io/github/stars/astrogewgaw/TreeDedispersion.jl?style=for-the-badge
[license]: https://img.shields.io/github/license/astrogewgaw/TreeDedispersion.jl?style=for-the-badge
[ci]: https://github.com/astrogewgaw/TreeDedispersion.jl/actions/workflows/CI.yml
[ci_badge]: https://img.shields.io/github/actions/workflow/status/astrogewgaw/TreeDedispersion.jl/CI.yml?branch=main&label=CI&style=for-the-badge
[coverage]: https://codecov.io/gh/astrogewgaw/TreeDedispersion.jl
[coverage_badge]: https://img.shields.io/codecov/c/github/astrogewgaw/TreeDedispersion.jl?style=for-the-badge
[blue]: https://github.com/JuliaDiff/BlueStyle
[blue_badge]: https://img.shields.io/badge/code%20style-blue-4495d1.svg?style=for-the-badge
[runic]: https://github.com/fredrikekre/Runic.jl
[runic_badge]: https://img.shields.io/badge/code_style-%E1%9A%B1%E1%9A%A2%E1%9A%BE%E1%9B%81%E1%9A%B2-black?style=for-the-badge
